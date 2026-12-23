//! Object detection with a YOLOX model (Apache-2.0, trained on COCO) run by
//! tract, a pure-Rust ONNX runtime: no native libraries to ship. An
//! accelerator ONNX Runtime can use runs it instead when one is asked for
//! and works ([`crate::engine`]); tract stays loaded to take over.
//!
//! One model is loaded per process ([`install`], [`shared`]); a camera's
//! settings may run it elsewhere or on more threads ([`for_camera`]), and
//! cameras with the same choice share it. A picture goes in as RGB of any size; it is
//! letterboxed to the model's square input as YOLOX was trained (top-left,
//! grey 114 padding, BGR, 0–255), and the raw grid output is decoded and
//! thinned with per-class non-maximum suppression. What the model's classes are comes
//! from its class file ([`ClassList`]).
use crate::classes::ClassList;
use crate::engine::{Device, EngineOptions, EngineStatus, Fallback, OrtRunner};
use crate::settings::DetectSettings;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use tract_onnx::prelude::*;

/// The model built into the binary: YOLOX-Nano, 416×416.
const BUILT_IN: &[u8] = include_bytes!("../models/yolox_nano.onnx");
const STRIDES: [usize; 3] = [8, 16, 32];
const PAD: f32 = 114.0;
const NMS_IOU: f32 = 0.45;
/// Boxes considered before suppression, highest scores first.
const MAX_CANDIDATES: usize = 300;
/// Accelerator failures in a row after which the model stays on tract.
const GIVE_UP_AFTER: u32 = 3;

type Plan = Arc<TypedSimplePlan>;

/// The model on one device, shared by every camera that runs there.
struct Accelerator {
    runner: OrtRunner,
    /// Its failures in a row.
    failures: AtomicU32,
}

/// What became of the device asked for.
enum Progress {
    /// Being loaded in the background: tract detects meanwhile.
    Loading,
    Ready(Arc<Accelerator>),
    /// On tract: as asked, or the accelerator could not be used (and why).
    Cpu(Option<Fallback>),
}

/// One choice of device ([`Device`]) and what became of it.
struct Slot {
    wanted: Device,
    progress: Mutex<Progress>,
}

impl Slot {
    fn new(wanted: Device, progress: Progress) -> Self {
        Self {
            wanted,
            progress: Mutex::new(progress),
        }
    }

    fn progress(&self) -> MutexGuard<'_, Progress> {
        locked(&self.progress)
    }

    fn accelerator(&self) -> Option<Arc<Accelerator>> {
        match &*self.progress() {
            Progress::Ready(accelerator) => Some(Arc::clone(accelerator)),
            _ => None,
        }
    }

    /// Load the accelerator ([`Progress::Loading`] until then). Only one is
    /// loaded at a time.
    fn load(&self, bytes: &[u8], options: &EngineOptions, plan: &Plan, size: usize) {
        static LOADING: Mutex<()> = Mutex::new(());
        let _one = locked(&LOADING);
        let options = EngineOptions {
            device: self.wanted,
            ..options.clone()
        };
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::engine::accelerate(bytes, &options).and_then(|runner| {
                runner
                    .map(|runner| check_agrees(plan, size, runner))
                    .transpose()
            })
        }))
        .unwrap_or_else(|_| Err(failed(self.wanted, "it stopped while starting")));
        let progress = match loaded {
            Ok(Some(runner)) => Progress::Ready(Arc::new(Accelerator {
                runner,
                failures: AtomicU32::new(0),
            })),
            Ok(None) => Progress::Cpu(None),
            Err(fallback) => {
                tracing::warn!(device = fallback.wanted.id(), reason = %fallback.why,
                    "Detection stays on the CPU");
                Progress::Cpu(Some(fallback))
            }
        };
        *self.progress() = progress;
    }

    /// `accelerator` failed a picture: after [`GIVE_UP_AFTER`] in a row every
    /// camera of this device goes to tract, for good (another camera's
    /// picture that was still running then does not bring it back).
    fn failed_picture(&self, accelerator: &Arc<Accelerator>, error: &anyhow::Error) {
        let device = accelerator.runner.device();
        let failures = accelerator.failures.fetch_add(1, Ordering::AcqRel) + 1;
        tracing::warn!(device = device.id(), %error, failures,
            "The accelerator failed a picture: it is run on the CPU");
        if failures < GIVE_UP_AFTER {
            return;
        }
        let mut progress = self.progress();
        if matches!(&*progress, Progress::Ready(current) if Arc::ptr_eq(current, accelerator)) {
            *progress = Progress::Cpu(Some(Fallback::new(
                device,
                format!("{} failed", device.shown()),
                format!(
                    "{} failed {GIVE_UP_AFTER} pictures in a row ({error:#}): detection carries \
                     on on the CPU until the settings are saved again or the plugin restarts",
                    device.shown()
                ),
            )));
        }
    }
}

/// A poisoned lock's value is still good here: each is replaced whole.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn failed(device: Device, why: impl std::fmt::Display) -> Fallback {
    Fallback::new(
        device,
        format!("{} failed", device.shown()),
        format!("{} could not be used: {why}", device.shown()),
    )
}

/// The model as a camera runs it: tract on its threads, and the accelerator
/// chosen for it while that works.
pub struct Model {
    plan: Plan,
    slot: Arc<Slot>,
    /// The square input's side, in pixels.
    pub size: usize,
    /// Where it came from, for the logs and `--check`.
    pub name: String,
    /// What its output columns mean.
    pub classes: Arc<ClassList>,
}

/// The process's model and what cameras made of it.
struct Process {
    /// As the program was started: what a camera set to Automatic uses.
    model: Arc<Model>,
    bytes: Cow<'static, [u8]>,
    options: EngineOptions,
    /// By thread count and by device, while a camera uses them.
    plans: Mutex<HashMap<usize, Weak<TypedSimplePlan>>>,
    slots: Mutex<HashMap<Device, Weak<Slot>>>,
}

static SHARED: OnceLock<Process> = OnceLock::new();

/// Load the model once for the whole process: the built-in one, or a YOLOX
/// ONNX export at `path` with its class file (`classes`, else `path` with
/// the extension `.json`).
pub fn install(
    path: Option<&std::path::Path>,
    classes: Option<&std::path::Path>,
) -> anyhow::Result<Arc<Model>> {
    install_with(path, classes, &EngineOptions::default())
}

/// [`install`], run as `options` ask (`--device`, `--threads`).
pub fn install_with(
    path: Option<&std::path::Path>,
    classes: Option<&std::path::Path>,
    options: &EngineOptions,
) -> anyhow::Result<Arc<Model>> {
    process(path, classes, options).map(|process| Arc::clone(&process.model))
}

fn process(
    path: Option<&std::path::Path>,
    classes: Option<&std::path::Path>,
    options: &EngineOptions,
) -> anyhow::Result<&'static Process> {
    if let Some(process) = SHARED.get() {
        return Ok(process);
    }
    // One load at a time: threads that arrive together share the first's.
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = locked(&LOADING);
    if let Some(process) = SHARED.get() {
        return Ok(process);
    }
    let (bytes, name, list) = match path {
        Some(path) => {
            let class_file = classes.map_or_else(|| crate::classes::beside(path), PathBuf::from);
            let list = ClassList::load(&class_file)?;
            (
                Cow::Owned(std::fs::read(path)?),
                path.display().to_string(),
                list,
            )
        }
        None => {
            let list = match classes {
                Some(file) => ClassList::load(file)?,
                None => {
                    ClassList::built_in().map_err(|e| anyhow::anyhow!("built-in classes: {e}"))?
                }
            };
            (
                Cow::Borrowed(BUILT_IN),
                "YOLOX-Nano (built in)".into(),
                list,
            )
        }
    };
    let model = Arc::new(Model::load_with(&bytes, name, list, options)?);
    Ok(SHARED.get_or_init(|| Process::new(model, bytes, options.clone())))
}

impl Process {
    fn new(model: Arc<Model>, bytes: Cow<'static, [u8]>, options: EngineOptions) -> Self {
        Self {
            plans: Mutex::new(HashMap::from([(
                thread_count(options.threads),
                Arc::downgrade(&model.plan),
            )])),
            slots: Mutex::new(HashMap::from([(
                options.device,
                Arc::downgrade(&model.slot),
            )])),
            model,
            bytes,
            options,
        }
    }

    /// The model on `device` ([`Device::Auto`]: as the program was started)
    /// and on `threads` CPU threads (0: likewise). An accelerator not used
    /// yet is loaded in the background; `again` also loads one that failed.
    fn model_for(
        &'static self,
        device: Device,
        threads: usize,
        again: bool,
    ) -> anyhow::Result<Arc<Model>> {
        let threads = match threads {
            0 => thread_count(self.options.threads),
            asked => thread_count(Some(asked.min(cores()))),
        };
        let plan = {
            let mut plans = locked(&self.plans);
            match plans.get(&threads).and_then(Weak::upgrade) {
                Some(plan) => plan,
                None => {
                    let plan = runnable(optimized(&self.bytes)?, Some(threads))?;
                    plans.insert(threads, Arc::downgrade(&plan));
                    plan
                }
            }
        };
        Ok(Arc::new(Model {
            plan,
            slot: self.slot(device, again),
            size: self.model.size,
            name: self.model.name.clone(),
            classes: Arc::clone(&self.model.classes),
        }))
    }

    fn slot(&'static self, device: Device, again: bool) -> Arc<Slot> {
        let device = match device {
            Device::Auto => self.options.device,
            chosen => chosen,
        };
        // Automatic at the start may have found this very device.
        let first = &self.model.slot;
        if first
            .accelerator()
            .is_some_and(|accelerator| accelerator.runner.device() == device)
        {
            return Arc::clone(first);
        }
        let mut slots = locked(&self.slots);
        let (slot, load) = match slots.get(&device).and_then(Weak::upgrade) {
            Some(slot) => {
                let mut progress = slot.progress();
                let retry = again && matches!(&*progress, Progress::Cpu(Some(_)));
                if retry {
                    *progress = Progress::Loading;
                }
                drop(progress);
                (slot, retry)
            }
            None if !device.offered() => {
                // Settings made for a plugin on another system.
                let why = format!("{} is not available on this system", device.label());
                let short = format!("no {}", device.shown());
                let fallback = Fallback::new(device, short, why);
                return Arc::new(Slot::new(device, Progress::Cpu(Some(fallback))));
            }
            None if device.candidates().is_empty() => {
                return Arc::new(Slot::new(device, Progress::Cpu(None)));
            }
            None => (Arc::new(Slot::new(device, Progress::Loading)), true),
        };
        slots.insert(device, Arc::downgrade(&slot));
        drop(slots);
        if load {
            let loading = Arc::clone(&slot);
            let started = std::thread::Builder::new()
                .name("detect-engine".into())
                .spawn(move || {
                    let model = &self.model;
                    loading.load(&self.bytes, &self.options, &model.plan, model.size);
                });
            if let Err(error) = started {
                *slot.progress() = Progress::Cpu(Some(failed(device, error)));
            }
        }
        slot
    }
}

/// tract's threads for `--threads`: none given (or 0) is one.
fn thread_count(asked: Option<usize>) -> usize {
    asked.unwrap_or(1).max(1)
}

/// This machine's processor threads, at most what `--threads` takes.
pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS))
}

/// The most threads that can be asked for.
pub const MAX_THREADS: usize = 64;

/// The process's model, loading the built-in one if none was installed.
pub fn shared() -> anyhow::Result<Arc<Model>> {
    install(None, None)
}

/// The model as a camera's settings ask for it (`device`, `threads`), without
/// waiting for its accelerator. `again`: the settings were saved, so an
/// accelerator that failed before is tried again.
pub fn for_camera(settings: &DetectSettings, again: bool) -> anyhow::Result<Arc<Model>> {
    process(None, None, &EngineOptions::default())?.model_for(
        settings.device,
        usize::from(settings.threads),
        again,
    )
}

/// The device the program was started with, and whether an ONNX Runtime
/// library is there: what the settings form says about them.
pub fn started_with() -> (Device, bool) {
    process(None, None, &EngineOptions::default()).map_or((Device::Auto, false), |process| {
        let options = &process.options;
        (
            options.device,
            crate::engine::runtime_present(options.onnxruntime.as_deref()),
        )
    })
}

/// The process's classes (empty if the model cannot load).
pub fn shared_classes() -> Arc<ClassList> {
    shared().map_or_else(
        |_| Arc::new(ClassList::default()),
        |model| Arc::clone(&model.classes),
    )
}

/// One object the detector found, in coordinates normalised to the picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// The class's index in the model's output.
    pub class: usize,
    /// The class's id (`car`, `dog`…): the event kind.
    pub id: Arc<str>,
    pub label: Arc<str>,
    pub score: f32,
    /// `[x, y, width, height]`, 0..1.
    pub rect: [f32; 4],
}

impl Detection {
    /// Where it stands: the middle of its box's bottom edge.
    pub fn foot(&self) -> (f32, f32) {
        (
            self.rect[0] + self.rect[2] / 2.0,
            self.rect[1] + self.rect[3],
        )
    }
}

impl Model {
    pub fn load(bytes: &[u8], name: String, classes: ClassList) -> anyhow::Result<Self> {
        Self::load_with(bytes, name, classes, &EngineOptions::default())
    }

    /// Load the model on tract, then on the accelerator `options` ask for
    /// when one is asked for (or found, for [`Device::Auto`]) and gives the
    /// same answers as tract on a test picture.
    pub fn load_with(
        bytes: &[u8],
        name: String,
        classes: ClassList,
        options: &EngineOptions,
    ) -> anyhow::Result<Self> {
        let model = optimized(bytes)?;
        let shape = model
            .input_fact(0)?
            .shape
            .as_concrete()
            .map(<[usize]>::to_vec);
        let size = match shape.as_deref() {
            Some([1, 3, h, w]) if h == w && *h % 32 == 0 => *h,
            other => anyhow::bail!(
                "{name}: expected a YOLOX model with a fixed square input [1, 3, N, N], found {other:?}"
            ),
        };
        // Output columns: x, y, w, h, objectness, then one score per class.
        let columns = model
            .output_fact(0)?
            .shape
            .as_concrete()
            .filter(|shape| shape.len() == 3)
            .map(|shape| shape[2]);
        if let Some(columns) = columns {
            anyhow::ensure!(
                columns >= 5 && columns - 5 == classes.len(),
                "{name}: the model has {} classes but its class file lists {}",
                columns.saturating_sub(5),
                classes.len()
            );
        }
        let plan = runnable(model, options.threads)?;
        let slot = Slot::new(options.device, Progress::Loading);
        slot.load(bytes, options, &plan, size);
        Ok(Self {
            plan,
            slot: Arc::new(slot),
            size,
            name,
            classes: Arc::new(classes),
        })
    }

    /// What runs the model now.
    pub fn engine(&self) -> EngineStatus {
        let on = |device| EngineStatus {
            device,
            starting: None,
            fallback: None,
        };
        match &*self.slot.progress() {
            Progress::Ready(accelerator) => on(accelerator.runner.device()),
            // Automatic finding nothing is no news, so neither is its search.
            Progress::Loading => EngineStatus {
                starting: Some(self.slot.wanted).filter(|device| *device != Device::Auto),
                ..on(Device::Cpu)
            },
            Progress::Cpu(fallback) => EngineStatus {
                fallback: fallback.clone(),
                ..on(Device::Cpu)
            },
        }
    }

    /// The ONNX Runtime library in use, for `--check`.
    pub fn runtime_library(&self) -> Option<String> {
        self.slot
            .accelerator()
            .map(|accelerator| accelerator.runner.library().to_owned())
    }

    /// Run the model on one input, on the accelerator while it works, else
    /// on tract. A picture the accelerator fails is run on tract; after
    /// [`GIVE_UP_AFTER`] failures in a row the model stays there.
    fn infer<R>(&self, input: Vec<f32>, decode: crate::engine::Decode<'_, R>) -> anyhow::Result<R> {
        if let Some(accelerator) = self.slot.accelerator() {
            match accelerator.runner.run(&input, self.size, decode) {
                Ok(found) => {
                    accelerator.failures.store(0, Ordering::Release);
                    return Ok(found);
                }
                Err(error) => self.slot.failed_picture(&accelerator, &error),
            }
        }
        run_tract(&self.plan, self.size, input, decode)
    }

    /// Every class's objects in an RGB picture (`width × height`, rows
    /// packed) above `min_score`.
    pub fn detect(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        min_score: f32,
    ) -> anyhow::Result<Vec<Detection>> {
        self.detect_classes(
            rgb,
            width,
            height,
            &vec![Some(min_score); self.classes.len()],
        )
    }

    /// The objects of the classes with a threshold (`thresholds[i]` for class
    /// `i`, `None`: not wanted), each at or above its own.
    pub fn detect_classes(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        thresholds: &[Option<f32>],
    ) -> anyhow::Result<Vec<Detection>> {
        let Some(lowest) = thresholds.iter().flatten().copied().reduce(f32::min) else {
            return Ok(vec![]);
        };
        anyhow::ensure!(
            width > 0 && height > 0 && rgb.len() >= width * height * 3,
            "picture of {width}×{height} has {} bytes",
            rgb.len()
        );
        let (input, ratio) = letterbox(rgb, width, height, self.size);
        self.infer(input, &|shape, data| {
            self.decode(shape, data, ratio, (width, height), thresholds, lowest)
        })
    }

    /// The detections in the model's raw output (`shape`, `data`) for a
    /// picture of `width × height` letterboxed at `ratio`.
    fn decode(
        &self,
        shape: &[usize],
        data: &[f32],
        ratio: f32,
        (width, height): (usize, usize),
        thresholds: &[Option<f32>],
        lowest: f32,
    ) -> anyhow::Result<Vec<Detection>> {
        let rows = shape.get(1).copied().unwrap_or(0);
        let columns = shape.get(2).copied().unwrap_or(0);
        anyhow::ensure!(
            shape.len() == 3
                && columns == 5 + self.classes.len()
                && rows == anchors(self.size)
                && data.len() >= rows * columns,
            "unexpected output shape {shape:?} for {} classes",
            self.classes.len()
        );
        let mut candidates = Vec::new();
        for (row, (grid_x, grid_y, stride)) in grid(self.size).enumerate() {
            let values = &data[row * columns..(row + 1) * columns];
            let objectness = values[4];
            if objectness < lowest {
                continue;
            }
            let mut best: Option<(usize, f32)> = None;
            for (index, class_score) in values[5..].iter().enumerate() {
                let score = objectness * class_score;
                let wanted = thresholds
                    .get(index)
                    .copied()
                    .flatten()
                    .is_some_and(|threshold| score >= threshold);
                if wanted && best.is_none_or(|(_, top)| score > top) {
                    best = Some((index, score));
                }
            }
            let Some((class, score)) = best else {
                continue;
            };
            let Some(info) = self.classes.get(class) else {
                continue;
            };
            let stride = stride as f32;
            let cx = (values[0] + grid_x as f32) * stride / ratio;
            let cy = (values[1] + grid_y as f32) * stride / ratio;
            let w = values[2].exp() * stride / ratio;
            let h = values[3].exp() * stride / ratio;
            let rect = clamp_rect(
                (cx - w / 2.0) / width as f32,
                (cy - h / 2.0) / height as f32,
                w / width as f32,
                h / height as f32,
            );
            if rect[2] > 0.0 && rect[3] > 0.0 {
                candidates.push(Detection {
                    class,
                    id: Arc::clone(&info.id),
                    label: Arc::clone(&info.label),
                    score,
                    rect,
                });
            }
        }
        Ok(suppress(candidates))
    }
}

fn optimized(bytes: &[u8]) -> anyhow::Result<TypedModel> {
    tract_onnx::onnx()
        .model_for_read(&mut std::io::Cursor::new(bytes))?
        .into_optimized()
}

/// The model ready to run on `threads` CPU threads.
fn runnable(model: TypedModel, threads: Option<usize>) -> anyhow::Result<Plan> {
    match crate::engine::tract_executor(threads)? {
        Some(executor) => {
            model.into_runnable_with_options(&tract_onnx::tract_core::runtime::RunOptions {
                executor: Some(executor),
                ..Default::default()
            })
        }
        None => model.into_runnable(),
    }
}

fn run_tract<R>(
    plan: &Plan,
    size: usize,
    input: Vec<f32>,
    decode: crate::engine::Decode<'_, R>,
) -> anyhow::Result<R> {
    let input = tract_ndarray::Array4::from_shape_vec((1, 3, size, size), input)?;
    let outputs = plan.run(tvec!(Tensor::from(input).into()))?;
    let output = outputs[0].to_plain_array_view::<f32>()?;
    let data = output
        .as_slice()
        .ok_or_else(|| anyhow::anyhow!("output is not contiguous"))?;
    decode(output.shape(), data)
}

/// The accelerator, if its answers on a test picture are tract's (this also
/// runs it once, so a device that fails on its first picture fails here, and
/// the first camera's picture is not the slow one).
fn check_agrees(plan: &Plan, size: usize, runner: OrtRunner) -> Result<OrtRunner, Fallback> {
    let device = runner.device();
    let (input, _) = letterbox(&test_picture(64, 48), 64, 48, size);
    let copy = |shape: &[usize], data: &[f32]| Ok((shape.to_vec(), data.to_vec()));
    let reference = run_tract(plan, size, input.clone(), &copy)
        .map_err(|e| failed(device, format!("{e:#}")))?;
    let answer = runner
        .run(&input, size, &copy)
        .map_err(|e| failed(device, format!("{e:#}")))?;
    if answer.0 != reference.0 || !outputs_agree(&reference.1, &answer.1) {
        return Err(failed(
            device,
            format!(
                "its results differ from the CPU's (output {:?}, expected {:?})",
                answer.0, reference.0
            ),
        ));
    }
    tracing::info!(device = device.id(), library = %runner.library(), "Detection on an accelerator");
    Ok(runner)
}

/// The sightings worth tracking: a chosen class with a shape the camera
/// allows, and a confidence and size the camera allows, or the watched area it
/// stands in; not standing in an ignored area for its class. Whether
/// a watched area is needed is decided per object, later (`crate::objects`):
/// an object outside one is still followed and drawn.
pub fn keep(detections: Vec<Detection>, settings: &DetectSettings) -> Vec<Detection> {
    detections
        .into_iter()
        .filter(|d| {
            settings.class(&d.id).is_some_and(|choice| {
                let sure = |confidence: u8| d.score >= f32::from(confidence) / 100.0;
                choice.fits_shape(d.rect)
                    && ((sure(choice.confidence) && choice.fits_size(d.rect)) || {
                        let (x, y) = d.foot();
                        settings.watched_zones().any(|zone| {
                            zone.applies_to(&d.id)
                                && zone.contains(x, y)
                                && zone.fits_size(choice, d.rect)
                                && sure(zone.confidence(choice))
                        })
                    })
            })
        })
        .filter(|d| {
            let (x, y) = d.foot();
            !settings.ignored(&d.id, x, y)
        })
        .collect()
}

/// Whether two runs of the model agree: the same values, give or take what
/// a GPU's arithmetic changes.
fn outputs_agree(expected: &[f32], found: &[f32]) -> bool {
    expected.len() == found.len()
        && expected
            .iter()
            .zip(found)
            .all(|(a, b)| (a - b).abs() <= 2e-2 + 2e-2 * a.abs())
}

/// A test picture with edges and colours (not only grey), `width × height` RGB.
fn test_picture(width: usize, height: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let inside =
                (width / 4..3 * width / 4).contains(&x) && (height / 3..height).contains(&y);
            rgb.extend_from_slice(&if inside {
                [200, 40, 30]
            } else {
                [(x * 255 / width) as u8, (y * 255 / height) as u8, 128]
            });
        }
    }
    rgb
}

fn anchors(size: usize) -> usize {
    STRIDES.iter().map(|s| (size / s) * (size / s)).sum()
}

/// Each output row's grid cell and stride, in the model's order.
fn grid(size: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    STRIDES.into_iter().flat_map(move |stride| {
        let cells = size / stride;
        (0..cells).flat_map(move |y| (0..cells).map(move |x| (x, y, stride)))
    })
}

fn clamp_rect(x: f32, y: f32, w: f32, h: f32) -> [f32; 4] {
    let x0 = x.clamp(0.0, 1.0);
    let y0 = y.clamp(0.0, 1.0);
    let x1 = (x + w).clamp(0.0, 1.0);
    let y1 = (y + h).clamp(0.0, 1.0);
    [x0, y0, x1 - x0, y1 - y0]
}

/// The model's input (planar BGR, 0–255) and the scale applied: the picture
/// scaled to fit, at the top left, the rest grey.
fn letterbox(rgb: &[u8], width: usize, height: usize, size: usize) -> (Vec<f32>, f32) {
    let ratio = (size as f32 / width as f32).min(size as f32 / height as f32);
    let scaled_w = ((width as f32 * ratio).round() as usize).clamp(1, size);
    let scaled_h = ((height as f32 * ratio).round() as usize).clamp(1, size);
    let plane = size * size;
    let mut input = vec![PAD; 3 * plane];
    for y in 0..scaled_h {
        let source_y = ((y as f32 + 0.5) / ratio) as usize;
        let source_y = source_y.min(height - 1);
        for x in 0..scaled_w {
            let source_x = (((x as f32 + 0.5) / ratio) as usize).min(width - 1);
            let pixel = (source_y * width + source_x) * 3;
            let at = y * size + x;
            input[at] = f32::from(rgb[pixel + 2]); // B
            input[plane + at] = f32::from(rgb[pixel + 1]); // G
            input[2 * plane + at] = f32::from(rgb[pixel]); // R
        }
    }
    (input, ratio)
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Non-maximum suppression within each class: one box per object of a class.
fn suppress(mut candidates: Vec<Detection>) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.truncate(MAX_CANDIDATES);
    let mut kept: Vec<Detection> = Vec::new();
    for detection in candidates {
        if kept.iter().all(|other| {
            other.class != detection.class || iou(&other.rect, &detection.rect) < NMS_IOU
        }) {
            kept.push(detection);
        }
    }
    kept
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_grid_matches_the_models_output_rows() {
        assert_eq!(anchors(416), 52 * 52 + 26 * 26 + 13 * 13);
        assert_eq!(grid(416).count(), anchors(416));
        assert_eq!(grid(416).nth(52), Some((0, 1, 8)));
        assert_eq!(grid(416).last(), Some((12, 12, 32)));
    }

    #[test]
    fn a_wide_picture_sits_at_the_top_left_with_grey_below() {
        let rgb = [200u8, 100, 50].repeat(32 * 16);
        let (input, ratio) = letterbox(&rgb, 32, 16, 64);
        assert_eq!(ratio, 2.0);
        assert_eq!(input[0], 50.0, "blue first");
        assert_eq!(input[64 * 64], 100.0);
        assert_eq!(input[2 * 64 * 64], 200.0);
        assert_eq!(input[40 * 64], PAD, "below the picture");
    }

    pub(crate) fn found(class: usize, id: &str, score: f32, rect: [f32; 4]) -> Detection {
        Detection {
            class,
            id: Arc::from(id),
            label: Arc::from(id),
            score,
            rect,
        }
    }

    #[test]
    fn overlapping_boxes_of_one_class_keep_the_surest() {
        let detection =
            |class: usize, score: f32, x: f32| found(class, "c", score, [x, 0.1, 0.2, 0.5]);
        let kept = suppress(vec![
            detection(0, 0.6, 0.11),
            detection(0, 0.9, 0.1),
            detection(0, 0.8, 0.6),
            detection(2, 0.7, 0.1),
        ]);
        let scores: Vec<f32> = kept.iter().map(|d| d.score).collect();
        assert_eq!(scores, vec![0.9, 0.8, 0.7]);
    }

    #[test]
    fn settings_keep_only_chosen_classes_at_their_own_confidence() {
        let rect = [0.1, 0.1, 0.1, 0.3];
        let found = vec![
            found(0, "person", 0.8, rect),
            found(0, "person", 0.3, rect),
            found(16, "dog", 0.9, rect),
            found(2, "car", 0.6, rect),
        ];
        let settings = DetectSettings {
            classes: vec![
                crate::settings::ClassChoice::new("person", 50),
                crate::settings::ClassChoice::new("car", 70),
            ],
            ..DetectSettings::default()
        };
        let kept = keep(found, &settings);
        assert_eq!(kept.len(), 1);
        assert_eq!(&*kept[0].id, "person");
    }

    #[test]
    fn a_class_keeps_only_boxes_of_its_size_and_shape() {
        let person = crate::settings::ClassChoice {
            min_size: 1.0,
            max_size: 20.0,
            min_ratio: 0.2,
            max_ratio: 1.0,
            ..crate::settings::ClassChoice::new("person", 50)
        };
        let settings = DetectSettings {
            classes: vec![person],
            ..DetectSettings::default()
        };
        let kept =
            |rect: [f32; 4]| !keep(vec![found(0, "person", 0.9, rect)], &settings).is_empty();
        assert!(
            kept([0.1, 0.1, 0.1, 0.3]),
            "3% of the picture, 0.33 wide per high"
        );
        assert!(!kept([0.1, 0.1, 0.05, 0.1]), "0.5%: too small");
        assert!(!kept([0.0, 0.0, 0.5, 0.6]), "30%: too large");
        assert!(!kept([0.1, 0.1, 0.3, 0.1]), "3 wide per high: too wide");
        assert!(
            !kept([0.1, 0.1, 0.02, 0.5]),
            "0.04 wide per high: too narrow"
        );
    }

    #[test]
    fn an_object_outside_the_watched_areas_is_kept_but_not_in_an_ignored_one() {
        let square = |x0: f32, x1: f32| vec![[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]];
        let zone = |id: &str, kind, points| crate::settings::Zone {
            id: id.into(),
            name: String::new(),
            kind,
            points,
            classes: vec![],
            size_limits: vec![],
            frames: 3,
            loiter_sec: 0.0,
            min_speed_kmh: 0.0,
            sides_m: [0.0; 4],
            events: true,
            alerts: true,
        };
        let settings = DetectSettings {
            classes: vec![crate::settings::ClassChoice::new("person", 50)],
            zones: vec![
                zone("road", crate::settings::ZoneKind::Include, square(0.0, 0.5)),
                zone("tree", crate::settings::ZoneKind::Exclude, square(0.8, 1.0)),
            ],
            ..DetectSettings::default()
        };
        let at = |x: f32| found(0, "person", 0.9, [x, 0.2, 0.05, 0.3]);
        let kept = keep(vec![at(0.1), at(0.6), at(0.9)], &settings);
        let xs: Vec<f32> = kept.iter().map(|d| d.rect[0]).collect();
        assert_eq!(
            xs,
            vec![0.1, 0.6],
            "outside the watched area: still followed"
        );
    }

    #[test]
    fn a_class_file_that_does_not_match_the_model_is_refused() {
        let classes = ClassList::parse(
            r#"{"name": "T", "classes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}]}"#,
        )
        .unwrap();
        let error = Model::load(BUILT_IN, "m".into(), classes)
            .err()
            .map(|e| e.to_string());
        assert!(error.is_some_and(|e| e.contains("80 classes")), "refused");
    }

    fn tract_only() -> EngineOptions {
        EngineOptions {
            device: Device::Cpu,
            ..EngineOptions::default()
        }
    }

    #[test]
    fn more_threads_give_the_same_answers() {
        let classes = || ClassList::built_in().unwrap();
        let one = Model::load_with(BUILT_IN, "one".into(), classes(), &tract_only()).unwrap();
        let four = Model::load_with(
            BUILT_IN,
            "four".into(),
            classes(),
            &EngineOptions {
                threads: Some(4),
                ..tract_only()
            },
        )
        .unwrap();
        let (input, _) = letterbox(&test_picture(416, 234), 416, 234, one.size);
        let copy = |_: &[usize], data: &[f32]| Ok(data.to_vec());
        let a = run_tract(&one.plan, one.size, input.clone(), &copy).unwrap();
        let b = run_tract(&four.plan, four.size, input, &copy).unwrap();
        assert!(outputs_agree(&a, &b));
        assert_eq!(four.engine().device, Device::Cpu);
    }

    #[test]
    fn the_cpu_asked_for_is_tract_with_nothing_to_explain() {
        let model = Model::load_with(
            BUILT_IN,
            "m".into(),
            ClassList::built_in().unwrap(),
            &tract_only(),
        )
        .unwrap();
        assert_eq!(
            model.engine(),
            EngineStatus {
                device: Device::Cpu,
                starting: None,
                fallback: None
            }
        );
        assert_eq!(model.runtime_library(), None);
    }

    #[test]
    fn an_accelerator_that_cannot_load_leaves_detection_on_the_cpu_saying_why() {
        if !Device::Cuda.offered() || std::env::var_os("ORT_DYLIB_PATH").is_some() {
            return;
        }
        let model = Model::load_with(
            BUILT_IN,
            "m".into(),
            ClassList::built_in().unwrap(),
            &EngineOptions {
                device: Device::Cuda,
                onnxruntime: Some(std::env::temp_dir().join("nw-detect-no-onnxruntime")),
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let engine = model.engine();
        assert_eq!(engine.device, Device::Cpu);
        let fallback = engine.fallback.unwrap();
        assert_eq!(fallback.wanted, Device::Cuda);
        assert!(!fallback.short.is_empty());
        let grey = vec![128u8; 640 * 360 * 3];
        assert!(
            model.detect(&grey, 640, 360, 0.5).unwrap().is_empty(),
            "still detects"
        );
    }

    /// Put `model` on `runner`.
    #[cfg(feature = "onnxruntime")]
    fn accelerated(model: &Model, runner: OrtRunner) -> Arc<Accelerator> {
        let accelerator = Arc::new(Accelerator {
            runner,
            failures: AtomicU32::new(0),
        });
        *model.slot.progress() = Progress::Ready(Arc::clone(&accelerator));
        accelerator
    }

    fn process_of(options: EngineOptions) -> &'static Process {
        let classes = ClassList::built_in().unwrap();
        let model = Model::load_with(BUILT_IN, "m".into(), classes, &options).unwrap();
        Box::leak(Box::new(Process::new(
            Arc::new(model),
            Cow::Borrowed(BUILT_IN),
            options,
        )))
    }

    #[test]
    fn cameras_share_what_they_choose_alike_and_only_that() {
        let process = process_of(tract_only());
        let as_started = process.model_for(Device::Auto, 0, false).unwrap();
        assert!(Arc::ptr_eq(&as_started.plan, &process.model.plan));
        assert!(Arc::ptr_eq(&as_started.slot, &process.model.slot));
        if cores() < 2 {
            return;
        }
        let one = process.model_for(Device::Cpu, 2, false).unwrap();
        let other = process.model_for(Device::Auto, 2, false).unwrap();
        assert!(Arc::ptr_eq(&one.plan, &other.plan), "one pool of 2 threads");
        assert!(!Arc::ptr_eq(&one.plan, &process.model.plan));
        let gone = Arc::downgrade(&one.plan);
        drop((one, other));
        assert!(gone.upgrade().is_none(), "freed with its last camera");
        let more = process.model_for(Device::Cpu, 64, false).unwrap();
        let all = process.model_for(Device::Cpu, cores(), false).unwrap();
        assert!(Arc::ptr_eq(&more.plan, &all.plan), "never more than cores");
    }

    #[test]
    fn a_camera_detects_on_the_cpu_while_its_device_loads_and_after_it_fails() {
        if !Device::Cuda.offered() || std::env::var_os("ORT_DYLIB_PATH").is_some() {
            return;
        }
        let process = process_of(EngineOptions {
            onnxruntime: Some(std::env::temp_dir().join("nw-detect-no-onnxruntime")),
            ..tract_only()
        });
        let grey = vec![128u8; 64 * 36 * 3];
        let settle = |model: &Model| {
            for _ in 0..500 {
                if model.engine().starting.is_none() {
                    return model.engine();
                }
                assert!(model.detect(&grey, 64, 36, 0.5).is_ok(), "while loading");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("still loading");
        };
        let camera = process.model_for(Device::Cuda, 0, false).unwrap();
        let engine = settle(&camera);
        assert_eq!(engine.device, Device::Cpu);
        let fallback = engine.fallback.expect("says why");
        assert_eq!(fallback.wanted, Device::Cuda);
        assert!(camera.detect(&grey, 64, 36, 0.5).is_ok());
        // Another camera on the CPU has nothing to do with it.
        let cpu = process.model_for(Device::Cpu, 0, false).unwrap();
        assert_eq!(cpu.engine().fallback, None);
        // Not tried again by itself, but when the settings are saved, for
        // every camera on that device.
        let second = process.model_for(Device::Cuda, 0, false).unwrap();
        assert!(Arc::ptr_eq(&camera.slot, &second.slot));
        assert_eq!(second.engine().starting, None);
        // Someone else's marker: a new attempt replaces it.
        *camera.slot.progress() = Progress::Cpu(Some(failed(Device::Cuda, "marker")));
        let again = process.model_for(Device::Cuda, 0, true).unwrap();
        settle(&again);
        let why = camera.engine().fallback.unwrap().why;
        assert!(!why.contains("marker"), "{why}");
    }

    #[test]
    fn a_device_of_another_system_is_the_cpu_saying_so() {
        let Some(foreign) = [Device::DirectMl, Device::OpenVino, Device::Cuda]
            .into_iter()
            .find(|device| !device.offered())
        else {
            return;
        };
        let model = process_of(tract_only())
            .model_for(foreign, 0, true)
            .unwrap();
        let engine = model.engine();
        assert_eq!((engine.device, engine.starting), (Device::Cpu, None));
        assert!(engine
            .fallback
            .unwrap()
            .why
            .contains("not available on this system"));
    }

    /// Run with `ORT_DYLIB_PATH` naming an ONNX Runtime library (1.18 or
    /// newer) to compare the engines; skipped without one.
    #[cfg(feature = "onnxruntime")]
    #[test]
    fn onnx_runtime_gives_tracts_answers() {
        let Some(library) = std::env::var_os("ORT_DYLIB_PATH")
            .map(PathBuf::from)
            .filter(|path| path.is_file())
        else {
            eprintln!("skipped: set ORT_DYLIB_PATH to an ONNX Runtime library to compare engines");
            return;
        };
        let model = Model::load_with(
            BUILT_IN,
            "m".into(),
            ClassList::built_in().unwrap(),
            &tract_only(),
        )
        .unwrap();
        let runner = crate::engine::on_cpu(BUILT_IN, &library).unwrap();
        let copy = |shape: &[usize], data: &[f32]| Ok((shape.to_vec(), data.to_vec()));
        let pictures = [
            (416, 234, test_picture(416, 234)),
            (640, 360, vec![128u8; 640 * 360 * 3]),
            (300, 400, test_picture(300, 400)),
        ];
        for (width, height, rgb) in &pictures {
            let (input, _) = letterbox(rgb, *width, *height, model.size);
            let (tract_shape, tract) =
                run_tract(&model.plan, model.size, input.clone(), &copy).unwrap();
            let (ort_shape, ort) = runner.run(&input, model.size, &copy).unwrap();
            assert_eq!(tract_shape, ort_shape);
            let worst = tract
                .iter()
                .zip(&ort)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-3, "{width}×{height}: outputs differ by {worst}");
        }
        let (width, height, rgb) = &pictures[0];
        let on_tract = model.detect(rgb, *width, *height, 0.01).unwrap();
        let runner =
            check_agrees(&model.plan, model.size, runner).expect("ONNX Runtime agrees with tract");
        accelerated(&model, runner);
        assert_eq!(model.engine().device, Device::Cpu);
        assert!(model.runtime_library().is_some(), "ONNX Runtime ran it");
        let on_ort = model.detect(rgb, *width, *height, 0.01).unwrap();
        assert_eq!(on_tract.len(), on_ort.len());
        for (a, b) in on_tract.iter().zip(&on_ort) {
            assert_eq!(a.class, b.class);
            assert!((a.score - b.score).abs() < 1e-3);
            for (x, y) in a.rect.iter().zip(&b.rect) {
                assert!((x - y).abs() < 1e-3);
            }
        }
    }

    /// As above, with `ORT_DYLIB_PATH`: an accelerator that fails every
    /// picture loses none of them and is given up for good.
    #[cfg(feature = "onnxruntime")]
    #[test]
    fn an_accelerator_that_keeps_failing_is_given_up() {
        let Some(library) = std::env::var_os("ORT_DYLIB_PATH")
            .map(PathBuf::from)
            .filter(|path| path.is_file())
        else {
            eprintln!("skipped: set ORT_DYLIB_PATH to an ONNX Runtime library");
            return;
        };
        let classes = ClassList::built_in().unwrap();
        let model = Model::load_with(BUILT_IN, "m".into(), classes, &tract_only()).unwrap();
        let mut runner = crate::engine::on_cpu(BUILT_IN, &library).unwrap();
        runner.break_input();
        runner.device = Device::Cuda;
        let accelerator = accelerated(&model, runner);
        let grey = vec![128u8; 640 * 360 * 3];
        for picture in 1..=GIVE_UP_AFTER {
            assert_eq!(model.engine().device, Device::Cuda, "picture {picture}");
            assert!(model.detect(&grey, 640, 360, 0.5).is_ok(), "run on the CPU");
        }
        accelerator.failures.store(0, Ordering::Release); // a late success elsewhere
        let engine = model.engine();
        assert_eq!(engine.device, Device::Cpu);
        assert_eq!(engine.fallback.unwrap().short, "CUDA failed");
        assert!(model.detect(&grey, 640, 360, 0.5).is_ok());
    }

    #[test]
    fn the_built_in_model_loads_and_finds_nothing_in_a_grey_picture() {
        let model = shared().unwrap();
        assert_eq!(model.size, 416);
        assert_eq!(model.classes.len(), 80);
        let grey = vec![128u8; 640 * 360 * 3];
        assert!(model.detect(&grey, 640, 360, 0.5).unwrap().is_empty());
        assert!(model
            .detect_classes(&grey, 640, 360, &vec![None; 80])
            .unwrap()
            .is_empty());
    }
}
