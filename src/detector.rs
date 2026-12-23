//! Object detection with a YOLOX model (Apache-2.0, trained on COCO), and the
//! user's own models beside it ([`crate::models`]), run by tract, a pure-Rust ONNX runtime: no native libraries to ship. An
//! accelerator ONNX Runtime can use runs it instead when one is asked for
//! and works ([`crate::engine`]); tract stays loaded to take over.
//!
//! Each model is loaded once per process ([`install`], [`shared`]); a camera
//! runs the ones whose classes it chose ([`for_camera`], [`Detectors`]), where
//! its settings say, and cameras with the same choice share them. A picture goes in as RGB of any size; it is
//! letterboxed to the model's square input as YOLOX was trained (top-left,
//! grey 114 padding, BGR, 0–255), and the raw grid output is decoded and
//! thinned with per-class non-maximum suppression. What the model's classes are comes
//! from its class file ([`ClassList`]).
use crate::classes::ClassList;
use crate::engine::{Device, EngineOptions, EngineStatus, Fallback, OrtRunner};
use crate::models::Layout;
use crate::settings::DetectSettings;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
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
    fn load(
        &self,
        bytes: &[u8],
        options: &EngineOptions,
        plan: &Plan,
        size: usize,
        layout: Layout,
    ) {
        static LOADING: Mutex<()> = Mutex::new(());
        let _one = locked(&LOADING);
        let options = EngineOptions {
            device: self.wanted,
            ..options.clone()
        };
        let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::engine::accelerate(bytes, &options).and_then(|runner| {
                runner
                    .map(|runner| check_agrees(plan, size, layout, runner))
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
    pub layout: Layout,
    /// Where it came from, for the logs and `--check`.
    pub name: String,
    /// What its output columns mean.
    pub classes: Arc<ClassList>,
}

/// The models one camera runs, as one: the built-in one and the added ones it
/// chose classes of.
pub struct Detectors {
    /// Each with the index of its first class in `classes`.
    parts: Vec<(usize, Arc<Model>)>,
    /// Every class the plugin offers, the unused models' included.
    pub classes: Arc<ClassList>,
    /// Why some chosen classes are not looked for.
    pub note: Option<String>,
}

impl Detectors {
    /// The objects of the classes with a threshold, by every model that knows
    /// one of them ([`Model::detect_classes`]).
    pub fn detect_classes(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        thresholds: &[Option<f32>],
    ) -> anyhow::Result<Vec<Detection>> {
        let mut found = Vec::new();
        for (first, model) in &self.parts {
            let own = thresholds
                .get(*first..first + model.classes.len())
                .unwrap_or_default();
            for mut detection in model.detect_classes(rgb, width, height, own)? {
                detection.class += first;
                if let Some(class) = self.classes.get(detection.class) {
                    detection.id = Arc::clone(&class.id);
                    detection.label = Arc::clone(&class.label);
                }
                found.push(detection);
            }
        }
        Ok(found)
    }

    /// What runs the models now: the first with something to say about its
    /// accelerator, else the first.
    pub fn engine(&self) -> EngineStatus {
        let mut engines = self.parts.iter().map(|(_, model)| model.engine());
        let first = engines.next().unwrap_or(EngineStatus {
            device: Device::Cpu,
            starting: None,
            fallback: None,
        });
        let quiet = |engine: &EngineStatus| engine.starting.is_none() && engine.fallback.is_none();
        if !quiet(&first) {
            return first;
        }
        engines.find(|engine| !quiet(engine)).unwrap_or(first)
    }

    /// The widest input of its models: the picture they need.
    pub fn width(&self) -> usize {
        self.parts
            .iter()
            .map(|(_, model)| model.size)
            .max()
            .unwrap_or(0)
    }
}

/// A model in the user's folder, or why it does not run. Its classes stay
/// on offer either way, so cameras keep their settings for them.
struct Added {
    id: String,
    name: String,
    /// The files it was read from, as they were.
    stamp: Vec<Stamp>,
    /// Its classes a camera starts with when it chooses this model.
    start: Vec<String>,
    /// The index of its first class in the joined list.
    first: usize,
    count: usize,
    process: Result<Arc<Process>, String>,
}

type Stamp = (Option<std::time::SystemTime>, u64);

fn stamp(path: &Path) -> Stamp {
    std::fs::metadata(path).map_or((None, 0), |meta| (meta.modified().ok(), meta.len()))
}

/// A model of the plugin, as the settings form and `status.json` show it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ModelInfo {
    /// Empty: the model the plugin was started with.
    pub id: String,
    pub name: String,
    /// `ready` or `failed`.
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// How many kinds of object it knows.
    pub kinds: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<&'static str>,
    /// The side of its square input, in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<usize>,
    /// The class ids a camera starts with when it chooses this model.
    #[serde(skip)]
    pub start: Vec<String>,
}

/// Up to this many classes, choosing a model chooses them all.
const START_WITH_ALL: usize = 10;

/// The classes a camera starts with when it chooses an added model: its class
/// file's own, else the everyday ones (`usual`) it knows, else all of a few.
fn start_of(id: &str, list: &ClassList, usual: &ClassList) -> Vec<String> {
    let named = |chosen: &dyn Fn(&crate::classes::Class) -> bool| -> Vec<String> {
        list.iter()
            .filter(|class| chosen(class))
            .map(|class| format!("{id}{}{}", crate::models::SEPARATOR, class.id))
            .collect()
    };
    let own = named(&|class| class.default);
    if !own.is_empty() {
        return own;
    }
    let everyday = named(&|class| usual.find(&class.id).is_some_and(|c| c.default));
    if !everyday.is_empty() {
        return everyday;
    }
    named(&|_| list.len() <= START_WITH_ALL)
}

/// Every model of the plugin.
struct Catalogue {
    base: Arc<Process>,
    added: Vec<Added>,
    /// Files that could not even be listed: `(id, why)`.
    unread: Vec<(String, String)>,
    folder: Option<PathBuf>,
    classes: Arc<ClassList>,
}

impl Catalogue {
    /// `before`: the catalogue this one replaces, whose unchanged models are
    /// kept as they are, loaded.
    fn new(base: Arc<Process>, folder: Option<&Path>, before: Option<&Self>) -> Self {
        let options = &base.options;
        let mut lists: Vec<(String, ClassList)> = Vec::new();
        let mut unread = Vec::new();
        let mut added = Vec::new();
        let mut first = base.model.classes.len();
        for (id, path) in folder.map(crate::models::files).unwrap_or_default() {
            let list = match ClassList::load(&crate::classes::beside(&path)) {
                Ok(list) => list,
                Err(error) => {
                    let error = format!("{error:#}");
                    tracing::error!(model = %id, %error, "Model not loaded");
                    unread.push((id, error));
                    continue;
                }
            };
            if first + list.len() > crate::models::MAX_CLASSES {
                let error = format!(
                    "the models have more than {} classes together",
                    crate::models::MAX_CLASSES
                );
                tracing::error!(model = %id, %error, "Model not loaded");
                unread.push((id, error));
                continue;
            }
            let stamp = vec![stamp(&path), stamp(&crate::classes::beside(&path))];
            let kept = before.and_then(|before| {
                let same = before
                    .added
                    .iter()
                    .find(|a| a.id == id && a.stamp == stamp)?;
                same.process.as_ref().ok().map(Arc::clone)
            });
            // A model that upsets its loader must not take the others down.
            let load = || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let bytes = std::fs::read(&path)?;
                    let model = Model::load_with(&bytes, list.name.clone(), list.clone(), options)?;
                    anyhow::Ok(Arc::new(Process::new(
                        Arc::new(model),
                        Cow::Owned(bytes),
                        options.clone(),
                    )))
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the file cannot be read as a model")))
                .map_err(|error| format!("{error:#}"))
            };
            let loaded = kept.map_or_else(load, Ok);
            match &loaded {
                Ok(process) => tracing::info!(model = %id, classes = list.len(),
                    input = process.model.size, layout = process.model.layout.shown(), "Added model loaded"),
                Err(error) => tracing::error!(model = %id, %error, "Model not loaded"),
            }
            added.push(Added {
                stamp,
                start: start_of(&id, &list, &base.model.classes),
                id: id.clone(),
                name: list.name.clone(),
                first,
                count: list.len(),
                process: loaded,
            });
            first += list.len();
            lists.push((id, list));
        }
        let joined: Vec<(&str, &ClassList)> =
            lists.iter().map(|(id, list)| (&**id, list)).collect();
        let classes = if joined.is_empty() {
            Arc::clone(&base.model.classes)
        } else {
            Arc::new(base.model.classes.joined(&joined))
        };
        Self {
            base,
            added,
            unread,
            folder: folder.map(Path::to_owned),
            classes,
        }
    }

    fn models(&self) -> Vec<ModelInfo> {
        let of = |id: &str, name: &str, model: &Model, start| ModelInfo {
            id: id.into(),
            name: name.into(),
            state: "ready",
            error: None,
            kinds: model.classes.len(),
            layout: Some(model.layout.shown()),
            input: Some(model.size),
            start,
        };
        let failed = |id: &str, name: &str, kinds, error: &str| ModelInfo {
            id: id.into(),
            name: name.into(),
            state: "failed",
            error: Some(error.into()),
            kinds,
            layout: None,
            input: None,
            start: Vec::new(),
        };
        let base = &self.base.model;
        let start = DetectSettings::default_classes(&base.classes)
            .into_iter()
            .map(|choice| choice.id)
            .collect();
        std::iter::once(of("", &base.name, base, start))
            .chain(self.added.iter().map(|a| match &a.process {
                Ok(process) => of(&a.id, &a.name, &process.model, a.start.clone()),
                Err(why) => failed(&a.id, &a.name, a.count, why),
            }))
            .chain(self.unread.iter().map(|(id, why)| failed(id, id, 0, why)))
            .collect()
    }

    /// The models `settings` chose classes of.
    fn for_camera(&self, settings: &DetectSettings, again: bool) -> anyhow::Result<Detectors> {
        let run = |process: &Arc<Process>| {
            process.model_for(settings.device, usize::from(settings.threads), again)
        };
        let chosen: Vec<usize> = settings
            .classes
            .iter()
            .filter_map(|choice| self.classes.index_of(&choice.id))
            .collect();
        let uses = |first: usize, count: usize| {
            chosen
                .iter()
                .any(|index| (first..first + count).contains(index))
        };
        let mut parts = Vec::new();
        let mut notes = Vec::new();
        let base = self.base.model.classes.len();
        if uses(0, base) {
            parts.push((0, run(&self.base)?));
        }
        for added in self.added.iter().filter(|a| uses(a.first, a.count)) {
            match &added.process {
                Ok(process) => parts.push((added.first, run(process)?)),
                Err(why) => notes.push(format!("The model {} does not run: {why}", added.name)),
            }
        }
        let gone: Vec<&str> = settings
            .classes
            .iter()
            .map(|choice| choice.id.as_str())
            .filter(|id| self.classes.index_of(id).is_none())
            .collect();
        if !gone.is_empty() {
            notes.push(format!(
                "Not looked for, their model is gone: {}",
                gone.join(", ")
            ));
        }
        if parts.is_empty() {
            // Nothing (left) to look for: its device is still shown.
            parts.push((0, run(&self.base)?));
        }
        Ok(Detectors {
            parts,
            classes: Arc::clone(&self.classes),
            note: (!notes.is_empty()).then(|| notes.join("; ")),
        })
    }
}

/// One model and what cameras made of it.
struct Process {
    /// As the program was started: what a camera set to Automatic uses.
    model: Arc<Model>,
    bytes: Cow<'static, [u8]>,
    options: EngineOptions,
    /// By thread count and by device, while a camera uses them.
    plans: Mutex<HashMap<usize, Weak<TypedSimplePlan>>>,
    slots: Mutex<HashMap<Device, Weak<Slot>>>,
}

static SHARED: RwLock<Option<Arc<Catalogue>>> = RwLock::new(None);
/// Counts the catalogues installed: a session that began under another one
/// has told NeuroWatch an outdated list of classes.
static GENERATION: AtomicU64 = AtomicU64::new(0);

fn current() -> Option<Arc<Catalogue>> {
    SHARED
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Changes whenever the models do.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// Read the folder of added models again. Unchanged ones stay loaded;
/// cameras keep the models they run until they are bound again.
pub fn reload() {
    let Some(before) = current() else { return };
    let after = Catalogue::new(
        Arc::clone(&before.base),
        before.folder.as_deref(),
        Some(&before),
    );
    *SHARED
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(after));
    GENERATION.fetch_add(1, Ordering::AcqRel);
}

/// Every model: the one the plugin was started with first, then the added.
pub fn models() -> Vec<ModelInfo> {
    started().map(|all| all.models()).unwrap_or_default()
}

/// Whether added models are followed while the plugin runs, from the folder
/// NeuroWatch's desktop app knows ([`crate::library`]).
static FOLLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_followed() {
    FOLLOWED.store(true, Ordering::Release);
}

pub fn followed() -> bool {
    FOLLOWED.load(Ordering::Acquire)
}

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
    install_all(path, classes, None, options)
}

/// [`install_with`], and the models the user added to `folder` beside it. One
/// of those that cannot load is left out, with its reason in the log and in
/// the status of the cameras that chose it.
pub fn install_all(
    path: Option<&Path>,
    classes: Option<&Path>,
    folder: Option<&Path>,
    options: &EngineOptions,
) -> anyhow::Result<Arc<Model>> {
    catalogue(path, classes, folder, options).map(|all| Arc::clone(&all.base.model))
}

fn catalogue(
    path: Option<&Path>,
    classes: Option<&Path>,
    folder: Option<&Path>,
    options: &EngineOptions,
) -> anyhow::Result<Arc<Catalogue>> {
    if let Some(all) = current() {
        return Ok(all);
    }
    // One load at a time: threads that arrive together share the first's.
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = locked(&LOADING);
    if let Some(all) = current() {
        return Ok(all);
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
    let base = Arc::new(Process::new(model, bytes, options.clone()));
    let all = Arc::new(Catalogue::new(base, folder, None));
    *SHARED
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&all));
    Ok(all)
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
        self: &Arc<Self>,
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
            layout: self.model.layout,
            name: self.model.name.clone(),
            classes: Arc::clone(&self.model.classes),
        }))
    }

    fn slot(self: &Arc<Self>, device: Device, again: bool) -> Arc<Slot> {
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
            let process = Arc::clone(self);
            let started = std::thread::Builder::new()
                .name("detect-engine".into())
                .spawn(move || {
                    let model = &process.model;
                    loading.load(
                        &process.bytes,
                        &process.options,
                        &model.plan,
                        model.size,
                        model.layout,
                    );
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

fn started() -> anyhow::Result<Arc<Catalogue>> {
    catalogue(None, None, None, &EngineOptions::default())
}

/// The models a camera's settings ask for (`classes`), where they ask
/// (`device`, `threads`), without waiting for an accelerator. `again`: the
/// settings were saved, so one that failed before is tried again.
pub fn for_camera(settings: &DetectSettings, again: bool) -> anyhow::Result<Arc<Detectors>> {
    started()?.for_camera(settings, again).map(Arc::new)
}

/// The process's own model alone, for a camera that has not loaded its choice.
pub fn as_started() -> anyhow::Result<Arc<Detectors>> {
    let all = started()?;
    Ok(Arc::new(Detectors {
        parts: vec![(0, Arc::clone(&all.base.model))],
        classes: Arc::clone(&all.classes),
        note: None,
    }))
}

/// The device the program was started with, and whether an ONNX Runtime
/// library is there: what the settings form says about them.
pub fn started_with() -> (Device, bool) {
    started().map_or((Device::Auto, false), |all| {
        let options = &all.base.options;
        (
            options.device,
            crate::engine::runtime_present(options.onnxruntime.as_deref()),
        )
    })
}

/// Every model's classes (empty if the process's own cannot load).
pub fn shared_classes() -> Arc<ClassList> {
    started().map_or_else(
        |_| Arc::new(ClassList::default()),
        |all| Arc::clone(&all.classes),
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
                "{name}: expected a detection model with a fixed square input [1, 3, N, N], N a multiple of 32, found {other:?} (export it with a fixed size, not a dynamic one)"
            ),
        };
        let layout = model
            .output_fact(0)?
            .shape
            .as_concrete()
            .ok_or_else(|| "its output has no fixed size (export it without dynamic sizes or built-in suppression)".to_owned())
            .and_then(|shape| Layout::of(shape, anchors(size), classes.len()))
            .map_err(|why| anyhow::anyhow!("{name}: {why}"))?;
        let plan = runnable(model, options.threads)?;
        let slot = Slot::new(options.device, Progress::Loading);
        slot.load(bytes, options, &plan, size, layout);
        Ok(Self {
            plan,
            slot: Arc::new(slot),
            size,
            layout,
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
        let (mut input, ratio) = letterbox(rgb, width, height, self.size);
        if self.layout != Layout::Yolox {
            as_rgb_fractions(&mut input);
        }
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
        let unexpected = || {
            anyhow::anyhow!(
                "unexpected output shape {shape:?} for {} classes",
                self.classes.len()
            )
        };
        let layout = Layout::of(shape, anchors(self.size), self.classes.len())
            .ok()
            .filter(|layout| *layout == self.layout)
            .ok_or_else(unexpected)?;
        let (rows, columns) = (shape[1], shape[2]);
        anyhow::ensure!(data.len() >= rows * columns, unexpected());
        let mut candidates = Vec::new();
        // One box, its corners in the model's input, if its best class is wanted.
        let mut offer = |scores: &mut dyn Iterator<Item = f32>, corners: [f32; 4]| {
            let best = scores
                .enumerate()
                .filter(|(index, score)| {
                    thresholds
                        .get(*index)
                        .copied()
                        .flatten()
                        .is_some_and(|threshold| *score >= threshold)
                })
                .reduce(|top, next| if next.1 > top.1 { next } else { top });
            let Some((class, score)) = best else {
                return;
            };
            let Some(info) = self.classes.get(class) else {
                return;
            };
            let [x0, y0, x1, y1] = corners.map(|value| value / ratio);
            let rect = clamp_rect(
                x0 / width as f32,
                y0 / height as f32,
                (x1 - x0) / width as f32,
                (y1 - y0) / height as f32,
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
        };
        let around = |cx: f32, cy: f32, w: f32, h: f32| {
            [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
        };
        let lines = data[..rows * columns].chunks_exact(columns);
        match layout {
            Layout::Yolox => {
                for (v, (grid_x, grid_y, stride)) in lines.zip(grid(self.size)) {
                    if v[4] >= lowest {
                        let stride = stride as f32;
                        offer(
                            &mut v[5..].iter().map(|score| v[4] * score),
                            around(
                                (v[0] + grid_x as f32) * stride,
                                (v[1] + grid_y as f32) * stride,
                                v[2].exp() * stride,
                                v[3].exp() * stride,
                            ),
                        );
                    }
                }
            }
            Layout::Anchors => {
                for v in lines.filter(|v| v[4] >= lowest) {
                    offer(
                        &mut v[5..].iter().map(|score| v[4] * score),
                        around(v[0], v[1], v[2], v[3]),
                    );
                }
            }
            Layout::Columns => {
                let at = |row: usize, column: usize| data[row * columns + column];
                for column in 0..columns {
                    offer(
                        &mut (4..rows).map(|row| at(row, column)),
                        around(at(0, column), at(1, column), at(2, column), at(3, column)),
                    );
                }
            }
            Layout::Final => {
                for v in lines.filter(|v| v[4] >= lowest && v[5] >= 0.0) {
                    let class = v[5].round() as usize;
                    let mut scores =
                        (0..self.classes.len())
                            .map(|index| if index == class { v[4] } else { 0.0 });
                    offer(&mut scores, [v[0], v[1], v[2], v[3]]);
                }
            }
        }
        Ok(suppress(candidates))
    }
}

/// What an ONNX file's metadata says under `key` (YOLO exports: `names`).
pub(crate) fn exported(bytes: &[u8], key: &str) -> anyhow::Result<Option<String>> {
    let model = tract_onnx::onnx()
        .model_for_read(&mut std::io::Cursor::new(bytes))
        .map_err(|error| {
            tracing::debug!(?error, "Not read as ONNX");
            anyhow::anyhow!("the file is damaged, or is not an ONNX model")
        })?;
    Ok(model
        .properties
        .get(&format!("onnx.metadata_props.{key}"))
        .and_then(|value| {
            value
                .try_as_plain_ram()
                .ok()?
                .to_scalar::<String>()
                .ok()
                .cloned()
        }))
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
fn check_agrees(
    plan: &Plan,
    size: usize,
    layout: Layout,
    runner: OrtRunner,
) -> Result<OrtRunner, Fallback> {
    let device = runner.device();
    let (mut input, _) = letterbox(&test_picture(64, 48), 64, 48, size);
    if layout != Layout::Yolox {
        as_rgb_fractions(&mut input);
    }
    let copy = |shape: &[usize], data: &[f32]| {
        let data = match layout {
            // Its boxes come ordered by score, and scores next to nothing
            // change places: the scores themselves must agree.
            Layout::Final => data.iter().skip(4).step_by(6).copied().collect(),
            _ => data.to_vec(),
        };
        Ok((shape.to_vec(), data))
    };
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

/// YOLOX's input (planar BGR, 0–255) as every other model takes it: RGB, 0–1.
fn as_rgb_fractions(input: &mut [f32]) {
    let plane = input.len() / 3;
    let (blue, rest) = input.split_at_mut(plane);
    blue.swap_with_slice(&mut rest[plane..]);
    input.iter_mut().for_each(|value| *value /= 255.0);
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

    /// A model of `layout` and two classes, for decoding made-up outputs of a
    /// 64 × 64 input (84 cells).
    fn of_layout(layout: Layout) -> Model {
        let classes =
            r#"{"name": "T", "classes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}]}"#;
        let plan = Arc::clone(&shared().unwrap().plan);
        Model {
            plan,
            slot: Arc::new(Slot::new(Device::Cpu, Progress::Cpu(None))),
            size: 64,
            layout,
            name: "T".into(),
            classes: Arc::new(ClassList::parse(classes).unwrap()),
        }
    }

    #[test]
    fn every_layout_gives_the_same_object() {
        // On the 64-pixel input: centre (20, 12), 8 wide and 16 high, a "b"
        // at 0.8. The picture is 128 × 64, so the input is half its size.
        let cells = anchors(64);
        let mut yolox = vec![0.0; cells * 7];
        // Cell (2, 1) of stride 8: (0.5 + 2) × 8 = 20, (0.5 + 1) × 8 = 12.
        yolox[10 * 7..11 * 7].copy_from_slice(&[0.5, 0.5, 0.0, 2f32.ln(), 1.0, 0.1, 0.8]);
        let mut old = vec![0.0; 3 * cells * 7];
        old[50 * 7..51 * 7].copy_from_slice(&[20.0, 12.0, 8.0, 16.0, 1.0, 0.1, 0.8]);
        let mut columns = vec![0.0; 6 * cells];
        for (row, value) in [20.0, 12.0, 8.0, 16.0, 0.1, 0.8].into_iter().enumerate() {
            columns[row * cells + 50] = value;
        }
        let mut last = vec![0.0; 30 * 6];
        last[..6].copy_from_slice(&[16.0, 4.0, 24.0, 20.0, 0.8, 1.0]);
        for (layout, shape, data) in [
            (Layout::Yolox, [1, cells, 7], yolox),
            (Layout::Anchors, [1, 3 * cells, 7], old),
            (Layout::Columns, [1, 6, cells], columns),
            (Layout::Final, [1, 30, 6], last),
        ] {
            let model = of_layout(layout);
            let decode = |thresholds: [Option<f32>; 2]| {
                model
                    .decode(&shape, &data, 0.5, (128, 64), &thresholds, 0.5)
                    .unwrap()
            };
            let found = decode([Some(0.5); 2]);
            assert_eq!(found.len(), 1, "{layout:?}");
            assert_eq!((&*found[0].id, found[0].class), ("b", 1), "{layout:?}");
            assert!((found[0].score - 0.8).abs() < 1e-5);
            for (value, expected) in found[0].rect.iter().zip([0.25, 0.125, 0.125, 0.5]) {
                assert!(
                    (value - expected).abs() < 1e-5,
                    "{layout:?} {:?}",
                    found[0].rect
                );
            }
            assert!(
                decode([Some(0.5), None]).is_empty(),
                "{layout:?}: not chosen"
            );
            assert!(decode([None, Some(0.9)]).is_empty(), "{layout:?}: not sure");
            let other = [1, 7, 7];
            assert!(model
                .decode(&other, &data, 0.5, (128, 64), &[Some(0.5); 2], 0.5)
                .is_err());
        }
    }

    #[test]
    fn other_models_take_rgb_from_0_to_1() {
        let mut input = vec![255.0, 0.0, 51.0, 51.0, 102.0, 0.0];
        as_rgb_fractions(&mut input);
        assert_eq!(input, [0.4, 0.0, 0.2, 0.2, 1.0, 0.0]);
    }

    #[test]
    fn a_camera_runs_the_models_it_chose_classes_of() {
        let folder = std::env::temp_dir().join(format!("nw-detect-several-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let class_file = crate::classes::BUILT_IN.replace("YOLOX-Nano", "Site");
        std::fs::write(folder.join("site.onnx"), BUILT_IN).unwrap();
        std::fs::write(folder.join("site.json"), &class_file).unwrap();
        std::fs::write(folder.join("broken.onnx"), b"not a model").unwrap();
        std::fs::write(
            folder.join("broken.json"),
            r#"{"name": "Broken", "classes": [{"id": "forklift", "label": "Forklift"}]}"#,
        )
        .unwrap();
        std::fs::write(folder.join("nameless.onnx"), BUILT_IN).unwrap();
        let options = tract_only();
        let model = Model::load_with(
            BUILT_IN,
            "m".into(),
            ClassList::built_in().unwrap(),
            &options,
        )
        .unwrap();
        let base = Process::new(Arc::new(model), Cow::Borrowed(BUILT_IN), options.clone());
        let all = Catalogue::new(Arc::new(base), Some(&folder), None);
        std::fs::remove_dir_all(&folder).unwrap();

        // Every class on offer, the broken model's too: settings stay whole.
        assert_eq!(all.classes.len(), 80 + 1 + 80);
        assert_eq!(all.classes.index_of("person"), Some(0), "as it always was");
        let label = |id: &str| all.classes.find(id).map(|class| class.label.to_string());
        assert_eq!(label("person").as_deref(), Some("Person"));
        assert_eq!(label("site__person").as_deref(), Some("Person (Site)"));
        assert_eq!(label("broken__forklift").as_deref(), Some("Forklift"));

        let camera = |ids: &[&str]| {
            let classes: Vec<_> = ids
                .iter()
                .map(|id| serde_json::json!({"id": id, "confidence": 10}))
                .collect();
            let settings = crate::settings::validate(
                &serde_json::json!({"classes": classes, "device": "cpu"}),
                &all.classes,
            )
            .unwrap();
            let models = all.for_camera(&settings, false).unwrap();
            (settings, models)
        };
        let firsts = |models: &Detectors| models.parts.iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(firsts(&camera(&["person", "car"]).1), [0]);
        assert_eq!(
            firsts(&camera(&["site__car"]).1),
            [81],
            "not the built-in one"
        );
        assert_eq!(firsts(&camera(&["dog", "site__car"]).1), [0, 81]);

        let (_, models) = camera(&["dog", "broken__forklift", "gone__crane"]);
        assert_eq!(firsts(&models), [0], "the rest goes on");
        let note = models.note.unwrap();
        assert!(
            note.contains("Broken does not run") && note.contains("gone__crane"),
            "{note}"
        );

        // "default": true in its class file starts it on no camera.
        let untouched = crate::settings::validate(&serde_json::json!({}), &all.classes).unwrap();
        assert!(untouched
            .classes
            .iter()
            .all(|choice| !crate::models::is_added(&choice.id)));

        // Both models look at the picture, each for its own classes.
        let (_, models) = camera(&["person", "site__person"]);
        let mut thresholds = vec![None; all.classes.len()];
        let (width, height) = (416, 234);
        let picture = test_picture(width, height);
        let lowest = vec![Some(0.001); 80];
        let alone = all
            .base
            .model
            .detect_classes(&picture, width, height, &lowest)
            .unwrap();
        assert!(!alone.is_empty(), "something to compare");
        for (first, prefix) in [(0, ""), (81, "site__")] {
            thresholds.fill(None);
            thresholds[first..first + 80].fill(Some(0.001));
            let found = models
                .detect_classes(&picture, width, height, &thresholds)
                .unwrap();
            let named = |d: &Detection| (d.class, d.id.to_string(), d.rect);
            assert_eq!(
                found.iter().map(named).collect::<Vec<_>>(),
                alone
                    .iter()
                    .map(|d| (first + d.class, format!("{prefix}{}", d.id), d.rect))
                    .collect::<Vec<_>>()
            );
        }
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

    fn process_of(options: EngineOptions) -> Arc<Process> {
        let classes = ClassList::built_in().unwrap();
        let model = Model::load_with(BUILT_IN, "m".into(), classes, &options).unwrap();
        Arc::new(Process::new(
            Arc::new(model),
            Cow::Borrowed(BUILT_IN),
            options,
        ))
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
        let runner = check_agrees(&model.plan, model.size, model.layout, runner)
            .expect("ONNX Runtime agrees with tract");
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
