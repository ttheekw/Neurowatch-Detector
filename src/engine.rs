//! Where the model runs, and how fast.
//!
//! tract (pure Rust, on the CPU) is always there and is what runs unless
//! something else is asked for and works. With the `onnxruntime` feature (on
//! by default) the model can instead run on an accelerator through an ONNX
//! Runtime library the machine has: NVIDIA's CUDA or TensorRT, Intel's
//! OpenVINO, or DirectML on Windows. The library is loaded at run time, so a
//! package carries none and needs none.
//!
//! Nothing here stops detection: a runtime that is missing, a device that
//! cannot be used, or one whose answers differ from tract's leaves the model
//! on tract, and the camera's status says why ([`Fallback`]).
//!
//! [`Device::Auto`] on CUDA also readies TensorRT in the background, and
//! moves over to it once it is ready and agrees ([`Backend`]; the detector
//! does the moving).
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "onnxruntime")]
mod kept;

/// Where the model runs (`--device`, and `device` in a camera's settings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// An accelerator ONNX Runtime can use (CUDA, else DirectML on Windows)
    /// when an ONNX Runtime library is found, else the CPU: without one,
    /// exactly the CPU as always. On CUDA, TensorRT is readied in the
    /// background when it is installed, and used once it is ready.
    #[default]
    Auto,
    /// tract on the CPU.
    Cpu,
    /// NVIDIA GPUs (ONNX Runtime's GPU package, CUDA 12, cuDNN 9).
    Cuda,
    /// NVIDIA GPUs through TensorRT (as CUDA, plus TensorRT 10). Its first
    /// start builds an engine for the GPU, which takes minutes; it is kept.
    TensorRt,
    /// Intel CPUs, GPUs and NPUs (ONNX Runtime built with OpenVINO).
    OpenVino,
    /// Any DirectX 12 GPU on Windows (ONNX Runtime's DirectML package).
    DirectMl,
}

impl Device {
    const ALL: [Self; 6] = [
        Self::Auto,
        Self::Cpu,
        Self::Cuda,
        Self::TensorRt,
        Self::OpenVino,
        Self::DirectMl,
    ];

    /// The `--device` word.
    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
            Self::OpenVino => "openvino",
            Self::DirectMl => "directml",
        }
    }

    /// As the status says it.
    pub fn shown(self) -> &'static str {
        match self {
            Self::Auto | Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
            Self::TensorRt => "TensorRT",
            Self::OpenVino => "OpenVINO",
            Self::DirectMl => "DirectML",
        }
    }

    /// Its name in the settings form.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automatic",
            Self::Cpu => "CPU",
            Self::Cuda => "NVIDIA GPU (CUDA)",
            Self::TensorRt => "NVIDIA GPU (TensorRT)",
            Self::OpenVino => "Intel GPU, NPU or CPU (OpenVINO)",
            Self::DirectMl => "Graphics card (DirectML)",
        }
    }

    /// Whether this build offers it on this platform (ONNX Runtime ships
    /// each provider only for some).
    pub fn offered(self) -> bool {
        let nvidia = cfg!(any(
            all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ),
            all(target_os = "windows", target_arch = "x86_64")
        ));
        let accelerators = cfg!(feature = "onnxruntime");
        match self {
            Self::Auto | Self::Cpu => true,
            Self::Cuda | Self::TensorRt => accelerators && nvidia,
            Self::OpenVino => {
                accelerators
                    && cfg!(all(
                        target_arch = "x86_64",
                        any(target_os = "linux", target_os = "windows")
                    ))
            }
            Self::DirectMl => accelerators && cfg!(target_os = "windows"),
        }
    }

    /// The `--device` words this build offers here.
    pub fn choices() -> Vec<&'static str> {
        Self::offers().map(Self::id).collect()
    }

    /// What this build offers here, in the order it is shown.
    pub fn offers() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter().filter(|device| device.offered())
    }

    /// What can be chosen on this computer: Automatic, the CPU, and what the
    /// ONNX Runtime found here (`asked`, or where this build looks) can run.
    /// The settings form shows only these, so nobody is asked to install
    /// anything; a choice saved elsewhere is still taken, and falls back.
    pub fn usable(asked: Option<&std::path::Path>) -> Vec<Self> {
        Self::offers()
            .filter(|device| {
                matches!(device, Self::Auto | Self::Cpu) || provider_present(*device, asked)
            })
            .collect()
    }

    /// What [`Device::Auto`] tries, in order, before the CPU. TensorRT is
    /// not among them: its first start takes minutes, so Automatic starts on
    /// CUDA and readies it in the background (or loads the engine an earlier
    /// run built).
    fn automatic() -> impl Iterator<Item = Self> {
        [Self::Cuda, Self::DirectMl]
            .into_iter()
            .filter(|device| device.offered())
    }

    /// The accelerators to try for this choice, in order (none: tract).
    pub fn candidates(self) -> Vec<Self> {
        match self {
            Self::Auto => Self::automatic().collect(),
            Self::Cpu => vec![],
            other => vec![other],
        }
    }
}

impl std::str::FromStr for Device {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, String> {
        let choices = Self::choices().join(", ");
        let device = Self::ALL
            .into_iter()
            .find(|device| device.id() == value)
            .ok_or_else(|| format!("unknown device {value:?} (this build offers {choices})"))?;
        if !device.offered() {
            return Err(format!(
                "{value} is not available in this build on this platform (it offers {choices})"
            ));
        }
        Ok(device)
    }
}

/// How the model is run: `--device`, `--threads`, `--onnxruntime`.
#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    pub device: Device,
    /// Threads for one picture: tract's matrix products, or ONNX Runtime's
    /// CPU operators. None: tract on one thread, ONNX Runtime's own choice.
    pub threads: Option<usize>,
    /// The ONNX Runtime library (default: `ORT_DYLIB_PATH`, else beside the
    /// program: `bin/`, `onnxruntime/lib/` or `lib/` beside `bin/`).
    pub onnxruntime: Option<PathBuf>,
    /// Where TensorRT keeps the engines it builds (default: the state folder).
    pub cache: Option<PathBuf>,
}

/// Why the model is on the CPU although an accelerator was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fallback {
    /// What was asked for.
    pub wanted: Device,
    /// A few words for the status: `CUDA failed`, `no ONNX Runtime`.
    pub short: String,
    /// The reason and what to do about it, with the technical words: for the
    /// log and `--check`. The app shows [`Fallback::plainly`].
    pub why: String,
}

impl Fallback {
    pub fn new(wanted: Device, short: impl Into<String>, why: impl Into<String>) -> Self {
        Self {
            wanted,
            short: short.into(),
            why: why.into(),
        }
    }

    /// The same for the app: no library names and nothing to install by hand.
    pub fn plainly(&self) -> String {
        let hardware = match self.wanted {
            Device::Auto | Device::Cpu | Device::DirectMl => "The graphics card",
            Device::Cuda | Device::TensorRt => "The NVIDIA graphics card",
            Device::OpenVino => "The Intel accelerator",
        };
        let driver = if self.why.contains("no NVIDIA driver") {
            " Its driver is missing or too old: updating it may help."
        } else {
            ""
        };
        format!(
            "{hardware} can't be used for detection on this computer, so the processor does it.{driver} \
             Set Run detection on to Automatic to use the best this computer has."
        )
    }
}

/// What runs the model now, for the status and `--check`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineStatus {
    /// The device the model runs on ([`Device::Cpu`]: tract).
    pub device: Device,
    /// The accelerator being loaded; the CPU detects until it is ready.
    pub starting: Option<Device>,
    /// Set when an accelerator was asked for and is not used.
    pub fallback: Option<Fallback>,
}

impl EngineStatus {
    /// The status words: `CPU detection 40 ms/picture`, with
    /// ` (CUDA failed)` when the accelerator asked for is not used and
    /// ` (CUDA starting)` while it loads.
    pub fn words(&self, average: Option<Duration>) -> String {
        let mut words = format!("{} detection", self.device.shown());
        if let Some(average) = average {
            let ms = average.as_secs_f64() * 1000.0;
            words.push_str(&format!(" {:.0} ms/picture", ms.max(1.0)));
        }
        if let Some(fallback) = &self.fallback {
            words.push_str(&format!(" ({})", fallback.short));
        } else if let Some(device) = self.starting {
            words.push_str(&format!(" ({} starting)", device.shown()));
        }
        words
    }
}

/// Reads the model's first output: its shape and its values.
pub type Decode<'a, R> = &'a dyn Fn(&[usize], &[f32]) -> anyhow::Result<R>;

/// Is given the model's first output: its shape and its values.
pub type Output<'a> = &'a mut dyn FnMut(&[usize], &[f32]) -> anyhow::Result<()>;

/// The model on an accelerator, as detection runs it ([`OrtRunner`], or a
/// test's stand-in).
pub trait Runner: Send + Sync {
    /// Where it runs.
    fn device(&self) -> Device;
    /// The library it came from, for `--check`.
    fn library(&self) -> &str;
    /// Run one `[1, 3, size, size]` input; `output` is given the first
    /// output (its shape, its values).
    fn run_output(&self, input: &[f32], size: usize, output: Output<'_>) -> anyhow::Result<()>;
}

impl dyn Runner {
    /// Run one `[1, 3, size, size]` input; `decode` reads the first output.
    pub fn run<R>(&self, input: &[f32], size: usize, decode: Decode<'_, R>) -> anyhow::Result<R> {
        let mut answer = None;
        self.run_output(input, size, &mut |shape, data| {
            answer = Some(decode(shape, data)?);
            Ok(())
        })?;
        answer.ok_or_else(|| anyhow::anyhow!("the model gave no output"))
    }
}

/// How the model is started on a device. The detector goes through this
/// ([`system`] outside the tests), so the tests can stand in for ONNX
/// Runtime, the GPU and TensorRT.
pub trait Backend: Send + Sync {
    /// The model on the accelerator `options` ask for ([`accelerate`]).
    fn accelerate(
        &self,
        model: &[u8],
        options: &EngineOptions,
    ) -> Result<Option<Box<dyn Runner>>, Fallback>;

    /// Whether TensorRT built an engine for this model before, on these
    /// GPUs and with these libraries, so that it loads in seconds; and if so
    /// whether it is FP16. Never builds anything: it reads a small record,
    /// looks at a few files and hashes the model. The GPUs are asked once
    /// ([`GPUS_AT_START`], [`GPUS_IN_BACKGROUND`]); when they have not
    /// answered within `wait`, the engine is not confirmed (`None`).
    fn tensorrt_cached(
        &self,
        model: &[u8],
        options: &EngineOptions,
        wait: Duration,
    ) -> Option<bool>;

    /// TensorRT for [`Device::Auto`] from the engine
    /// [`Backend::tensorrt_cached`] found.
    fn load_tensorrt(
        &self,
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<Box<dyn Runner>, Fallback>;

    /// Whether TensorRT can be tried here, without disturbing what runs.
    fn tensorrt_available(&self, options: &EngineOptions) -> Result<(), String>;

    /// Build TensorRT's engine for the model (minutes), in half precision
    /// (`fp16`, where the GPU has it) or full. One build at a time. It is
    /// kept for the next start only once it agrees with tract
    /// ([`Built::settle`]).
    fn build_tensorrt(
        &self,
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<Built, Fallback>;

    /// Forget the engine kept for the model (it failed), so that it is built
    /// afresh.
    fn forget_tensorrt(&self, model: &[u8], options: &EngineOptions);
}

/// How long a start waits for the GPUs to say what they are, to confirm the
/// TensorRT engine kept for [`Device::Auto`]. Unanswered by then, Automatic
/// starts on CUDA, and the background asks again ([`GPUS_IN_BACKGROUND`]).
pub const GPUS_AT_START: Duration = Duration::from_secs(1);

/// How long the background waits for the GPUs to say what they are.
pub const GPUS_IN_BACKGROUND: Duration = Duration::from_secs(10);

/// A TensorRT engine just built ([`Backend::build_tensorrt`]).
pub struct Built {
    pub runner: Box<dyn Runner>,
    /// Told whether it agreed with tract: the engine is then kept for the
    /// next start, or removed.
    pub settle: Box<dyn FnOnce(bool) + Send>,
}

/// ONNX Runtime on this machine.
struct System;

/// The [`Backend`] detection uses: ONNX Runtime on this machine.
pub fn system() -> Arc<dyn Backend> {
    Arc::new(System)
}

impl Backend for System {
    fn accelerate(
        &self,
        model: &[u8],
        options: &EngineOptions,
    ) -> Result<Option<Box<dyn Runner>>, Fallback> {
        accelerate(model, options).map(|runner| runner.map(|r| Box::new(r) as Box<dyn Runner>))
    }

    fn tensorrt_cached(
        &self,
        model: &[u8],
        options: &EngineOptions,
        wait: Duration,
    ) -> Option<bool> {
        #[cfg(feature = "onnxruntime")]
        return accelerated::tensorrt_cached(model, options, wait);
        #[cfg(not(feature = "onnxruntime"))]
        {
            let _ = (model, options, wait);
            None
        }
    }

    fn load_tensorrt(
        &self,
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<Box<dyn Runner>, Fallback> {
        #[cfg(feature = "onnxruntime")]
        return accelerated::load_tensorrt(model, options, fp16)
            .map(|runner| Box::new(runner) as Box<dyn Runner>);
        #[cfg(not(feature = "onnxruntime"))]
        {
            let _ = (model, options, fp16);
            Err(no_tensorrt())
        }
    }

    fn tensorrt_available(&self, options: &EngineOptions) -> Result<(), String> {
        #[cfg(feature = "onnxruntime")]
        return accelerated::tensorrt_available(options);
        #[cfg(not(feature = "onnxruntime"))]
        {
            let _ = options;
            Err(no_tensorrt().why)
        }
    }

    fn build_tensorrt(
        &self,
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<Built, Fallback> {
        #[cfg(feature = "onnxruntime")]
        return accelerated::build_tensorrt(model, options, fp16);
        #[cfg(not(feature = "onnxruntime"))]
        {
            let _ = (model, options, fp16);
            Err(no_tensorrt())
        }
    }

    fn forget_tensorrt(&self, model: &[u8], options: &EngineOptions) {
        #[cfg(feature = "onnxruntime")]
        accelerated::forget_tensorrt(model, options);
        #[cfg(not(feature = "onnxruntime"))]
        let _ = (model, options);
    }
}

#[cfg(not(feature = "onnxruntime"))]
fn no_tensorrt() -> Fallback {
    Fallback::new(
        Device::TensorRt,
        "no TensorRT",
        "this build has no ONNX Runtime support",
    )
}

/// Let the calling thread give way to the others: TensorRT's build beside
/// live detection. Threads it starts inherit it (Linux).
pub fn lower_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: a plain call. On Linux the nice value is the calling thread's.
    unsafe {
        libc::nice(10);
    }
    #[cfg(windows)]
    // SAFETY: a plain call on the calling thread's own pseudo-handle.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// How long the last few pictures took to detect: a rolling average.
#[derive(Debug, Clone, Default)]
pub struct InferenceTimes {
    recent: VecDeque<Duration>,
}

impl InferenceTimes {
    /// Pictures the average covers.
    const KEPT: usize = 16;

    pub fn add(&mut self, took: Duration) {
        if self.recent.len() == Self::KEPT {
            self.recent.pop_front();
        }
        self.recent.push_back(took);
    }

    /// Their average, once there is one.
    pub fn average(&self) -> Option<Duration> {
        let count = u32::try_from(self.recent.len()).ok().filter(|n| *n > 0)?;
        Some(self.recent.iter().sum::<Duration>() / count)
    }

    /// Forget them (a new run).
    pub fn clear(&mut self) {
        self.recent.clear();
    }
}

/// The status text with the engine words: `<decoder> · <engine> · scaled down
/// on the GPU|CPU` (parsers read the scaling words from the end and treat
/// what is before them as the decoder). Within
/// [`crate::scaling::MAX_STATUS_CHARS`] the decoder's note is cut first, then
/// the engine words; the decoder's name (the words before its note, or
/// `NeuroWatch's pictures`, which the apps look for) and the scaling words
/// stay.
pub fn status_line(decoder: &str, engine: &str, on_gpu: bool) -> String {
    const JOIN: &str = " · ";
    const SHARED: &str = "NeuroWatch's pictures";
    let available = crate::scaling::MAX_STATUS_CHARS
        .saturating_sub(" · scaled down on the GPU".chars().count())
        .saturating_sub(JOIN.chars().count());
    let head = if decoder.starts_with(SHARED) {
        SHARED
    } else {
        decoder.split(": ").next().unwrap_or(decoder)
    };
    let room = available.saturating_sub(engine.chars().count());
    let (decoder, engine) = if decoder.chars().count() <= room {
        (decoder.to_owned(), engine.to_owned())
    } else if room > head.chars().count() {
        (shorten(decoder, room), engine.to_owned())
    } else {
        let head = if head == decoder {
            head.to_owned()
        } else {
            shorten(decoder, head.chars().count() + 1)
        };
        let room = available.saturating_sub(head.chars().count());
        (head, shorten(engine, room))
    };
    crate::scaling::status_line(&format!("{decoder}{JOIN}{engine}"), on_gpu)
}

/// `text` in at most `room` characters, ending "…" when cut.
fn shorten(text: &str, room: usize) -> String {
    if text.chars().count() <= room {
        return text.to_owned();
    }
    let kept: String = text.chars().take(room.saturating_sub(1)).collect();
    format!("{}…", kept.trim_end())
}

/// Run tract's matrix products for one picture on `threads` threads (None or
/// 1: on the calling thread, as always).
pub fn tract_executor(
    threads: Option<usize>,
) -> anyhow::Result<Option<tract_linalg::multithread::Executor>> {
    match threads {
        None | Some(0 | 1) => Ok(None),
        Some(threads) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|n| format!("detect-model-{n}"))
                .build()
                .map_err(|e| anyhow::anyhow!("a pool of {threads} threads: {e}"))?;
            Ok(Some(tract_linalg::multithread::Executor::MultiThread(
                std::sync::Arc::new(pool),
            )))
        }
    }
}

#[cfg(all(test, feature = "onnxruntime"))]
pub(crate) use accelerated::on_cpu;
#[cfg(feature = "onnxruntime")]
pub use accelerated::{accelerate, gpu_advice, runtime_candidates, OrtRunner, NOT_FOUND};
#[cfg(not(feature = "onnxruntime"))]
pub use unaccelerated::{accelerate, OrtRunner};

/// Whether the ONNX Runtime found here has the provider `device` needs (not
/// whether the hardware works: only using it says that). Loads it when found.
fn provider_present(device: Device, asked: Option<&std::path::Path>) -> bool {
    #[cfg(feature = "onnxruntime")]
    return accelerated::provider_present(device, asked);
    #[cfg(not(feature = "onnxruntime"))]
    {
        let _ = (device, asked);
        false
    }
}

/// A build without ONNX Runtime: the model only ever runs on tract.
#[cfg(not(feature = "onnxruntime"))]
mod unaccelerated {
    use super::{Decode, Device, EngineOptions, Fallback};

    /// Never made.
    pub enum OrtRunner {}

    impl OrtRunner {
        pub fn device(&self) -> Device {
            match *self {}
        }

        pub fn library(&self) -> &str {
            match *self {}
        }

        pub fn run<R>(&self, _: &[f32], _: usize, _: Decode<'_, R>) -> anyhow::Result<R> {
            match *self {}
        }
    }

    impl super::Runner for OrtRunner {
        fn device(&self) -> Device {
            match *self {}
        }

        fn library(&self) -> &str {
            match *self {}
        }

        fn run_output(&self, _: &[f32], _: usize, _: super::Output<'_>) -> anyhow::Result<()> {
            match *self {}
        }
    }

    pub fn accelerate(_: &[u8], options: &EngineOptions) -> Result<Option<OrtRunner>, Fallback> {
        match options.device.candidates().first() {
            None => Ok(None),
            Some(&wanted) => Err(Fallback::new(
                wanted,
                format!("no {}", wanted.shown()),
                "this build has no ONNX Runtime support",
            )),
        }
    }
}

#[cfg(feature = "onnxruntime")]
mod accelerated {
    use super::{kept, Device, EngineOptions, Fallback};
    use ort::ep::{DirectML, ExecutionProvider, OpenVINO, TensorRT, CUDA};
    use ort::session::{builder::GraphOptimizationLevel, Session};
    use ort::value::TensorRef;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// The library's file name.
    const LIBRARY: &str = if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so.1"
    };

    /// What OpenVINO is asked for, in turn: the best of what the machine has,
    /// then its CPU engine (some versions refuse a list naming an absent device).
    const OPENVINO_DEVICES: [&str; 3] = ["AUTO:GPU,NPU,CPU", "AUTO:GPU,CPU", "CPU"];

    /// Why there is no ONNX Runtime (`--check` lists where it looked).
    pub const NOT_FOUND: &str =
        "ONNX Runtime was not found: install ONNX Runtime 1.18 or newer (its \
        GPU package for NVIDIA) and give its library with --onnxruntime PATH or ORT_DYLIB_PATH";

    /// The model on an accelerator.
    pub struct OrtRunner {
        session: Mutex<Session>,
        input: String,
        /// Where it runs.
        pub device: Device,
        /// The library it came from, for `--check`.
        pub library: String,
    }

    impl OrtRunner {
        /// Where it runs.
        pub fn device(&self) -> Device {
            self.device
        }

        /// The library it came from, for `--check`.
        pub fn library(&self) -> &str {
            &self.library
        }

        /// Run one `[1, 3, size, size]` input; `decode` reads the first output
        /// (its shape, its values).
        pub fn run<R>(
            &self,
            input: &[f32],
            size: usize,
            decode: super::Decode<'_, R>,
        ) -> anyhow::Result<R> {
            self.with_output(input, size, decode)
        }

        fn with_output<R>(
            &self,
            input: &[f32],
            size: usize,
            decode: impl FnOnce(&[usize], &[f32]) -> anyhow::Result<R>,
        ) -> anyhow::Result<R> {
            let tensor = TensorRef::from_array_view(([1usize, 3, size, size], input))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut session = self
                .session
                .lock()
                .map_err(|_| anyhow::anyhow!("the model failed earlier"))?;
            let outputs = session
                .run(ort::inputs![self.input.as_str() => tensor])
                .map_err(|e| anyhow::anyhow!("inference failed: {e}"))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let shape: Vec<usize> = shape
                .iter()
                .map(|n| usize::try_from(*n).unwrap_or(0))
                .collect();
            decode(&shape, data)
        }
    }

    impl super::Runner for OrtRunner {
        fn device(&self) -> Device {
            self.device
        }

        fn library(&self) -> &str {
            &self.library
        }

        fn run_output(
            &self,
            input: &[f32],
            size: usize,
            output: super::Output<'_>,
        ) -> anyhow::Result<()> {
            self.with_output(input, size, output)
        }
    }

    #[cfg(test)]
    impl OrtRunner {
        /// Make every run fail.
        pub(crate) fn break_input(&mut self) {
            self.input = "no such input".into();
        }
    }

    /// Where to look for the ONNX Runtime library, in order.
    pub fn runtime_candidates(asked: Option<&Path>) -> Vec<PathBuf> {
        let exe_dir = std::env::current_exe()
            .and_then(|exe| exe.canonicalize())
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));
        asked
            .map(Path::to_path_buf)
            .into_iter()
            .chain(
                std::env::var_os("ORT_DYLIB_PATH")
                    .filter(|path| !path.is_empty())
                    .map(PathBuf::from),
            )
            .chain(exe_dir.iter().flat_map(|dir| {
                [
                    dir.join(LIBRARY),
                    dir.join("../onnxruntime/lib").join(LIBRARY),
                    dir.join("../lib").join(LIBRARY),
                ]
            }))
            .collect()
    }

    /// Load ONNX Runtime for the process (once it loaded, that one stays);
    /// the library's path.
    /// The ONNX Runtime library loaded, once one is.
    static LOADED: Mutex<Option<String>> = Mutex::new(None);

    fn load_runtime(asked: Option<&Path>) -> Result<String, String> {
        let mut loaded = LOADED.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(library) = loaded.as_ref() {
            return Ok(library.clone());
        }
        let candidates = runtime_candidates(asked);
        let found = candidates
            .iter()
            .find(|path| path.is_file())
            .ok_or_else(|| {
                tracing::debug!(looked_for = ?candidates, "No ONNX Runtime");
                NOT_FOUND.to_owned()
            })?;
        // ort checks the library's version; a broken file must not take the
        // daemon down with it.
        let committed = std::panic::catch_unwind(|| {
            ort::init_from(found).map(|env| env.with_name("nw-detect").commit())
        });
        match committed {
            Ok(Ok(_)) => {
                let library = found.display().to_string();
                *loaded = Some(library.clone());
                Ok(library)
            }
            Ok(Err(error)) => Err(format!(
                "ONNX Runtime at {} could not be loaded: {error}",
                found.display()
            )),
            Err(_) => Err(format!(
                "ONNX Runtime at {} could not be loaded",
                found.display()
            )),
        }
    }

    /// [`super::provider_present`].
    pub fn provider_present(device: Device, asked: Option<&Path>) -> bool {
        if !runtime_candidates(asked).iter().any(|path| path.is_file())
            || load_runtime(asked).is_err()
        {
            return false;
        }
        std::panic::catch_unwind(|| match device {
            Device::Auto | Device::Cpu => Ok(true),
            Device::Cuda => CUDA::default().is_available(),
            Device::TensorRt => TensorRT::default().is_available(),
            Device::OpenVino => OpenVINO::default().is_available(),
            Device::DirectMl => DirectML::default().is_available(),
        })
        .is_ok_and(|present| present.unwrap_or(false))
    }

    /// The model on the accelerator `options` asks for (None: tract, as
    /// asked or as [`Device::Auto`] found nothing), or why it is not.
    pub fn accelerate(
        model: &[u8],
        options: &EngineOptions,
    ) -> Result<Option<OrtRunner>, Fallback> {
        let candidates = options.device.candidates();
        let Some(&first) = candidates.first() else {
            return Ok(None);
        };
        let automatic = options.device == Device::Auto;
        let library = match load_runtime(options.onnxruntime.as_deref()) {
            Ok(library) => library,
            // Auto without a runtime is the CPU, as always: nothing to say.
            Err(why) if automatic => {
                tracing::debug!(%why, "Detection on the CPU");
                return Ok(None);
            }
            Err(why) => {
                let short = format!("{} not available", first.shown());
                return Err(Fallback::new(first, short, why));
            }
        };
        let mut reasons = Vec::new();
        for device in candidates {
            let kinds: &[&str] = match device {
                Device::OpenVino => &OPENVINO_DEVICES,
                _ => &[""],
            };
            let mut result = Err(String::new());
            for openvino in kinds {
                result =
                    std::panic::catch_unwind(|| session_on(model, device, openvino, options, None))
                        .unwrap_or_else(|_| Err(format!("{} stopped", device.shown())));
                if result.is_ok() {
                    break;
                }
            }
            match result {
                Ok((session, input)) => {
                    return Ok(Some(OrtRunner {
                        session: Mutex::new(session),
                        input,
                        device,
                        library,
                    }))
                }
                Err(why) => reasons.push((device, why)),
            }
        }
        if automatic {
            let reasons: Vec<String> = reasons
                .iter()
                .map(|(device, why)| format!("{}: {why}", device.shown()))
                .collect();
            tracing::info!(reasons = %reasons.join("; "), "No accelerator: detection on the CPU");
            return Ok(None);
        }
        let (device, why) = reasons
            .into_iter()
            .next()
            .unwrap_or((first, "it could not be used".into()));
        Err(Fallback::new(
            device,
            format!("{} failed", device.shown()),
            format!("{} could not be used: {why}", device.shown()),
        ))
    }

    /// Where TensorRT keeps its engines.
    fn cache_dir(options: &EngineOptions) -> PathBuf {
        options.cache.clone().unwrap_or_else(std::env::temp_dir)
    }

    /// A session on `device` and its input's name, or why not (in words).
    /// `automatic`: TensorRT for [`Device::Auto`], with FP16 or not (None:
    /// TensorRT as asked for, as always).
    fn session_on(
        model: &[u8],
        device: Device,
        openvino: &str,
        options: &EngineOptions,
        automatic: Option<bool>,
    ) -> Result<(Session, String), String> {
        let advise = |error: &dyn std::fmt::Display| {
            let error = error.to_string();
            format!("{}. ({error})", gpu_advice(device, &error))
        };
        let mut builder = Session::builder()
            .and_then(|b| {
                b.with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(Into::into)
            })
            .map_err(|e| format!("ONNX Runtime: {e}"))?;
        if let Some(threads) = options.threads.filter(|n| *n > 0) {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|e| format!("ONNX Runtime threads: {e}"))?;
        }
        let provider_present = |ep: &dyn ExecutionProvider| -> Result<(), String> {
            match ep.is_available() {
                Ok(true) => Ok(()),
                Ok(false) => Err(gpu_advice(device, "not enabled in this build")),
                Err(error) => Err(advise(&error)),
            }
        };
        match device {
            Device::Auto | Device::Cpu => {}
            Device::Cuda => {
                let cuda = CUDA::default();
                provider_present(&cuda)?;
                cuda.register(&mut builder).map_err(|e| advise(&e))?;
            }
            Device::TensorRt => {
                let cache = cache_dir(options);
                std::fs::create_dir_all(&cache).ok();
                let mut tensorrt = TensorRT::default()
                    .with_engine_cache(true)
                    .with_engine_cache_path(cache.display())
                    .with_engine_cache_prefix(kept::PREFIX)
                    .with_timing_cache(true)
                    .with_timing_cache_path(cache.display());
                if let Some(fp16) = automatic {
                    tensorrt = tensorrt.with_fp16(fp16);
                }
                provider_present(&tensorrt)?;
                tensorrt.register(&mut builder).map_err(|e| advise(&e))?;
                // What TensorRT cannot run goes to CUDA, then the CPU.
                if let Err(error) = CUDA::default().register(&mut builder) {
                    tracing::debug!(%error, "No CUDA beside TensorRT");
                }
                if automatic.is_none() {
                    tracing::info!(cache = %cache.display(),
                        "TensorRT builds its engine for this GPU on the first start: that takes minutes");
                }
            }
            Device::OpenVino => {
                let openvino = OpenVINO::default().with_device_type(openvino);
                provider_present(&openvino)?;
                openvino.register(&mut builder).map_err(|e| advise(&e))?;
            }
            Device::DirectMl => {
                let directml = DirectML::default();
                provider_present(&directml)?;
                directml.register(&mut builder).map_err(|e| advise(&e))?;
            }
        }
        let session = builder.commit_from_memory(model).map_err(|e| advise(&e))?;
        let input = session
            .inputs()
            .first()
            .map(|i| i.name().to_owned())
            .ok_or_else(|| "the model has no input".to_owned())?;
        Ok((session, input))
    }

    /// TensorRT for [`Device::Auto`]: from the engine kept in the cache, or
    /// building it there (`fp16`: in half precision).
    fn tensorrt_auto(
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<OrtRunner, String> {
        let library = load_runtime(options.onnxruntime.as_deref())?;
        let (session, input) = std::panic::catch_unwind(|| {
            session_on(model, Device::TensorRt, "", options, Some(fp16))
        })
        .unwrap_or_else(|_| Err("TensorRT stopped".into()))?;
        Ok(OrtRunner {
            session: Mutex::new(session),
            input,
            device: Device::TensorRt,
            library,
        })
    }

    /// The ONNX Runtime library in use, or the one that would be loaded.
    fn runtime_path(asked: Option<&Path>) -> Option<PathBuf> {
        let loaded = LOADED.lock().unwrap_or_else(|p| p.into_inner()).clone();
        loaded.map(PathBuf::from).or_else(|| {
            runtime_candidates(asked)
                .into_iter()
                .find(|path| path.is_file())
        })
    }

    /// [`super::Backend::tensorrt_cached`].
    pub fn tensorrt_cached(
        model: &[u8],
        options: &EngineOptions,
        wait: std::time::Duration,
    ) -> Option<bool> {
        let runtime = runtime_path(options.onnxruntime.as_deref())?;
        kept::kept(
            &cache_dir(options),
            &kept::model_id(model),
            Some(&runtime),
            || kept::gpus(wait),
        )
    }

    /// [`super::Backend::load_tensorrt`].
    pub fn load_tensorrt(
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<OrtRunner, Fallback> {
        tensorrt_auto(model, options, fp16).map_err(tensorrt_failed)
    }

    fn tensorrt_failed(why: String) -> Fallback {
        Fallback::new(
            Device::TensorRt,
            "TensorRT failed",
            format!("TensorRT could not be used: {why}"),
        )
    }

    /// [`super::Backend::tensorrt_available`].
    pub fn tensorrt_available(options: &EngineOptions) -> Result<(), String> {
        load_runtime(options.onnxruntime.as_deref())?;
        match std::panic::catch_unwind(|| TensorRT::default().is_available()) {
            Ok(Ok(true)) => Ok(()),
            Ok(Ok(false)) => Err(gpu_advice(Device::TensorRt, "not enabled in this build")),
            Ok(Err(error)) => Err(gpu_advice(Device::TensorRt, &error.to_string())),
            Err(_) => Err("TensorRT stopped".into()),
        }
    }

    /// [`super::Backend::build_tensorrt`].
    pub fn build_tensorrt(
        model: &[u8],
        options: &EngineOptions,
        fp16: bool,
    ) -> Result<super::Built, Fallback> {
        static BUILDING: Mutex<()> = Mutex::new(());
        let _one = BUILDING.lock().unwrap_or_else(|p| p.into_inner());
        let cache = cache_dir(options);
        let before = kept::engines(&cache);
        let mut built = tensorrt_auto(model, options, fp16);
        // A build cut short (the plugin stopped) can leave a damaged
        // engine, which ONNX Runtime refuses rather than builds again.
        if let Some(damaged) = built.as_ref().err().and_then(|e| kept::damaged(e, &cache)) {
            tracing::info!(engine = %damaged.display(), "TensorRT's kept engine is damaged: built again");
            let _ = std::fs::remove_file(&damaged);
            built = tensorrt_auto(model, options, fp16);
        }
        let runner = built.map_err(|error| {
            tracing::debug!(fp16, %error, "TensorRT's engine was not built");
            tensorrt_failed(error)
        })?;
        // What this build made, found while no other build runs: only that
        // is kept or removed once it has been checked.
        let made = kept::made(&cache, &before, fp16);
        let id = kept::model_id(model);
        let mut libraries = kept::libraries();
        libraries.push(PathBuf::from(&runner.library));
        let settle = move |agreed: bool| {
            if agreed {
                let gpus = kept::gpus(super::GPUS_IN_BACKGROUND);
                kept::remember(&cache, &id, fp16, made, &libraries, gpus);
            } else {
                kept::discard(&cache, &made);
            }
        };
        Ok(super::Built {
            runner: Box::new(runner),
            settle: Box::new(settle),
        })
    }

    /// [`super::Backend::forget_tensorrt`].
    pub fn forget_tensorrt(model: &[u8], options: &EngineOptions) {
        kept::forget(&cache_dir(options), &kept::model_id(model));
    }

    /// The model in ONNX Runtime on the CPU, from `library`: for the tests
    /// that compare ONNX Runtime's answers with tract's.
    #[cfg(test)]
    pub(crate) fn on_cpu(model: &[u8], library: &Path) -> Result<OrtRunner, String> {
        let library = load_runtime(Some(library))?;
        let (session, input) =
            session_on(model, Device::Cpu, "CPU", &EngineOptions::default(), None)?;
        Ok(OrtRunner {
            session: Mutex::new(session),
            input,
            device: Device::Cpu,
            library,
        })
    }

    /// The library an error says is missing. The provider's own library is
    /// named first and what it needs after it (Linux: `… with error:
    /// libcublas.so.12: cannot open …`; Windows: `… which depends on
    /// "cublas64_12.dll" which is missing`), so the last one named counts.
    fn missing_library(error: &str) -> Option<&str> {
        if ![
            "cannot open shared object",
            "which is missing",
            "LoadLibrary failed",
        ]
        .iter()
        .any(|words| error.contains(words))
        {
            return None;
        }
        error
            .split_whitespace()
            .map(|word| word.trim_matches(|c: char| matches!(c, ':' | '\'' | '"' | '`' | ',')))
            .rfind(|word| word.contains(".so") || word.ends_with(".dll"))
            .map(|path| path.rsplit(['/', '\\']).next().unwrap_or(path))
    }

    /// What to do about an accelerator's error, in a sentence.
    pub fn gpu_advice(device: Device, error: &str) -> String {
        let nvidia = matches!(device, Device::Cuda | Device::TensorRt);
        if nvidia && error.contains("CUDA failure 35") {
            // cudaErrorInsufficientDriver: no driver at all, or an old one.
            "no NVIDIA driver, or one too old for CUDA 12 (use driver 535 or newer)".into()
        } else if nvidia
            && (error.contains("CUDA failure 100") || error.contains("no CUDA-capable device"))
        {
            "no NVIDIA GPU is visible (check nvidia-smi)".into()
        } else if let Some(library) = missing_library(error) {
            format!(
                "{library} is missing: install {}",
                if library.contains("nvinfer") || library.contains("nvonnxparser") {
                    "TensorRT 10"
                } else if library.contains("cudnn") {
                    "cuDNN 9 for CUDA 12"
                } else if library.contains("openvino") {
                    "the OpenVINO runtime"
                } else if library.contains("DirectML") {
                    "ONNX Runtime's DirectML package"
                } else if library.contains("onnxruntime") {
                    "the ONNX Runtime package with this device's provider"
                } else if nvidia {
                    "the CUDA 12 runtime libraries"
                } else {
                    "the libraries the device needs"
                }
            )
        } else if error.contains("not enabled in this build") {
            match device {
                Device::Cuda | Device::TensorRt => {
                    "this ONNX Runtime has no NVIDIA support: use its GPU package (onnxruntime-gpu)"
                }
                Device::OpenVino => {
                    "this ONNX Runtime has no OpenVINO support: use a build with OpenVINO"
                }
                Device::DirectMl => {
                    "this ONNX Runtime has no DirectML support: use its DirectML package"
                }
                Device::Auto | Device::Cpu => "this ONNX Runtime cannot use that device",
            }
            .into()
        } else {
            match device {
                Device::Cuda => {
                    "it needs an NVIDIA driver, CUDA 12, cuDNN 9 and ONNX Runtime's GPU package"
                }
                Device::TensorRt => {
                    "it needs an NVIDIA driver, CUDA 12, cuDNN 9, TensorRT 10 and ONNX Runtime's GPU package"
                }
                Device::OpenVino => {
                    "it needs the OpenVINO runtime and an ONNX Runtime built with OpenVINO"
                }
                Device::DirectMl => {
                    "it needs a DirectX 12 GPU and ONNX Runtime's DirectML package"
                }
                Device::Auto | Device::Cpu => "ONNX Runtime could not run the model",
            }
            .into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_app_is_never_told_to_install_a_library() {
        for wanted in Device::ALL {
            for error in [
                "CUDA failure 35",
                "libcudnn.so.9: cannot open shared object file",
                "not enabled in this build",
                "E_FAIL",
            ] {
                let why = format!("{}. ({error})", gpu_advice_for_test(wanted, error));
                let said = Fallback::new(wanted, "failed", why).plainly();
                for word in ["install", "ONNX", "CUDA", "cuDNN", "--", "PATH", "error"] {
                    assert!(!said.contains(word), "{wanted:?}, {error}: {said}");
                }
                assert!(said.contains("the processor does it"), "{said}");
                assert_eq!(
                    said.contains("driver"),
                    error == "CUDA failure 35"
                        && matches!(wanted, Device::Cuda | Device::TensorRt)
                        && cfg!(feature = "onnxruntime")
                );
            }
        }
    }

    #[cfg(feature = "onnxruntime")]
    use super::gpu_advice as gpu_advice_for_test;
    #[cfg(not(feature = "onnxruntime"))]
    fn gpu_advice_for_test(_: Device, error: &str) -> String {
        error.into()
    }

    #[test]
    fn the_cpu_and_auto_are_always_offered() {
        assert_eq!("auto".parse::<Device>(), Ok(Device::Auto));
        assert_eq!("cpu".parse::<Device>(), Ok(Device::Cpu));
        assert_eq!(Device::default(), Device::Auto);
        assert!(Device::choices().starts_with(&["auto", "cpu"]));
        assert!("gpu"
            .parse::<Device>()
            .unwrap_err()
            .contains("offers auto, cpu"));
    }

    #[test]
    fn a_settings_value_is_the_word_the_command_line_takes() {
        for device in Device::ALL {
            assert_eq!(serde_json::json!(device), device.id());
            assert_eq!(
                serde_json::from_value::<Device>(serde_json::json!(device.id())).unwrap(),
                device
            );
        }
    }

    #[test]
    fn only_what_the_platform_has_is_offered() {
        assert_eq!(
            "directml".parse::<Device>().is_ok(),
            cfg!(all(windows, feature = "onnxruntime"))
        );
        if !Device::DirectMl.offered() {
            assert!("directml"
                .parse::<Device>()
                .unwrap_err()
                .contains("not available"));
            assert!(!Device::choices().contains(&"directml"));
        }
        assert_eq!(Device::Cpu.candidates(), vec![]);
        assert_eq!(Device::Cuda.candidates(), vec![Device::Cuda]);
        assert!(!Device::Auto.candidates().contains(&Device::TensorRt));
    }

    #[test]
    fn the_status_says_where_and_how_fast() {
        let cpu = EngineStatus {
            device: Device::Cpu,
            starting: None,
            fallback: None,
        };
        assert_eq!(cpu.words(None), "CPU detection");
        assert_eq!(
            cpu.words(Some(Duration::from_micros(40_400))),
            "CPU detection 40 ms/picture"
        );
        assert_eq!(
            cpu.words(Some(Duration::from_micros(300))),
            "CPU detection 1 ms/picture"
        );
        let starting = EngineStatus {
            starting: Some(Device::TensorRt),
            ..cpu.clone()
        };
        assert_eq!(
            starting.words(Some(Duration::from_millis(41))),
            "CPU detection 41 ms/picture (TensorRT starting)"
        );
        let fallen = EngineStatus {
            device: Device::Cpu,
            starting: None,
            fallback: Some(Fallback::new(Device::Cuda, "CUDA failed", "no GPU")),
        };
        assert_eq!(
            fallen.words(Some(Duration::from_millis(41))),
            "CPU detection 41 ms/picture (CUDA failed)"
        );
    }

    #[test]
    fn the_average_follows_the_last_pictures() {
        let mut times = InferenceTimes::default();
        assert_eq!(times.average(), None);
        for _ in 0..20 {
            times.add(Duration::from_millis(100));
        }
        for _ in 0..InferenceTimes::KEPT {
            times.add(Duration::from_millis(40));
        }
        assert_eq!(times.average(), Some(Duration::from_millis(40)));
        times.add(Duration::from_millis(56));
        assert_eq!(times.average(), Some(Duration::from_millis(41)));
        times.clear();
        assert_eq!(times.average(), None);
    }

    #[test]
    fn the_engine_words_sit_between_the_decoder_and_the_scaling() {
        let line = status_line("VA-API (Intel, AMD)", "CPU detection 40 ms/picture", true);
        assert_eq!(
            line,
            "VA-API (Intel, AMD) · CPU detection 40 ms/picture · scaled down on the GPU"
        );
        // A long decoder note is cut, never the engine or the scaling words.
        let note = "CPU (software): vah264dec gave no picture in 10 s, nvh264dec is not installed";
        let line = status_line(note, "CPU detection 41 ms/picture (CUDA failed)", false);
        assert!(
            line.chars().count() <= crate::scaling::MAX_STATUS_CHARS,
            "{line}"
        );
        assert!(line.starts_with("CPU (software): "), "{line}");
        assert!(line
            .ends_with("… · CPU detection 41 ms/picture (CUDA failed) · scaled down on the CPU"));
        // Shared pictures still start with the words the apps look for; the
        // engine words give way before them.
        let line = status_line(
            "NeuroWatch's pictures (no decoding here)",
            "CPU detection 40 ms/picture",
            false,
        );
        assert_eq!(
            line,
            "NeuroWatch's pictures (no decoding here) · CPU detection 40 ms/picture · scaled down on the CPU"
        );
        let line = status_line(
            "NeuroWatch's pictures (no decoding here)",
            "TensorRT detection 1000 ms/picture (TensorRT failed)",
            false,
        );
        assert!(
            line.chars().count() <= crate::scaling::MAX_STATUS_CHARS,
            "{line}"
        );
        assert!(
            line.starts_with("NeuroWatch's pictures… · TensorRT detection 1000 ms"),
            "{line}"
        );
        assert!(line.ends_with("… · scaled down on the CPU"), "{line}");
    }

    #[test]
    fn tract_stays_on_one_thread_unless_asked() {
        assert!(tract_executor(None).unwrap().is_none());
        assert!(tract_executor(Some(1)).unwrap().is_none());
        assert!(tract_executor(Some(2)).unwrap().is_some());
    }

    #[cfg(feature = "onnxruntime")]
    #[test]
    fn accelerator_errors_become_advice() {
        assert!(
            gpu_advice(Device::Cuda, "CUDA failure 35: insufficient driver").contains("driver")
        );
        assert!(
            gpu_advice(Device::Cuda, "CUDA failure 100: no CUDA-capable device")
                .contains("no NVIDIA GPU")
        );
        assert_eq!(
            gpu_advice(
                Device::TensorRt,
                "Failed to load library libnvinfer.so.10: cannot open shared object file"
            ),
            "libnvinfer.so.10 is missing: install TensorRT 10"
        );
        // The missing library, not the provider's that needs it.
        assert_eq!(
            gpu_advice(
                Device::Cuda,
                "Failed to load library libonnxruntime_providers_cuda.so with error: \
                 libcublasLt.so.12: cannot open shared object file: No such file or directory"
            ),
            "libcublasLt.so.12 is missing: install the CUDA 12 runtime libraries"
        );
        assert_eq!(
            gpu_advice(
                Device::Cuda,
                "Error loading \"C:\\ort\\onnxruntime_providers_cuda.dll\" which depends on \
                 \"cudnn64_9.dll\" which is missing."
            ),
            "cudnn64_9.dll is missing: install cuDNN 9 for CUDA 12"
        );
        assert!(gpu_advice(Device::OpenVino, "not enabled in this build").contains("OpenVINO"));
        assert!(gpu_advice(Device::DirectMl, "E_FAIL").contains("DirectX 12"));
    }

    #[cfg(feature = "onnxruntime")]
    #[test]
    fn auto_without_a_runtime_is_the_cpu_and_an_asked_device_says_why() {
        let nowhere = std::env::temp_dir().join("nw-detect-no-such-onnxruntime");
        // Only meaningful where no runtime is set up for the tests.
        if std::env::var_os("ORT_DYLIB_PATH").is_some() {
            return;
        }
        let auto = EngineOptions {
            onnxruntime: Some(nowhere.clone()),
            ..EngineOptions::default()
        };
        if runtime_candidates(Some(&nowhere))
            .iter()
            .any(|path| path.is_file())
        {
            return;
        }
        assert!(matches!(accelerate(b"", &auto), Ok(None)));
        let cuda = EngineOptions {
            device: Device::Cuda,
            onnxruntime: Some(nowhere),
            ..EngineOptions::default()
        };
        if Device::Cuda.offered() {
            let fallback = accelerate(b"", &cuda).err().unwrap();
            assert_eq!(fallback.short, "CUDA not available");
            // `--check` and the log say what is missing; the app does not.
            assert!(fallback.why.contains("--onnxruntime"), "{}", fallback.why);
            assert!(fallback.plainly().contains("the processor does it"));
        }
        // Without a runtime only what always works can be chosen.
        assert_eq!(
            Device::usable(auto.onnxruntime.as_deref()),
            [Device::Auto, Device::Cpu]
        );
    }
}
