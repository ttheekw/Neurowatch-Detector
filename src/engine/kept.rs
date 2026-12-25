//! TensorRT's engines for [`Device::Auto`](super::Device::Auto), kept between
//! runs.
//!
//! ONNX Runtime keeps the engine TensorRT builds in the cache folder as
//! `nw_detect_<hash>_<part>[_fp16]_sm<compute capability>.engine`. The hash
//! covers the model's graph and the ONNX Runtime, CUDA and TensorRT versions,
//! and cannot be worked out here; and an engine ONNX Runtime does not find is
//! built again, for minutes, wherever the session is made. So once a build is
//! done a record beside the engines says which files it made, for which model
//! (its SHA-256), for which GPUs and with which libraries. A start loads
//! TensorRT at once only while all of that still holds; otherwise it starts
//! on CUDA and TensorRT is readied in the background.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant, UNIX_EPOCH};

/// ONNX Runtime's `trt_engine_cache_prefix`.
pub const PREFIX: &str = "nw_detect";

/// A file as it was: its size and when it last changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    len: u64,
    /// Nanoseconds since 1970.
    modified: u64,
}

fn stamp(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(Stamp {
        len: meta.len(),
        modified: u64::try_from(modified.as_nanos()).unwrap_or(u64::MAX),
    })
}

/// What one build made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Record {
    /// The model's SHA-256.
    model: String,
    /// Built with half precision.
    fp16: bool,
    /// Each GPU's compute capability (`86` for 8.6), as ONNX Runtime writes it.
    gpus: Vec<String>,
    /// The engine files it made, in the cache folder, by name.
    engines: BTreeMap<String, Stamp>,
    /// The ONNX Runtime, CUDA and TensorRT libraries it was made with.
    libraries: BTreeMap<String, Stamp>,
}

/// A model's identity: its SHA-256, in hex.
pub fn model_id(model: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, model)
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn record_path(cache: &Path, id: &str) -> PathBuf {
    let short = id.get(..16).unwrap_or(id);
    cache.join(format!("{PREFIX}_auto_{short}.json"))
}

/// Whether `name` is one of ONNX Runtime's engine files with [`PREFIX`].
fn is_engine(name: &str) -> bool {
    name.starts_with(&format!("{PREFIX}_"))
        && name.ends_with(".engine")
        && !name.contains(['/', '\\'])
        && built_for(name).is_some()
}

/// The compute capability an engine was built for (`…_sm86.engine`: `86`).
fn built_for(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(".engine")?;
    let capability = &stem[stem.rfind("_sm")? + 3..];
    (!capability.is_empty() && capability.bytes().all(|b| b.is_ascii_digit())).then_some(capability)
}

/// The engine files in `cache` now.
pub fn engines(cache: &Path) -> BTreeMap<String, Stamp> {
    std::fs::read_dir(cache)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            is_engine(&name).then_some(())?;
            Some((name, stamp(&entry.path())?))
        })
        .collect()
}

/// The engines of the precision built (`fp16` or not) in `cache` that are
/// new or changed since `before` (the cache's engines when a build began).
pub fn made(cache: &Path, before: &BTreeMap<String, Stamp>, fp16: bool) -> BTreeMap<String, Stamp> {
    engines(cache)
        .into_iter()
        .filter(|(name, stamp)| {
            before.get(name) != Some(stamp) && name.contains("_fp16_sm") == fp16
        })
        .collect()
}

/// Remove the engines a build made ([`made`]) whose answers were wrong, as
/// long as they are as it left them. Nobody else's are touched.
pub fn discard(cache: &Path, made: &BTreeMap<String, Stamp>) {
    for (name, was) in made {
        let path = cache.join(name);
        if is_engine(name) && stamp(&path).as_ref() == Some(was) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Keep a record of the engines a build made ([`made`]). Nothing is kept
/// when the build made none (it found them there) or the GPUs are not known:
/// the next start then readies TensorRT in the background again, which
/// takes seconds with the engine there.
pub fn remember(
    cache: &Path,
    id: &str,
    fp16: bool,
    made: BTreeMap<String, Stamp>,
    libraries: &[PathBuf],
    gpus: Option<Vec<String>>,
) -> bool {
    let Some(gpus) = gpus.filter(|gpus| !gpus.is_empty()) else {
        tracing::debug!("TensorRT's engine is not recorded: the GPUs are not known");
        return false;
    };
    let fits =
        |name: &String| built_for(name).is_some_and(|built| gpus.iter().all(|gpu| gpu == built));
    if made.is_empty() || !made.keys().all(fits) {
        tracing::debug!(made = ?made.keys().collect::<Vec<_>>(), ?gpus,
            "TensorRT's engine is not recorded: no new engine for these GPUs");
        return false;
    }
    let libraries: BTreeMap<String, Stamp> = libraries
        .iter()
        .filter_map(|path| Some((path.display().to_string(), stamp(path)?)))
        .collect();
    let record = Record {
        model: id.to_owned(),
        fp16,
        gpus,
        engines: made,
        libraries,
    };
    let path = record_path(cache, id);
    let part = path.with_extension("part");
    let written = serde_json::to_vec_pretty(&record)
        .map_err(std::io::Error::other)
        .and_then(|text| std::fs::write(&part, text))
        .and_then(|()| std::fs::rename(&part, &path));
    match written {
        Ok(()) => true,
        Err(error) => {
            tracing::debug!(%error, "TensorRT's engine is not recorded");
            let _ = std::fs::remove_file(&part);
            false
        }
    }
}

/// Whether a start can load TensorRT from the engine a build kept for the
/// model `id`, and if so whether it is FP16. Everything the build recorded
/// must be as it was: the engine files, the libraries (`runtime`, the ONNX
/// Runtime library that would be used now, among them) and the GPUs (asked
/// last: it runs a program).
pub fn kept(
    cache: &Path,
    id: &str,
    runtime: Option<&Path>,
    gpus: impl FnOnce() -> Option<Vec<String>>,
) -> Option<bool> {
    let text = std::fs::read(record_path(cache, id)).ok()?;
    let record: Record = serde_json::from_slice(&text).ok()?;
    let runtime = runtime?.display().to_string();
    let as_built = record.model == id
        && !record.engines.is_empty()
        && record
            .engines
            .iter()
            .all(|(name, was)| is_engine(name) && stamp(&cache.join(name)).as_ref() == Some(was))
        && record.libraries.contains_key(&runtime)
        && record
            .libraries
            .iter()
            .all(|(path, was)| stamp(Path::new(path)).as_ref() == Some(was));
    if !as_built {
        return None;
    }
    let gpus = gpus()?;
    let same_gpus = gpus == record.gpus
        && record
            .engines
            .keys()
            .all(|name| built_for(name).is_some_and(|built| gpus.iter().all(|gpu| gpu == built)));
    same_gpus.then_some(record.fp16)
}

/// Forget what a build kept for the model `id` (it failed): its record and
/// the engines it names, so that the next build starts afresh.
pub fn forget(cache: &Path, id: &str) {
    let path = record_path(cache, id);
    let record = std::fs::read(&path)
        .ok()
        .and_then(|text| serde_json::from_slice::<Record>(&text).ok())
        .filter(|record| record.model == id);
    for name in record.iter().flat_map(|record| record.engines.keys()) {
        if is_engine(name) {
            let _ = std::fs::remove_file(cache.join(name));
        }
    }
    let _ = std::fs::remove_file(path);
}

/// The engine file in `cache` an error says cannot be read (ONNX Runtime
/// does not build a damaged one again: it fails), if it is one of ours.
pub fn damaged(error: &str, cache: &Path) -> Option<PathBuf> {
    let (_, rest) = error.split_once("could not deserialize engine from cache")?;
    let start = rest.rfind(&format!("{PREFIX}_"))?;
    let end = start + rest[start..].find(".engine")? + ".engine".len();
    let name = &rest[start..end];
    is_engine(name).then(|| cache.join(name))
}

/// Each GPU's compute capability as ONNX Runtime writes it (`86`), from
/// `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`.
fn capabilities(text: &str) -> Option<Vec<String>> {
    let gpus: Option<Vec<String>> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (major, minor) = line.split_once('.')?;
            let number = |part: &str| {
                (!part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| part.parse::<u32>().ok())
                    .flatten()
            };
            Some((number(major)? * 10 + number(minor)?).to_string())
        })
        .collect();
    gpus.filter(|gpus| !gpus.is_empty())
}

/// What is known of the GPUs.
enum Asked {
    Not,
    /// The question runs on its own thread.
    Asking,
    /// The answer: their compute capabilities, or none to be had.
    Answered(Option<Vec<String>>),
}

/// The GPUs, asked once on a thread of their own: whoever needs them waits
/// only as long as they can.
struct Gpus {
    asked: Mutex<Asked>,
    answered: Condvar,
}

/// The answer, if any came in time: `None` when it did not (it may be
/// asked again), `Some(None)` when there is none to be had.
type Answer = Option<Option<Vec<String>>>;

impl Gpus {
    const fn new() -> Self {
        Self {
            asked: Mutex::new(Asked::Not),
            answered: Condvar::new(),
        }
    }

    /// The GPUs, if `ask` has answered within `wait`. An answer that came
    /// too late for one caller is there for the next; one that never came
    /// is asked again.
    fn within(&'static self, wait: Duration, ask: fn() -> Answer) -> Option<Vec<String>> {
        let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*asked, Asked::Not) {
            let started = std::thread::Builder::new()
                .name("detect-gpus".into())
                .spawn(move || {
                    let answer = std::panic::catch_unwind(ask).unwrap_or(Some(None));
                    let mut asked = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
                    *asked = answer.map_or(Asked::Not, Asked::Answered);
                    self.answered.notify_all();
                });
            if started.is_err() {
                return None;
            }
            *asked = Asked::Asking;
        }
        let (asked, _) = self
            .answered
            .wait_timeout_while(asked, wait, |asked| matches!(asked, Asked::Asking))
            .unwrap_or_else(PoisonError::into_inner);
        match &*asked {
            Asked::Answered(gpus) => gpus.clone(),
            Asked::Not | Asked::Asking => None,
        }
    }
}

/// This machine's NVIDIA GPUs (their compute capabilities), if they say
/// within `wait`; asked once.
pub fn gpus(wait: Duration) -> Option<Vec<String>> {
    static GPUS: Gpus = Gpus::new();
    GPUS.within(wait, ask_nvidia_smi)
}

/// `nvidia-smi`'s answer, if it gives one within a few seconds.
fn ask_nvidia_smi() -> Answer {
    use std::process::{Command, Stdio};
    let mut command = Command::new("nvidia-smi");
    command
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(mut child) = command.spawn() else {
        return Some(None);
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(Some(_)) | Err(_) => return Some(None),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    let read = child
        .stdout
        .as_mut()
        .is_some_and(|out| std::io::Read::read_to_string(out, &mut text).is_ok());
    Some(read.then(|| capabilities(&text)).flatten())
}

/// The CUDA and TensorRT libraries in use (once TensorRT ran): an engine
/// built with others is named differently, so it would be built again.
pub fn libraries() -> Vec<PathBuf> {
    const NAMES: [&str; 3] = ["nvinfer", "cudart", "onnxruntime_providers_tensorrt"];
    let mut found = BTreeSet::new();
    #[cfg(target_os = "linux")]
    {
        // The files mapped into the process, as they resolved.
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        for path in maps
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
        {
            let name = path.rsplit('/').next().unwrap_or(path);
            if NAMES
                .iter()
                .any(|wanted| name.starts_with(&format!("lib{wanted}.so")))
            {
                found.insert(PathBuf::from(path));
            }
        }
    }
    #[cfg(windows)]
    {
        // Found as Windows finds them: on PATH.
        let files = [
            "nvinfer_10.dll",
            "cudart64_12.dll",
            "onnxruntime_providers_tensorrt.dll",
        ];
        let path = std::env::var_os("PATH").unwrap_or_default();
        for name in files {
            if let Some(file) = std::env::split_paths(&path)
                .map(|dir| dir.join(name))
                .find(|file| file.is_file())
            {
                found.insert(file);
            }
        }
        let _ = NAMES;
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = NAMES;
    found.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("nw-detect-kept-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn ampere() -> Option<Vec<String>> {
        Some(vec!["86".into()])
    }

    #[test]
    fn engine_names_are_onnx_runtimes() {
        assert!(is_engine(
            "nw_detect_2068723788287043730_0_fp16_sm86.engine"
        ));
        assert!(is_engine("nw_detect_1_0_sm120.engine"));
        assert!(!is_engine("nw_detect_1_0_fp16_sm86.profile"));
        assert!(!is_engine("other_1_0_sm86.engine"));
        assert!(!is_engine("nw_detect_1_0_sm80+.engine"));
        assert_eq!(built_for("nw_detect_1_0_fp16_sm86.engine"), Some("86"));
        assert_eq!(
            capabilities("8.6\n8.6\n"),
            Some(vec!["86".into(), "86".into()])
        );
        assert_eq!(capabilities("12.0\n"), Some(vec!["120".into()]));
        assert_eq!(capabilities("[N/A]\n"), None);
        assert_eq!(capabilities(""), None);
    }

    #[test]
    fn a_kept_engine_is_used_only_while_everything_is_as_built() {
        let cache = Folder::new("record");
        let runtime = cache.write("libonnxruntime.so.1", "ort");
        let other = cache.write("other_1_0_fp16_sm86.engine", "not ours");
        let before = engines(&cache.0);
        let id = model_id(b"model");
        let engine = cache.write("nw_detect_42_0_fp16_sm86.engine", "engine");
        assert!(remember(
            &cache.0,
            &id,
            true,
            made(&cache.0, &before, true),
            std::slice::from_ref(&runtime),
            ampere()
        ));
        let probe =
            |id: &str, gpus: Option<Vec<String>>| kept(&cache.0, id, Some(&runtime), || gpus);
        assert_eq!(probe(&id, ampere()), Some(true));
        // Another model's engine is never taken for this one's.
        assert_eq!(probe(&model_id(b"another model"), ampere()), None);
        // Another GPU, or none known.
        assert_eq!(probe(&id, Some(vec!["89".into()])), None);
        assert_eq!(probe(&id, Some(vec!["86".into(), "75".into()])), None);
        assert_eq!(probe(&id, None), None);
        // Another ONNX Runtime library.
        assert_eq!(
            kept(&cache.0, &id, Some(&cache.0.join("elsewhere.so")), ampere),
            None
        );
        assert_eq!(kept(&cache.0, &id, None, ampere), None);
        // A library that changed.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&runtime, "a newer ort").unwrap();
        assert_eq!(probe(&id, ampere()), None);
        assert!(remember(
            &cache.0,
            &id,
            true,
            made(&cache.0, &before, true),
            std::slice::from_ref(&runtime),
            ampere()
        ));
        assert_eq!(probe(&id, ampere()), Some(true));
        // A changed or missing engine.
        std::fs::write(&engine, "rebuilt").unwrap();
        assert_eq!(probe(&id, ampere()), None);
        assert!(remember(
            &cache.0,
            &id,
            true,
            made(&cache.0, &before, true),
            std::slice::from_ref(&runtime),
            ampere()
        ));
        forget(&cache.0, &id);
        assert!(!engine.exists(), "its engine is gone");
        assert!(other.exists(), "nobody else's");
        assert_eq!(probe(&id, ampere()), None);
    }

    #[test]
    fn only_new_engines_of_the_precision_built_are_recorded() {
        let cache = Folder::new("new");
        let runtime = cache.write("onnxruntime.dll", "ort");
        cache.write("nw_detect_7_0_fp16_sm86.engine", "an earlier build");
        let before = engines(&cache.0);
        let id = model_id(b"m");
        let libraries = std::slice::from_ref(&runtime);
        let new = |fp16| made(&cache.0, &before, fp16);
        assert!(
            !remember(&cache.0, &id, true, new(true), libraries, ampere()),
            "nothing new"
        );
        cache.write("nw_detect_8_0_sm86.engine", "fp32");
        assert!(
            !remember(&cache.0, &id, true, new(true), libraries, ampere()),
            "not FP16"
        );
        assert!(
            !remember(&cache.0, &id, false, new(false), libraries, None),
            "GPUs unknown"
        );
        assert!(!remember(
            &cache.0,
            &id,
            false,
            new(false),
            libraries,
            Some(vec!["75".into()])
        ));
        assert!(remember(
            &cache.0,
            &id,
            false,
            new(false),
            libraries,
            ampere()
        ));
        assert_eq!(kept(&cache.0, &id, Some(&runtime), ampere), Some(false));
    }

    #[test]
    fn a_build_whose_answers_were_wrong_removes_only_what_it_made() {
        let cache = Folder::new("discard");
        let earlier = cache.write("nw_detect_7_0_fp16_sm86.engine", "an earlier build");
        let full = cache.write("nw_detect_7_0_sm86.engine", "another precision");
        let before = engines(&cache.0);
        std::thread::sleep(Duration::from_millis(20));
        let built = cache.write("nw_detect_8_0_fp16_sm86.engine", "wrong answers");
        let changed = cache.write("nw_detect_9_0_fp16_sm86.engine", "changed meanwhile");
        let made = made(&cache.0, &before, true);
        assert_eq!(made.len(), 2);
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&changed, "another build's now").unwrap();
        discard(&cache.0, &made);
        assert!(!built.exists(), "what it made is gone");
        assert!(changed.exists(), "not as it left it: left alone");
        assert!(earlier.exists() && full.exists(), "nobody else's");
    }

    #[test]
    fn the_gpus_are_waited_for_only_as_long_as_asked() {
        static SLOW: Gpus = Gpus::new();
        fn slow() -> Answer {
            std::thread::sleep(Duration::from_millis(400));
            Some(ampere())
        }
        let started = Instant::now();
        assert_eq!(SLOW.within(Duration::from_millis(20), slow), None);
        assert!(
            started.elapsed() < Duration::from_millis(300),
            "not waited for"
        );
        // The same question, still running, answers a more patient caller.
        assert_eq!(SLOW.within(Duration::from_secs(30), slow), ampere());
        assert_eq!(SLOW.within(Duration::ZERO, slow), ampere(), "asked once");

        static LATE: Gpus = Gpus::new();
        static ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        fn late() -> Answer {
            ASKED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            None
        }
        assert_eq!(LATE.within(Duration::from_secs(30), late), None);
        assert_eq!(LATE.within(Duration::from_secs(30), late), None);
        assert_eq!(
            ASKED.load(std::sync::atomic::Ordering::Acquire),
            2,
            "no answer in time is asked again"
        );

        static NONE: Gpus = Gpus::new();
        assert_eq!(NONE.within(Duration::from_secs(30), || Some(None)), None);
        assert_eq!(NONE.within(Duration::ZERO, || panic!("asked again")), None);
    }

    #[test]
    fn a_damaged_engine_named_in_an_error_is_found_only_if_ours() {
        let cache = Path::new("/state/tensorrt");
        let error = "TensorRT could not be used: it needs … ([ErrorCode:Fail] TensorRT EP \
                     could not deserialize engine from cache: /state/tensorrt/nw_detect_9_0_fp16_sm86.engine)";
        assert_eq!(
            damaged(error, cache),
            Some(cache.join("nw_detect_9_0_fp16_sm86.engine"))
        );
        let spaced =
            "could not deserialize engine from cache: C:\\Users\\A B\\nw_detect_9_0_sm86.engine";
        assert_eq!(
            damaged(spaced, cache),
            Some(cache.join("nw_detect_9_0_sm86.engine"))
        );
        assert_eq!(
            damaged(
                "could not deserialize engine from cache: /x/model.engine",
                cache
            ),
            None
        );
        assert_eq!(damaged("out of memory", cache), None);
    }
}
