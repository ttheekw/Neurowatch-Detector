//! The folder of added models while the plugin runs: models put there are
//! loaded, and ones taken away let go of, without a restart.
//!
//! NeuroWatch's desktop app, on the plugin's own computer, adds a model by
//! putting it in `incoming/` (nothing sent over the plugin protocol can):
//!
//! - `<token>.onnx`, with `<token>.classes.json` when a class file was given;
//! - then, last, `<token>.request.json`: `{"name": "Site model"}`.
//!
//! The plugin checks the model as `nw-detect models add` does. The request is
//! deleted once the model is loaded; one that cannot be used is replaced with
//! `<token>.error.json` (`{"name", "error"}`), which the app shows and
//! deletes. `status.json` in the folder lists every model and how it is.
use crate::detector;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const TICK: Duration = Duration::from_secs(1);
const REQUEST: &str = ".request.json";
/// A larger file is not a model a camera could run in time.
const MAX_BYTES: u64 = 512 * 1024 * 1024;

type Stamp = (Option<SystemTime>, u64);

/// What identifies the models in `folder` as they are now: a change of any
/// model or class file changes it.
fn stamps(folder: &Path) -> BTreeMap<PathBuf, Stamp> {
    crate::models::files(folder)
        .into_iter()
        .flat_map(|(_, path)| [crate::classes::beside(&path), path])
        .filter_map(|path| {
            let meta = std::fs::metadata(&path).ok()?;
            Some((path, (meta.modified().ok(), meta.len())))
        })
        .collect()
}

fn write_whole(path: &Path, value: &serde_json::Value) -> std::io::Result<()> {
    let part = path.with_extension("part");
    std::fs::write(&part, value.to_string())?;
    std::fs::rename(&part, path)
}

/// The requests in `incoming`, oldest first by token.
fn requests(incoming: &Path) -> Vec<String> {
    let mut tokens: Vec<String> = std::fs::read_dir(incoming)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().into_string().ok()?;
            let token = name.strip_suffix(REQUEST)?;
            let plain =
                (1..=64).contains(&token.len()) && token.bytes().all(|b| b.is_ascii_alphanumeric());
            plain.then(|| token.to_owned())
        })
        .collect();
    tokens.sort();
    tokens
}

/// Check and take in the model of request `token`; its name, and why not.
fn take(folder: &Path, incoming: &Path, token: &str) -> (String, Result<String, String>) {
    let read = std::fs::read_to_string(incoming.join(format!("{token}{REQUEST}")))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let name = read
        .as_ref()
        .and_then(|request| request.get("name")?.as_str())
        .unwrap_or("Model")
        .chars()
        .take(64)
        .collect::<String>();
    let file = incoming.join(format!("{token}.onnx"));
    let classes = incoming.join(format!("{token}.classes.json"));
    let added = std::panic::catch_unwind(|| {
        // A link could name any file of the user's.
        let meta = std::fs::symlink_metadata(&file)?;
        anyhow::ensure!(meta.is_file(), "the model is not a file");
        anyhow::ensure!(meta.len() <= MAX_BYTES, "the model is larger than 512 MB");
        let classes = std::fs::symlink_metadata(&classes)
            .is_ok_and(|meta| meta.is_file())
            .then_some(classes.as_path());
        crate::models::add(folder, &file, Some(&name), classes).map(|(id, _)| id)
    })
    .unwrap_or_else(|_| Err(anyhow::anyhow!("the file cannot be read as a model")))
    .map_err(|error| format!("{error:#}"));
    (name, added)
}

/// The folder between looks at it.
pub struct Library {
    folder: PathBuf,
    loaded: BTreeMap<PathBuf, Stamp>,
    /// Seen last time: a file still being copied changes, so wait for it.
    seen: BTreeMap<PathBuf, Stamp>,
    told: Option<serde_json::Value>,
    /// Held by the one plugin that takes models in, when several of them
    /// (an installed one and one being developed) follow this folder.
    lead: Option<std::fs::File>,
}

/// The folder's lock, unless another process has it.
fn lead(folder: &Path) -> Option<std::fs::File> {
    std::fs::create_dir_all(folder).ok()?;
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(false).write(true);
    // Nobody else may open it meanwhile.
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0);
    let file = options.open(folder.join(".lock")).ok()?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for the whole call.
        let taken = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if taken != 0 {
            return None;
        }
    }
    Some(file)
}

impl Library {
    pub fn new(folder: &Path) -> Self {
        let loaded = stamps(folder);
        Self {
            folder: folder.to_owned(),
            seen: loaded.clone(),
            loaded,
            told: None,
            lead: lead(folder),
        }
    }

    /// Take in what the app put there, and load what changed.
    pub fn tick(&mut self) {
        let incoming = self.folder.join("incoming");
        let mut done = Vec::new();
        if self.lead.is_none() {
            self.lead = lead(&self.folder);
        }
        let waiting = match self.lead {
            Some(_) => requests(&incoming),
            None => Vec::new(),
        };
        for token in waiting {
            let (name, added) = take(&self.folder, &incoming, &token);
            let _ = std::fs::remove_file(incoming.join(format!("{token}.onnx")));
            let _ = std::fs::remove_file(incoming.join(format!("{token}.classes.json")));
            match added {
                Ok(id) => tracing::info!(model = %id, "Model added from NeuroWatch"),
                Err(error) => {
                    tracing::warn!(%name, %error, "Model not added");
                    let said = serde_json::json!({"name": name, "error": error});
                    let file = incoming.join(format!("{token}.error.json"));
                    if let Err(error) = write_whole(&file, &said) {
                        tracing::warn!(%error, "Could not say why");
                    }
                }
            }
            done.push(token);
        }
        let now = stamps(&self.folder);
        // What this plugin added itself is whole; other changes settle first.
        if now != self.loaded && (now == self.seen || !done.is_empty()) {
            detector::reload();
            self.loaded = now.clone();
        }
        self.seen = now;
        if self.lead.is_some() {
            self.tell();
        }
        // Until now the app shows the model as being checked.
        for token in done {
            let _ = std::fs::remove_file(incoming.join(format!("{token}{REQUEST}")));
        }
    }

    fn tell(&mut self) {
        let status = serde_json::json!({"version": 1, "models": detector::models()});
        let file = self.folder.join("status.json");
        if self.told.as_ref() == Some(&status) && file.is_file() {
            return;
        }
        let written =
            std::fs::create_dir_all(&self.folder).and_then(|()| write_whole(&file, &status));
        match written {
            Ok(()) => self.told = Some(status),
            Err(error) => tracing::debug!(%error, "Model status not written"),
        }
    }
}

/// Follow `folder` until the program ends.
pub fn watch(folder: &Path) -> std::io::Result<()> {
    let mut library = Library::new(folder);
    std::thread::Builder::new()
        .name("model-library".into())
        .spawn(move || loop {
            library.tick();
            std::thread::sleep(TICK);
        })
        .map(|_| ())
}
