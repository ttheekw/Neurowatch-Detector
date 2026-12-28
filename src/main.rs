//! `nw-detect`: the object detection plugin daemon. NeuroWatch connects to
//! it and sends bound cameras' video; it answers with object events.
use nw_analytics_protocol::address::Address;
use nw_detect::engine::{Device, EngineOptions};
use nw_detect::{access, server, worker::Options};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
nw-detect: NeuroWatch object detection plugin

Usage: nw-detect [--listen ADDRESS] [--identity PATH] [--access-codes PATH] [--model PATH] [--classes FILE]
                 [--device DEVICE] [--threads N] [--onnxruntime PATH]
       nw-detect models add|list|remove …            your own models (see models --help)
       nw-detect access-codes add|limit|remove|list PATH …   (see access-codes --help)

  --listen ADDRESS      unix:/path, pipe:\\\\.\\pipe\\NAME, tcp:127.0.0.1:PORT,
                        quic:HOST:PORT or tls:HOST:PORT (encrypted TCP fallback)
                        (default: private local Unix socket or Windows pipe)
  --identity PATH       persistent private signing key (keep across restarts)
  --access-codes PATH   serve only recorders sending one of the codes in this
                        file, each to its limit (written by `access-codes`;
                        re-read every 2 s; default: every approved recorder)
  --open                on a quic: or tls: address others can reach, serve
                        every recorder that connects, without access codes
                        (refused otherwise)
  --model PATH          a YOLOX ONNX model with a fixed square input to use
                        instead of the built-in YOLOX-Nano (e.g. YOLOX-Tiny
                        or YOLOX-S, more accurate and slower); its classes are
                        read from the same path ending in .json
  --classes FILE        the model's class file, instead of PATH with .json
  --models DIR          the folder of the models you added, which run beside
                        that one (default: the one `nw-detect models` uses)
  --device DEVICE       where the model runs for cameras that leave Run detection
                        on at Automatic: {devices} (default: auto = an
                        accelerator when an ONNX Runtime library is found and
                        works, else the CPU). Anything but cpu runs through
                        ONNX Runtime; one that cannot be used leaves detection
                        on the CPU, and the camera's status says why
                        (also NW_DETECT_DEVICE)
  --threads N           threads for one picture: the CPU's matrix products, or
                        ONNX Runtime's CPU operators (default: one thread on the
                        CPU, ONNX Runtime's own choice; also NW_DETECT_THREADS);
                        try --check with a few values
  --onnxruntime PATH    the ONNX Runtime library (1.18 or newer; default:
                        ORT_DYLIB_PATH, else beside bin/ or in onnxruntime/lib)
  --check               check GStreamer and the model, and time detection where it runs
  --version             print the version
  RUST_LOG              log filter (default: info,ort=warn)";

const ACCESS_USAGE: &str = "\
nw-detect access-codes: the codes recorders must send (as the plugin's vendor
credential in NeuroWatch: Plugins → Vendor Credential…). The file keeps only
salted PBKDF2 hashes; a running daemon applies changes within 2 s.

  add PATH NAME --max-connections N [--code-stdin]
        add a code (or give NAME a new one, which disconnects recorders using
        the old one); prints a new random code once, or reads yours from stdin
  limit PATH NAME N     change how many recorders NAME admits at once
  remove PATH NAME      remove a code (its recorders are disconnected)
  list PATH             names and limits (codes cannot be shown)";

const MODELS_USAGE: &str = "\
nw-detect models: run your own models beside the built-in one. What they detect
appears under What to detect in each camera's settings; a camera runs only the
models it chose something of. A running plugin follows changes within seconds.

  add FILE [--name NAME] [--classes FILE]
        check an ONNX model and copy it in: YOLOX, YOLOv5, v7, v8, v9, v10, v11,
        v12 or YOLO26, exported with a fixed square input. Its class names are
        read from --classes, else FILE with .json, else the export itself
  list          the models added, and whether each loads
  remove ID     delete one

Every command takes --models DIR for another folder.";

/// `nw-detect models …`.
fn models_command(mut args: Vec<String>) -> anyhow::Result<()> {
    let mut option = |name: &str| -> anyhow::Result<Option<String>> {
        let Some(at) = args.iter().position(|arg| arg == name) else {
            return Ok(None);
        };
        anyhow::ensure!(at + 1 < args.len(), "{name} needs a value");
        args.remove(at);
        Ok(Some(args.remove(at)))
    };
    let folder = option("--models")?.map_or_else(models_dir, PathBuf::from);
    let name = option("--name")?;
    let classes = option("--classes")?.map(PathBuf::from);
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["add", file] => {
            let (id, model) = nw_detect::models::add(
                &folder,
                Path::new(file),
                name.as_deref(),
                classes.as_deref(),
            )?;
            let labels: Vec<&str> = model.classes.iter().take(8).map(|c| &*c.label).collect();
            println!(
                "Added \"{id}\": {} model, {1}×{1} input, {2} classes ({3}{4})",
                model.layout.shown(),
                model.size,
                model.classes.len(),
                labels.join(", "),
                if model.classes.len() > labels.len() {
                    ", …"
                } else {
                    ""
                }
            );
            println!(
                "Names and starting confidences: {}",
                folder.join(format!("{id}.json")).display()
            );
            println!("{FOLLOWED}");
        }
        ["list"] => {
            let files = nw_detect::models::files(&folder);
            if files.is_empty() {
                println!("No models added in {}", folder.display());
            }
            for (id, path) in files {
                let loaded =
                    nw_detect::classes::ClassList::load(&nw_detect::classes::beside(&path))
                        .and_then(|list| {
                            let name = list.name.clone();
                            let options = EngineOptions {
                                device: Device::Cpu,
                                ..Default::default()
                            };
                            nw_detect::detector::Model::load_with(
                                &std::fs::read(&path)?,
                                name,
                                list,
                                &options,
                            )
                        });
                match loaded {
                    Ok(model) => println!(
                        "{id}: {}, {} model, {3}×{3} input, {2} classes",
                        model.name,
                        model.layout.shown(),
                        model.classes.len(),
                        model.size
                    ),
                    Err(error) => println!("{id}: cannot be used: {error:#}"),
                }
            }
        }
        ["remove", id] => {
            nw_detect::models::remove(&folder, id)?;
            println!("Removed \"{id}\"");
            println!("{FOLLOWED}");
        }
        [] | ["--help" | "-h" | "help"] => println!("{MODELS_USAGE}"),
        _ => anyhow::bail!("unknown models command\n\n{MODELS_USAGE}"),
    }
    Ok(())
}

const FOLLOWED: &str = "A running plugin follows the change within a few seconds";

fn main() -> anyhow::Result<()> {
    // Before any thread: glibc's malloc settings are process-wide.
    nw_detect::memory::configure();
    use_release_gstreamer();
    if std::env::args().nth(1).as_deref() == Some("access-codes") {
        return access_codes(std::env::args().skip(2).collect());
    }
    if std::env::args().nth(1).as_deref() == Some("models") {
        return models_command(std::env::args().skip(2).collect());
    }
    let mut listen = None;
    let options = Options::default();
    let mut parent = None;
    let mut identity = None;
    let mut access = None;
    let mut open = false;
    let mut model = None;
    let mut classes = None;
    let mut folder = models_dir();
    let mut own_folder = false;
    let mut engine = engine_from_environment()?;
    let mut check_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => {
                listen = Some(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--listen needs an address"))?,
                )
            }
            "--identity" => {
                identity = Some(std::path::PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--identity needs a path"))?,
                ))
            }
            "--access-codes" => {
                access =
                    Some(std::path::PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("--access-codes needs a path")
                    })?))
            }
            "--model" => {
                model = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--model needs a path"))?,
                ))
            }
            "--classes" => {
                classes = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--classes needs a path"))?,
                ))
            }
            "--models" => {
                own_folder = true;
                folder = PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--models needs a folder"))?,
                )
            }
            "--device" => {
                engine.device = parse_device(
                    &args
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("--device needs a device"))?,
                )?
            }
            "--threads" => {
                engine.threads = Some(parse_threads(
                    &args
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("--threads needs a number"))?,
                )?)
            }
            "--onnxruntime" => {
                engine.onnxruntime = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--onnxruntime needs a path"))?,
                ))
            }
            "--hardware-decoding" => eprintln!(
                "nw-detect: --hardware-decoding is ignored: choose each camera's Video decoder in its settings"
            ),
            "--parent-pid" => {
                parent = Some(
                    args.next()
                        .ok_or_else(|| anyhow::anyhow!("--parent-pid needs a PID"))?
                        .parse::<u32>()?,
                )
            }
            "--open" => open = true,
            "--check" => check_only = true,
            "--version" => {
                println!("nw-detect {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other => anyhow::bail!("unknown argument {other:?}\n\n{}", usage()),
        }
    }
    engine.cache = Some(state_dir().join("tensorrt"));
    if check_only {
        return check(model.as_deref(), classes.as_deref(), &engine);
    }
    use_bundled_gstreamer();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,ort=warn")),
        )
        .init();
    // A list that cannot be read stops the daemon: never serve everyone instead.
    let access = std::sync::Arc::new(match access {
        Some(path) => access::Access::load(&path)?,
        None => access::Access::default(),
    });
    access.watch()?;
    gstreamer::init()?;
    let loaded = nw_detect::detector::install_all(
        model.as_deref(),
        classes.as_deref(),
        Some(&folder),
        &engine,
    )?;
    let running = loaded.engine();
    tracing::info!(
        model = %loaded.name,
        classes = loaded.classes.len(),
        input = loaded.size,
        device = running.device.id(),
        threads = engine.threads.unwrap_or(0),
        "Model loaded"
    );
    if let Some(parent) = parent {
        watch_parent(parent)?;
    }
    let address = Address::parse(&listen.unwrap_or_else(default_address))?;
    // A recorder needs nothing but this address to use the plugin: it proves
    // only its own key. On an address others can reach that is everyone, so
    // say so (vulnerability checklist R10).
    if network_facing(&address) && !access.restricted() && !open {
        anyhow::bail!(
            "{address} can be reached from other machines, and without --access-codes every \
             recorder that reaches it may use this plugin. Give --access-codes PATH (see \
             `nw-detect access-codes add`), or --open to serve every recorder."
        );
    }
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        access_codes = access.restricted(),
        "nw-detect starting"
    );
    nw_detect::memory::report();
    let identity = identity.unwrap_or_else(|| state_root().join("nw-detect.key"));
    let key = nw_analytics_sdk::secrets::signing_key(&identity)?;
    // As NeuroWatch's Plugins page shows it, to compare before approving.
    let public = nw_analytics_sdk::identity::public_key(&key);
    if let Some(fingerprint) = nw_analytics_sdk::identity::fingerprint(&public) {
        let grouped: Vec<&str> = fingerprint
            .as_bytes()
            .chunks(8)
            .filter_map(|group| std::str::from_utf8(group).ok())
            .collect();
        tracing::info!(fingerprint = %grouped.join(" "), "Plugin key");
    }
    if !own_folder {
        nw_detect::detector::set_followed();
    }
    nw_detect::library::watch(&folder)?;
    server::listen_with_identity(&address, options, std::sync::Arc::new(key), access)
}

/// The usage text, with the devices this build offers here.
fn usage() -> String {
    USAGE.replace("{devices}", &Device::choices().join(", "))
}

/// `NW_DETECT_DEVICE` and `NW_DETECT_THREADS`, for a service started without
/// arguments; the flags win.
fn engine_from_environment() -> anyhow::Result<EngineOptions> {
    let mut engine = EngineOptions::default();
    if let Some(device) = std::env::var("NW_DETECT_DEVICE")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        engine.device =
            parse_device(device.trim()).map_err(|e| anyhow::anyhow!("NW_DETECT_DEVICE: {e}"))?;
    }
    if let Some(threads) = std::env::var("NW_DETECT_THREADS")
        .ok()
        .filter(|v| !v.trim().is_empty())
    {
        engine.threads = Some(
            parse_threads(threads.trim()).map_err(|e| anyhow::anyhow!("NW_DETECT_THREADS: {e}"))?,
        );
    }
    Ok(engine)
}

fn parse_device(value: &str) -> anyhow::Result<Device> {
    value.parse::<Device>().map_err(anyhow::Error::msg)
}

/// 1 to 64 threads (0: the default).
fn parse_threads(value: &str) -> anyhow::Result<usize> {
    let threads: usize = value
        .parse()
        .map_err(|_| anyhow::anyhow!("--threads needs a whole number, not {value:?}"))?;
    anyhow::ensure!(
        threads <= nw_detect::detector::MAX_THREADS,
        "--threads: at most 64"
    );
    Ok(threads)
}

/// `<state>/neurowatch/plugins`: where the plugin keeps its key.
fn state_root() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .or_else(|| std::env::var_os("LOCALAPPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join(".local/state")
        })
        .join("neurowatch/plugins")
}

/// This plugin's own folder in [`state_root`] (TensorRT's engines).
fn state_dir() -> PathBuf {
    state_root().join("nw-detect")
}

/// The models the user added (`nw-detect models`).
fn models_dir() -> PathBuf {
    state_dir().join("models")
}

/// `--check`: the GStreamer in use and whether it can run the analysis.
fn check(
    model: Option<&Path>,
    classes: Option<&Path>,
    engine: &EngineOptions,
) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,ort=error")),
        )
        .with_writer(std::io::stderr)
        .init();
    use_bundled_gstreamer();
    gstreamer::init()?;
    println!("nw-detect {}", env!("CARGO_PKG_VERSION"));
    println!("{}", gstreamer::version_string());
    let missing = nw_detect::worker::missing_elements();
    if !missing.is_empty() {
        anyhow::bail!("GStreamer elements missing: {}", missing.join(", "));
    }
    println!("All required elements found");
    let hardware = nw_detect::worker::hardware_decoders();
    println!(
        "Hardware decoders: {}",
        if hardware.is_empty() {
            "none".to_owned()
        } else {
            hardware.join(", ")
        }
    );
    if let Some(reason) = nw_detect::worker::va_blocked() {
        println!("VA-API not used: {reason}");
    }
    let scalers = nw_detect::worker::gpu_scalers();
    println!(
        "GPU scalers (optional): {}",
        if scalers.is_empty() {
            "none (the CPU scales)".to_owned()
        } else {
            scalers.join(", ")
        }
    );
    let loaded = nw_detect::detector::install_with(model, classes, engine)?;
    let grey = vec![114u8; nw_detect::worker::ANALYSIS_WIDTH * 234 * 3];
    let started = std::time::Instant::now();
    loaded.detect(&grey, nw_detect::worker::ANALYSIS_WIDTH, 234, 0.5)?;
    let first = started.elapsed();
    // The first picture includes warming up: time a few more.
    let mut times = nw_detect::engine::InferenceTimes::default();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        loaded.detect(&grey, nw_detect::worker::ANALYSIS_WIDTH, 234, 0.5)?;
        times.add(started.elapsed());
    }
    println!(
        "Model: {} ({0}×{0} input); one picture took {1} ms",
        loaded.size,
        first.as_millis(),
    );
    let running = loaded.engine();
    println!(
        "Detection: {}{}{}",
        running.words(times.average()),
        match engine.threads {
            Some(threads) if threads > 0 => format!(", --threads {threads}"),
            _ => String::new(),
        },
        loaded
            .runtime_library()
            .map(|library| format!(" (ONNX Runtime: {library})"))
            .unwrap_or_default()
    );
    if let Some(fallback) = running.fallback {
        println!("Not on {}: {}", fallback.wanted.shown(), fallback.why);
        #[cfg(feature = "onnxruntime")]
        if fallback.why == nw_detect::engine::NOT_FOUND {
            let looked: Vec<String> =
                nw_detect::engine::runtime_candidates(engine.onnxruntime.as_deref())
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect();
            println!("Looked for ONNX Runtime at: {}", looked.join(", "));
        }
    }
    println!("Devices offered: {}", Device::choices().join(", "));
    let usable: Vec<&str> = Device::usable(engine.onnxruntime.as_deref())
        .into_iter()
        .map(Device::id)
        .collect();
    println!("Can be used here: {}", usable.join(", "));
    println!("Model file: {}", loaded.name);
    println!(
        "Classes: {} ({} classes)",
        loaded.classes.name,
        loaded.classes.len()
    );
    Ok(())
}

/// Started by hand from a NeuroWatch checkout, run on its release GStreamer
/// SDK (`.cache/gstreamer-sdk-<version>`) rather than the system's, as
/// NeuroWatch runs its own backend: Ubuntu 24.04's 1.24.2 logs
/// `gst_mini_object_unref: assertion 'mini_object != NULL' failed` for every
/// picture the analysis rate drops, and its VA-API leaks. GStreamer's libraries
/// load at start, so this starts the process again with them
/// (`gstreamer_runtime`). A release bundle, a copy NeuroWatch runs (it sets the
/// plugin path) and `NW_GSTREAMER_SDK=0` keep what they have.
fn use_release_gstreamer() {
    #[cfg(unix)]
    {
        use nw_detect::gstreamer_runtime::{choose, environment, Choice};
        use std::os::unix::process::CommandExt;
        let Some(exe) = std::env::current_exe()
            .ok()
            .and_then(|e| e.canonicalize().ok())
        else {
            return;
        };
        let chosen = choose(
            &exe,
            std::env::var_os("GST_PLUGIN_SYSTEM_PATH_1_0").as_deref(),
            std::env::var_os("NW_GSTREAMER_SDK").as_deref(),
        );
        let Choice::Use(sdk) = chosen else {
            return;
        };
        let cache = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
            .unwrap_or_else(std::env::temp_dir)
            .join("nw-detect");
        if let Err(error) = std::fs::create_dir_all(&cache) {
            eprintln!("nw-detect: {error}: staying on the system's GStreamer");
            return;
        }
        let mut again = std::process::Command::new(&exe);
        again.args(std::env::args_os().skip(1));
        let library_path = std::env::var_os("LD_LIBRARY_PATH");
        for (name, value) in environment(&sdk, &cache, library_path.as_deref()) {
            again.env(name, value);
        }
        // Only returns if it failed: carry on where we are.
        let error = again.exec();
        eprintln!("nw-detect: could not start on {}: {error}", sdk.display());
    }
}

/// A release bundle carries its own GStreamer (`gstreamer/lib/gstreamer-1.0`
/// beside `bin/`, as NeuroWatch's own packages do): use only its plugins,
/// with a registry of their own. A variable the environment already sets
/// wins (NeuroWatch sets them for the copy it runs). Called before any
/// other thread starts.
fn use_bundled_gstreamer() {
    let root = std::env::current_exe()
        .and_then(|exe| exe.canonicalize())
        .ok()
        .and_then(|exe| Some(exe.parent()?.parent()?.to_path_buf()));
    let Some(root) = root else {
        return;
    };
    let plugins = root.join("gstreamer").join("lib").join("gstreamer-1.0");
    if !plugins.is_dir() {
        return;
    }
    let cache = std::env::var_os(if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "XDG_CACHE_HOME"
    })
    .map(PathBuf::from)
    .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
    .unwrap_or_else(std::env::temp_dir);
    let mut settings = vec![
        (
            "GST_PLUGIN_SYSTEM_PATH_1_0",
            plugins.clone().into_os_string(),
        ),
        ("GST_PLUGIN_PATH_1_0", plugins.into_os_string()),
        (
            "GST_REGISTRY_1_0",
            cache
                .join("nw-detect")
                .join("gstreamer-registry.bin")
                .into_os_string(),
        ),
    ];
    // No plugin scanner ships: scan in this process.
    if std::env::var_os("GST_PLUGIN_SCANNER_1_0").is_none() {
        settings.push(("GST_REGISTRY_FORK", "no".into()));
    }
    for (name, value) in settings {
        if std::env::var_os(name).is_none() {
            std::env::set_var(name, value);
        }
    }
}

/// A crashed recorder must not leave an orphan detector behind. Normal
/// shutdown is also handled by the recorder's owned-child process handle.
fn watch_parent(parent: u32) -> std::io::Result<()> {
    #[cfg(unix)]
    if unsafe { libc::getppid() } as u32 != parent {
        return Err(std::io::Error::other("parent process changed"));
    }
    #[cfg(windows)]
    let handle = {
        use std::os::windows::io::{FromRawHandle, OwnedHandle};
        let handle = unsafe {
            windows_sys::Win32::System::Threading::OpenProcess(
                windows_sys::Win32::System::Threading::PROCESS_SYNCHRONIZE,
                0,
                parent,
            )
        };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        unsafe { OwnedHandle::from_raw_handle(handle) }
    };
    std::thread::Builder::new()
        .name("parent-watch".into())
        .spawn(move || {
            #[cfg(unix)]
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if unsafe { libc::getppid() } as u32 != parent {
                    std::process::exit(0);
                }
            }
            #[cfg(windows)]
            {
                use std::os::windows::io::AsRawHandle;
                unsafe {
                    windows_sys::Win32::System::Threading::WaitForSingleObject(
                        handle.as_raw_handle(),
                        u32::MAX,
                    );
                }
                std::process::exit(0);
            }
        })
        .map(|_| ())
}

/// Beside NeuroWatch's own socket (`$XDG_RUNTIME_DIR/neurowatch`).
fn default_address() -> String {
    if cfg!(unix) {
        let runtime = std::env::var("XDG_RUNTIME_DIR")
            .ok()
            .filter(|dir| !dir.is_empty())
            .unwrap_or_else(|| "/tmp".into());
        format!("unix:{runtime}/neurowatch/plugins/nw-detect.sock")
    } else {
        r"pipe:\\.\pipe\neurowatch-detect".into()
    }
}

fn access_codes(args: Vec<String>) -> anyhow::Result<()> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let open = |path: &str| -> anyhow::Result<access::CodeFile> {
        access::CodeFile::read(Path::new(path))
    };
    match args.as_slice() {
        ["add", path, name, rest @ ..] => {
            let mut max = None;
            let mut from_stdin = false;
            let mut rest = rest.iter();
            while let Some(arg) = rest.next() {
                match *arg {
                    "--max-connections" => {
                        max = Some(
                            rest.next()
                                .ok_or_else(|| anyhow::anyhow!("--max-connections needs a number"))?
                                .parse::<usize>()?,
                        )
                    }
                    "--code-stdin" => from_stdin = true,
                    other => anyhow::bail!("unknown argument {other:?}\n\n{ACCESS_USAGE}"),
                }
            }
            let max = max.ok_or_else(|| anyhow::anyhow!("add needs --max-connections N"))?;
            let mut file = match Path::new(path).exists() {
                true => open(path)?,
                false => access::CodeFile::new()?,
            };
            let code = if from_stdin {
                let mut line = String::new();
                std::io::stdin().read_line(&mut line)?;
                line.trim_end_matches(['\r', '\n']).to_owned()
            } else {
                access::new_code()?
            };
            access::check_code(&code).map_err(anyhow::Error::msg)?;
            file.add(name, &code, max).map_err(anyhow::Error::msg)?;
            file.write(Path::new(path))?;
            if from_stdin {
                println!("Added {name} (up to {max} at once).");
            } else {
                println!("Code for {name} (up to {max} at once). It is shown only now:\n{code}");
            }
        }
        ["limit", path, name, max] => {
            let max = max.parse::<usize>()?;
            let mut file = open(path)?;
            anyhow::ensure!(file.set_limit(name, max), "no code named {name:?}");
            file.write(Path::new(path))?;
            println!("{name} now admits up to {max} at once.");
        }
        ["remove", path, name] => {
            let mut file = open(path)?;
            anyhow::ensure!(file.remove(name), "no code named {name:?}");
            file.write(Path::new(path))?;
            println!("Removed {name}.");
        }
        ["list", path] => {
            for code in open(path)?.codes {
                println!("{}\t{}", code.name, code.max_connections);
            }
        }
        ["-h" | "--help"] | [] => println!("{ACCESS_USAGE}"),
        _ => anyhow::bail!("{ACCESS_USAGE}"),
    }
    Ok(())
}

/// A `quic:` or `tls:` address other machines can reach (not loopback; one
/// that cannot be resolved counts as reachable).
fn network_facing(address: &Address) -> bool {
    use std::net::ToSocketAddrs;
    match address {
        Address::Quic { host, port } | Address::Tls { host, port } => (host.as_str(), *port)
            .to_socket_addrs()
            .map_or(true, |mut found| {
                found.any(|socket| !socket.ip().is_loopback())
            }),
        _ => false,
    }
}

#[cfg(test)]
mod network_tests {
    use super::*;

    #[test]
    fn only_quic_and_tls_beyond_loopback_face_the_network() {
        for (address, facing) in [
            ("quic:0.0.0.0:7690", true),
            ("tls:0.0.0.0:7690", true),
            ("quic:127.0.0.1:7690", false),
            ("tls:[::1]:7690", false),
            ("tcp:127.0.0.1:7690", false),
        ] {
            assert_eq!(
                network_facing(&Address::parse(address).unwrap()),
                facing,
                "{address}"
            );
        }
    }
}
