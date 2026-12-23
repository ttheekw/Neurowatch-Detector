//! The folder of added models while the plugin runs. A test of its own
//! process: the models it reloads are the process's.
use nw_detect::{detector, engine::EngineOptions, library::Library};
use std::path::Path;

#[test]
fn models_come_and_go_while_the_plugin_runs() {
    let folder = std::env::temp_dir().join(format!("nw-detect-library-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let incoming = folder.join("incoming");
    std::fs::create_dir_all(&incoming).unwrap();
    detector::install_all(None, None, Some(&folder), &EngineOptions::default()).unwrap();
    let before = detector::generation();
    let mut library = Library::new(&folder);
    // Another plugin on this computer takes nothing in.
    let mut second = Library::new(&folder);
    library.tick();
    let status = || -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(folder.join("status.json")).unwrap()).unwrap()
    };
    assert_eq!(status()["models"].as_array().unwrap().len(), 1, "built in");
    assert_eq!(detector::generation(), before, "nothing changed");

    // The app adds a good model and one that is not a model.
    let nano = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/yolox_nano.onnx");
    std::fs::copy(&nano, incoming.join("a1.onnx")).unwrap();
    std::fs::copy(
        nano.with_extension("json"),
        incoming.join("a1.classes.json"),
    )
    .unwrap();
    std::fs::write(
        incoming.join("a1.request.json"),
        r#"{"name": "Site model"}"#,
    )
    .unwrap();
    std::fs::write(incoming.join("b2.onnx"), "not a model").unwrap();
    std::fs::write(incoming.join("b2.request.json"), r#"{"name": "Broken"}"#).unwrap();
    // Not requests: a path, and one without its request yet.
    std::fs::write(incoming.join("..x.request.json"), "{}").unwrap();
    std::fs::write(incoming.join("c3.onnx"), "half").unwrap();
    second.tick();
    assert!(incoming.join("a1.request.json").exists());
    #[cfg(unix)]
    let mut recorder = {
        let (node, plugin) = std::os::unix::net::UnixStream::pair().unwrap();
        let options = nw_detect::worker::Options::default();
        std::thread::spawn(move || nw_detect::server::serve_local(plugin, options));
        node.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        node
    };
    library.tick();
    // NeuroWatch asks for the manifest once per connection.
    #[cfg(unix)]
    {
        let started = std::time::Instant::now();
        let read = std::io::Read::read(&mut recorder, &mut [0; 16]);
        assert!(matches!(read, Ok(0)), "the connection is closed: {read:?}");
        assert!(started.elapsed() < std::time::Duration::from_secs(4));
    }
    assert_eq!(detector::generation(), before + 1);
    let models = status()["models"].clone();
    assert_eq!(models[1]["id"], "site_model");
    assert_eq!(models[1]["name"], "Site model");
    assert_eq!(models[1]["state"], "ready");
    assert_eq!(models[1]["kinds"], 80);
    assert!(detector::shared_classes()
        .find("site_model__person")
        .is_some());
    // The settings form learns whose classes they are, and where to start.
    let schema = nw_detect::manifest::manifest().config_schema.unwrap();
    let offered = &schema["properties"]["classes"]["x-nw-models"];
    assert_eq!(offered[0]["prefix"], "");
    assert_eq!(offered[1]["prefix"], "site_model__");
    assert!(offered[1]["start"]
        .as_array()
        .unwrap()
        .contains(&"site_model__person".into()));
    let error: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(incoming.join("b2.error.json")).unwrap())
            .unwrap();
    assert_eq!(error["name"], "Broken");
    assert!(error["error"]
        .as_str()
        .unwrap()
        .contains("not an ONNX model"));
    let mut left: Vec<_> = std::fs::read_dir(&incoming)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    left.sort();
    assert_eq!(left, ["..x.request.json", "b2.error.json", "c3.onnx"]);
    library.tick();
    assert_eq!(detector::generation(), before + 1, "loaded once");

    // Taken away: gone once the folder has settled.
    nw_detect::models::remove(&folder, "site_model").unwrap();
    library.tick();
    assert_eq!(detector::generation(), before + 1, "it may still change");
    library.tick();
    assert_eq!(detector::generation(), before + 2);
    assert!(detector::shared_classes()
        .find("site_model__person")
        .is_none());
    assert_eq!(status()["models"].as_array().unwrap().len(), 1);
    std::fs::remove_dir_all(&folder).unwrap();
}
