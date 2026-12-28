#![cfg(unix)]
//! The daemon served over a socket pair, driven as NeuroWatch drives it:
//! real H.264 of a moving ball in, motion events out.
use gstreamer::prelude::*;
use nw_analytics_protocol::{
    error_code,
    frame::{flags, read_frame, write_frame, Frame, MediaKind, MediaUnit},
    method,
    rpc::Message,
};
use nw_detect::{server, worker::Options};
use serde_json::{json, Value};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

/// The built-in model and, beside it, the fixture model as one a user added.
fn load_models() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let options = nw_detect::engine::EngineOptions::default();
    nw_detect::detector::install_all(None, None, Some(&folder), &options).unwrap();
}

struct Node {
    conn: UnixStream,
    next_id: u64,
}

impl Node {
    fn connect() -> Self {
        // The daemon loads its model at start, before any recorder connects.
        load_models();
        let (node, plugin) = UnixStream::pair().unwrap();
        let reader = plugin.try_clone().unwrap();
        std::thread::spawn(move || server::serve(reader, plugin, Options::default()));
        node.set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        Self {
            conn: node,
            next_id: 1,
        }
    }

    fn send(&mut self, message: Message) {
        write_frame(&mut self.conn, &Frame::Message(message.to_value())).unwrap();
    }

    fn notify(&mut self, name: &str, params: Value) {
        self.send(Message::notification(name, params));
    }

    /// A request and its answer; notifications in between are returned too.
    fn call(
        &mut self,
        name: &str,
        mut params: Value,
    ) -> (Result<Value, i64>, Vec<(String, Value)>) {
        let challenge =
            (name == method::HELLO).then(|| nw_analytics_sdk::identity::challenge().unwrap());
        if let Some(challenge) = &challenge {
            params["challenge"] = json!(challenge);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.send(Message::request(id, name, params));
        let mut seen = vec![];
        loop {
            match self.read() {
                Message::Response {
                    id: answered,
                    result,
                } if answered == id => {
                    if let (Some(challenge), Ok(value)) = (&challenge, &result) {
                        let manifest = serde_json::from_value(value.clone()).unwrap();
                        assert!(nw_analytics_sdk::identity::verify_manifest(
                            &manifest, challenge, ""
                        ));
                        let auth = nw_analytics_sdk::identity::authenticate(
                            &nw_analytics_sdk::identity::SigningKey::from_bytes(&[9; 32]),
                            challenge,
                            manifest.identity.as_ref().unwrap(),
                            None,
                        );
                        let (authorized, notices) =
                            self.call(method::AUTHENTICATE, serde_json::to_value(auth).unwrap());
                        assert!(authorized.is_ok());
                        seen.extend(notices);
                    }
                    return (result.map_err(|e| e.code), seen);
                }
                Message::Notification { method, params } => seen.push((method, params)),
                _ => {}
            }
        }
    }

    fn read(&mut self) -> Message {
        match read_frame(&mut self.conn).expect("a frame from the plugin") {
            Frame::Message(value) => Message::from_value(value).unwrap(),
            Frame::Media(_) => panic!("plugins never send media"),
        }
    }
}

/// H.264 access units (Annex-B) of a ball bouncing on black, 25 fps.
fn ball_units(frames: u32) -> Vec<(Vec<u8>, u64, bool)> {
    gstreamer::init().unwrap();
    let pipeline = gstreamer::parse::launch(&format!(
        "videotestsrc num-buffers={frames} pattern=ball \
         ! video/x-raw,format=I420,width=320,height=240,framerate=25/1 \
         ! x264enc speed-preset=ultrafast tune=zerolatency key-int-max=25 \
         ! h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au \
         ! appsink name=sink sync=false"
    ))
    .unwrap()
    .downcast::<gstreamer::Pipeline>()
    .unwrap();
    let sink = pipeline
        .by_name("sink")
        .unwrap()
        .downcast::<gstreamer_app::AppSink>()
        .unwrap();
    pipeline.set_state(gstreamer::State::Playing).unwrap();
    let mut units = vec![];
    while let Some(sample) = sink.try_pull_sample(gstreamer::ClockTime::from_seconds(10)) {
        let buffer = sample.buffer().unwrap();
        let keyframe = !buffer.flags().contains(gstreamer::BufferFlags::DELTA_UNIT);
        let pts = buffer.pts().unwrap().nseconds();
        units.push((buffer.map_readable().unwrap().to_vec(), pts, keyframe));
    }
    pipeline.set_state(gstreamer::State::Null).unwrap();
    assert_eq!(units.len(), frames as usize);
    units
}

/// H.264 access units of one still picture (any file GStreamer decodes),
/// 640×360 at 25 fps.
fn picture_units(path: &str, frames: u32) -> Vec<(Vec<u8>, u64, bool)> {
    gstreamer::init().unwrap();
    let pipeline = gstreamer::parse::launch(&format!(
        "filesrc location=\"{path}\" ! decodebin ! imagefreeze num-buffers={frames} \
         ! videoscale ! videoconvert \
         ! video/x-raw,format=I420,width=640,height=360,framerate=25/1,pixel-aspect-ratio=1/1 \
         ! x264enc speed-preset=ultrafast tune=zerolatency key-int-max=25 \
         ! h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au \
         ! appsink name=sink sync=false"
    ))
    .unwrap()
    .downcast::<gstreamer::Pipeline>()
    .unwrap();
    let sink = pipeline
        .by_name("sink")
        .unwrap()
        .downcast::<gstreamer_app::AppSink>()
        .unwrap();
    pipeline.set_state(gstreamer::State::Playing).unwrap();
    let mut units = vec![];
    while let Some(sample) = sink.try_pull_sample(gstreamer::ClockTime::from_seconds(10)) {
        let buffer = sample.buffer().unwrap();
        let keyframe = !buffer.flags().contains(gstreamer::BufferFlags::DELTA_UNIT);
        let pts = buffer.pts().unwrap().nseconds();
        units.push((buffer.map_readable().unwrap().to_vec(), pts, keyframe));
    }
    pipeline.set_state(gstreamer::State::Null).unwrap();
    units
}

/// What the plugin said: method and parameters, in order.
type Said = [(String, Value)];

/// Sends `units` to `binding` as a camera would, then collects what the
/// plugin says until `done` holds or 15 s pass.
fn analyse(
    node: &mut Node,
    binding: u32,
    units: Vec<(Vec<u8>, u64, bool)>,
    width: u32,
    height: u32,
    done: &dyn Fn(&Said) -> bool,
) -> Vec<(String, Value)> {
    node.notify(
        method::STREAM_FORMAT,
        json!({"binding": binding, "codec": "h264", "width": width, "height": height}),
    );
    let started = 1_761_000_000_000_000i64;
    for (seq, (data, pts, keyframe)) in units.into_iter().enumerate() {
        let mut unit_flags = if keyframe { flags::KEYFRAME } else { 0 };
        if seq == 0 {
            unit_flags |= flags::DISCONTINUITY;
        }
        let unit = MediaUnit {
            media: MediaKind::Video,
            flags: unit_flags,
            binding,
            seq: seq as u64,
            time_us: started + (pts / 1000) as i64,
            pts_ns: Some(pts),
            dts_ns: None,
            data,
        };
        write_frame(&mut node.conn, &Frame::Media(unit)).unwrap();
        std::thread::sleep(Duration::from_millis(5));
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut seen: Vec<(String, Value)> = vec![];
    while !done(&seen) && Instant::now() < deadline {
        if let Message::Notification {
            method: name,
            params,
        } = node.read()
        {
            seen.push((name, params));
        }
    }
    seen
}

fn hello(node: &mut Node) -> Value {
    let (manifest, _) = node.call(
        method::HELLO,
        json!({"protocol": 1, "node": {"name": "Test", "version": "0"}}),
    );
    manifest.unwrap()
}

#[test]
fn a_camera_is_analysed_with_nothing_reported_in_an_empty_scene() {
    let units = ball_units(150);
    let mut node = Node::connect();
    let manifest = hello(&mut node);
    assert_eq!(manifest["id"], "nw.detect");
    assert_eq!(manifest["event_kinds"][0]["id"], "person");
    assert_eq!(manifest["event_kinds"].as_array().map(Vec::len), Some(81));
    assert!(manifest["config_schema"]["properties"]["classes"].is_object());

    // The CPU, named: what the status reports is then known.
    let config = json!({"min_duration_sec": 0.0, "cooldown_sec": 1.0, "decoder": "software"});
    let (accepted, _) = node.call(
        method::ATTACH,
        json!({"binding": 4, "camera": {"id": "cam-1", "name": "Door"}, "config": config}),
    );
    assert_eq!(accepted.unwrap(), json!({"keyframes_only": false}));
    let counted = |p: &Value| {
        p["bindings"][0]["state"] == "running"
            && p["bindings"][0]["frames"].as_u64().unwrap_or(0) > 0
    };
    let seen = analyse(&mut node, 4, units, 320, 240, &|seen| {
        seen.iter().any(|(m, p)| m == method::STATUS && counted(p))
    });
    let status = seen
        .iter()
        .find(|(m, p)| m == method::STATUS && counted(p))
        .map(|(_, p)| p["bindings"][0].clone())
        .expect("the camera was analysed");
    // Who decodes, where the model runs and how fast, who scales.
    let decoder = status["decoder"].as_str().unwrap_or_default();
    assert!(
        decoder.starts_with("CPU (software) · CPU detection")
            && decoder.ends_with(" · scaled down on the CPU"),
        "{decoder}"
    );
    assert!(
        status["figures"].as_array().is_none_or(Vec::is_empty),
        "no counts are shown"
    );
    assert!(
        !seen.iter().any(|(m, _)| m == method::EVENT_START),
        "a test pattern holds nobody"
    );
    let (detached, _) = node.call(method::DETACH, json!({"binding": 4, "reason": "test"}));
    assert_eq!(detached.unwrap(), Value::Null);
}

/// `device` and `threads` are settings of the camera, changed while it runs:
/// an accelerator that cannot be used costs no picture and is explained, and
/// going back to the CPU takes the explanation away.
#[test]
fn where_the_model_runs_is_changed_in_the_cameras_settings() {
    use nw_detect::engine::Device;
    if !Device::Cuda.offered() || std::env::var_os("ORT_DYLIB_PATH").is_some() {
        return;
    }
    let mut node = Node::connect();
    let manifest = hello(&mut node);
    let device = &manifest["config_schema"]["properties"]["device"];
    // Not offered where it cannot be used, but a saved choice is still taken.
    assert_eq!(device["enum"], json!(["auto", "cpu"]));
    let config = |device: &str, threads: u8| json!({"decoder": "software", "analysis_fps": 5, "device": device, "threads": threads});
    node.call(
        method::ATTACH,
        json!({"binding": 9, "camera": {"id": "cam-9", "name": "Yard"}, "config": config("cuda", 0)}),
    )
    .0
    .unwrap();
    let said = |seen: &[(String, Value)], detail: &dyn Fn(Option<&str>) -> bool| {
        seen.iter().any(|(m, p)| {
            let status = &p["bindings"][0];
            m == method::STATUS
                && status["state"] == "running"
                && status["decoder"]
                    .as_str()
                    .is_some_and(|d| d.contains("CPU detection"))
                && detail(status["detail"].as_str())
        })
    };
    let explained = |detail: Option<&str>| {
        detail.is_some_and(|d| d.contains("the processor does it") && !d.contains("ONNX"))
    };
    let seen = analyse(&mut node, 9, ball_units(150), 320, 240, &|seen| {
        said(seen, &explained)
    });
    assert!(said(&seen, &explained), "runs on the CPU, saying why");

    node.call(
        method::CONFIGURE,
        json!({"binding": 9, "config": config("cpu", 2)}),
    )
    .0
    .unwrap();
    let seen = analyse(&mut node, 9, ball_units(150), 320, 240, &|seen| {
        said(seen, &|detail| detail.is_none())
    });
    assert!(
        said(&seen, &|detail| detail.is_none()),
        "nothing to explain"
    );
    let refused = node.call(
        method::VALIDATE_CONFIG,
        json!({"config": {"device": "abacus"}}),
    );
    assert_eq!(refused.0.unwrap()["ok"], false);
}

/// A real picture of a person, if the run provides one
/// (`NW_DETECT_TEST_PICTURE=/path/to/person.jpg`): reported as a person,
/// boxed, and ended when unbound.
#[test]
fn a_person_in_the_picture_is_reported_boxed_and_ended() {
    let Ok(path) = std::env::var("NW_DETECT_TEST_PICTURE") else {
        eprintln!("NW_DETECT_TEST_PICTURE is not set: skipped");
        return;
    };
    let units = picture_units(&path, 100);
    let mut node = Node::connect();
    hello(&mut node);
    let config = json!({"min_duration_sec": 0.0, "cooldown_sec": 1.0, "decoder": "software",
                        "analysis_fps": 5});
    node.call(
        method::ATTACH,
        json!({"binding": 6, "camera": {"id": "cam-2", "name": "Gate"}, "config": config}),
    )
    .0
    .unwrap();
    let boxed = |p: &Value| p["layer"] == "objects" && p["items"][0]["type"] == "box";
    let mut seen = analyse(&mut node, 6, units, 640, 360, &|seen| {
        seen.iter().any(|(m, _)| m == method::EVENT_START)
            && seen.iter().any(|(m, p)| m == method::OVERLAY && boxed(p))
    });
    let start = seen
        .iter()
        .find(|(m, _)| m == method::EVENT_START)
        .map(|(_, p)| p.clone())
        .expect("a person was reported");
    assert_eq!(start["kind"], "person");
    let label = seen
        .iter()
        .find(|(m, p)| m == method::OVERLAY && boxed(p))
        .map(|(_, p)| p["items"][0]["label"].as_str().unwrap_or("").to_owned())
        .expect("the person was boxed");
    assert!(label.starts_with("Person "), "{label}");
    let (_, during) = node.call(method::DETACH, json!({"binding": 6, "reason": "test"}));
    seen.extend(during);
    let numbers = |name: &str| -> Vec<Value> {
        seen.iter()
            .filter(|(m, _)| m == name)
            .map(|(_, p)| p["event"].clone())
            .collect()
    };
    assert_eq!(
        numbers(method::EVENT_START),
        numbers(method::EVENT_END),
        "every event that started ended"
    );
}

/// A camera that chose something of an added model: offered beside the
/// built-in kinds, found on real video, reported and boxed under its name.
#[test]
fn an_added_models_kinds_are_offered_and_reported() {
    let mut node = Node::connect();
    let manifest = hello(&mut node);
    let kinds = manifest["event_kinds"].as_array().unwrap();
    assert_eq!(kinds[0], json!({"id": "person", "label": "Person"}));
    let added: Vec<&Value> = kinds
        .iter()
        .filter(|kind| kind["id"].as_str().unwrap().starts_with("motion__"))
        .collect();
    assert!(!added.is_empty() && kinds.len() == 80 + added.len());
    let id = added[0]["id"].as_str().unwrap();
    let config = json!({"classes": [{"id": "person"}, {"id": id, "confidence": 10, "confirm": 10}],
                        "min_duration_sec": 0.0, "decoder": "software", "analysis_fps": 5});
    node.call(
        method::ATTACH,
        json!({"binding": 9, "camera": {"id": "cam-9", "name": "Yard"}, "config": config}),
    )
    .0
    .unwrap();
    let boxed = |p: &Value| p["layer"] == "objects" && p["items"][0]["type"] == "box";
    let seen = analyse(&mut node, 9, ball_units(100), 320, 240, &|seen| {
        seen.iter().any(|(m, _)| m == method::EVENT_START)
            && seen.iter().any(|(m, p)| m == method::OVERLAY && boxed(p))
    });
    let start = seen.iter().find(|(m, _)| m == method::EVENT_START);
    assert_eq!(start.expect("an event").1["kind"], id);
}

/// Joining a stream already running gives large timestamps from the first
/// picture. 6 s of 25 fps video, at its own pace, must still be analysed at
/// the camera's rate (5 a second here).
#[test]
fn a_stream_joined_mid_way_is_analysed_at_the_same_rate() {
    let units = ball_units(150);
    let mut node = Node::connect();
    let (manifest, _) = node.call(
        method::HELLO,
        json!({"protocol": 1, "node": {"name": "Test", "version": "0"}}),
    );
    manifest.unwrap();
    let (accepted, _) = node.call(
        method::ATTACH,
        json!({"binding": 5, "camera": {"id": "cam-1", "name": "Door"}, "config": {"analysis_fps": 5}}),
    );
    accepted.unwrap();
    node.notify(
        method::STREAM_FORMAT,
        json!({"binding": 5, "codec": "h264", "width": 320, "height": 240}),
    );
    const JOINED_AT_NS: u64 = 600_000_000_000;
    let started = 1_761_000_000_000_000i64;
    // On its own thread: the plugin's replies have to be read meanwhile, or
    // they fill the socket and both sides stop.
    let mut conn = node.conn.try_clone().unwrap();
    let writer = std::thread::spawn(move || {
        let clock = Instant::now();
        for (seq, (data, pts, keyframe)) in units.into_iter().enumerate() {
            // 25 fps by count: the encoder's first timestamp may be far from zero.
            let due = Duration::from_millis(seq as u64 * 40);
            std::thread::sleep(due.saturating_sub(clock.elapsed()));
            let mut unit_flags = if keyframe { flags::KEYFRAME } else { 0 };
            if seq == 0 {
                unit_flags |= flags::DISCONTINUITY;
            }
            let unit = MediaUnit {
                media: MediaKind::Video,
                flags: unit_flags,
                binding: 5,
                seq: seq as u64,
                time_us: started + (pts / 1000) as i64,
                pts_ns: Some(JOINED_AT_NS + pts),
                dts_ns: None,
                data,
            };
            write_frame(&mut conn, &Frame::Media(unit)).unwrap();
        }
    });
    // Statuses carry the pictures analysed so far. Read on a thread too: a plugin
    // with no more video has nothing to say, and this must end regardless.
    let mut replies = node.conn.try_clone().unwrap();
    let (found, statuses) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        while let Ok(frame) = read_frame(&mut replies) {
            if let Frame::Message(value) = frame {
                if let Ok(Message::Notification {
                    method: name,
                    params,
                }) = Message::from_value(value)
                {
                    if name == method::STATUS && found.send(params).is_err() {
                        return;
                    }
                }
            }
        }
    });
    let begun = Instant::now();
    let mut analysed = 0;
    let mut decoder = None;
    while begun.elapsed() < Duration::from_secs(8) {
        if let Ok(params) = statuses.recv_timeout(Duration::from_millis(250)) {
            let frames = params["bindings"][0]["frames"].as_u64().unwrap_or(0);
            analysed = analysed.max(frames);
            if let Some(name) = params["bindings"][0]["decoder"].as_str() {
                decoder = Some(name.to_owned());
            }
        }
    }
    // Automatic (no setting): whichever decoder this machine has, named.
    eprintln!("Automatic decoded on {decoder:?}");
    assert!(decoder.is_some_and(|name| !name.is_empty()));
    writer.join().unwrap();
    // The reading thread holds the connection open otherwise.
    node.conn.shutdown(std::net::Shutdown::Both).unwrap();
    assert!(
        (20..=36).contains(&analysed),
        "6 s at 5 fps is about 30 pictures, not the 150 sent: {analysed}"
    );
}

#[test]
fn requests_are_checked() {
    let mut node = Node::connect();
    let (early, _) = node.call(method::ATTACH, json!({}));
    assert_eq!(early.unwrap_err(), error_code::INVALID_PARAMS);
    let (old, _) = node.call(
        method::HELLO,
        json!({"protocol": 99, "node": {"name": "x", "version": "0"}}),
    );
    assert_eq!(old.unwrap_err(), error_code::UNSUPPORTED_PROTOCOL);
    node.call(
        method::HELLO,
        json!({"protocol": 1, "node": {"name": "x", "version": "0"}}),
    )
    .0
    .unwrap();

    let (bad, _) = node.call(
        method::ATTACH,
        json!({"binding": 1, "camera": {"id": "c", "name": "C"}, "config": {"classes": [{"id": "person", "confidence": 0}]}}),
    );
    assert_eq!(bad.unwrap_err(), error_code::INVALID_CONFIG);
    let (validation, _) = node.call(
        method::VALIDATE_CONFIG,
        json!({"config": {"cooldown_sec": 9999}}),
    );
    assert_eq!(validation.unwrap()["ok"], false);
    let (low_cpu, _) = node.call(
        method::ATTACH,
        json!({"binding": 2, "camera": {"id": "c", "name": "C"}, "config": {"low_cpu": true}}),
    );
    assert_eq!(low_cpu.unwrap()["keyframes_only"], true);
    let (motion_only, _) = node.call(
        method::ATTACH,
        json!({"binding": 3, "camera": {"id": "c", "name": "C"}, "config": {"motion_only": true}}),
    );
    assert_eq!(motion_only.unwrap()["keyframes_only"], false);
    let (invalid, _) = node.call(
        method::VALIDATE_CONFIG,
        json!({"config": {"motion_only": "true"}}),
    );
    assert_eq!(invalid.unwrap()["ok"], false);
    let (configured, _) = node.call(
        method::CONFIGURE,
        json!({"binding": 3, "config": {"motion_only": false}}),
    );
    assert!(configured.is_ok());
    let (unknown, _) = node.call(method::CONFIGURE, json!({"binding": 9, "config": {}}));
    assert_eq!(unknown.unwrap_err(), error_code::UNKNOWN_BINDING);
    let (gone, _) = node.call(method::DETACH, json!({"binding": 9, "reason": "x"}));
    assert_eq!(gone.unwrap_err(), error_code::UNKNOWN_BINDING);
}

#[test]
fn ignored_areas_can_choose_which_kinds_to_ignore() {
    let mut node = Node::connect();
    let manifest = hello(&mut node);
    let area = &manifest["config_schema"]["properties"]["zones"]["items"]["properties"];
    assert!(area["classes"].get("x-nw-zone-kinds").is_none());
    for key in [
        "frames",
        "loiter_sec",
        "min_speed_kmh",
        "sides_m",
        "events",
        "alerts",
    ] {
        assert_eq!(area[key]["x-nw-zone-kinds"], json!(["include"]), "{key}");
    }

    let mut config = json!({"zones": [{"id": "parking", "kind": "exclude",
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}]});
    for class_list in [None, Some(json!([])), Some(json!(["car"]))] {
        if let Some(list) = class_list {
            config["zones"][0]["classes"] = list;
        }
        let (validation, _) = node.call(method::VALIDATE_CONFIG, json!({"config": config}));
        assert_eq!(validation.unwrap()["ok"], true);
    }
    let (accepted, _) = node.call(
        method::ATTACH,
        json!({"binding": 1, "camera": {"id": "c", "name": "Driveway"}, "config": config}),
    );
    assert!(accepted.is_ok());
    config["zones"][0]["classes"] = json!(["person", "car"]);
    let (accepted, _) = node.call(method::CONFIGURE, json!({"binding": 1, "config": config}));
    assert!(accepted.is_ok());
    config["zones"][0]["classes"] = json!(["dragon"]);
    let (validation, _) = node.call(method::VALIDATE_CONFIG, json!({"config": config}));
    let validation = validation.unwrap();
    assert_eq!(validation["ok"], false);
    assert_eq!(
        validation["errors"][0]["message"],
        "parking: unknown class \"dragon\""
    );
    let (refused, _) = node.call(method::CONFIGURE, json!({"binding": 1, "config": config}));
    assert_eq!(refused.unwrap_err(), error_code::INVALID_CONFIG);
    let (refused, _) = node.call(
        method::ATTACH,
        json!({"binding": 2, "camera": {"id": "d", "name": "Door"}, "config": config}),
    );
    assert_eq!(refused.unwrap_err(), error_code::INVALID_CONFIG);
}

/// A picture's detections through the same rules the daemon uses, with the
/// objects already found so the test can place them in exactly the same spot.
#[test]
fn a_person_in_a_parked_car_spot_still_raises_an_alert_and_is_boxed() {
    use nw_analytics_protocol::messages::OverlayItem;
    use nw_detect::{
        activity::{Action, Activity},
        classes::ClassList,
        detector::{keep, Detection},
        drawing,
        objects::Objects,
        settings::validate,
    };
    let config = json!({"min_duration_sec": 0, "zones": [
        {"id": "driveway", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        {"id": "parking", "kind": "exclude", "classes": ["car"],
         "points": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.9], [0.3, 0.9]]}
    ]});
    let settings = validate(&config, &ClassList::built_in().unwrap()).unwrap();
    let mut objects = Objects::new();
    let mut activity = Activity::new(&settings);
    let mut actions = Vec::new();
    let detection = |class, id: &str, label: &str, rect| Detection {
        class,
        id: id.into(),
        label: label.into(),
        score: 0.9,
        rect,
    };
    for step in 0..4 {
        let now_ms = step * 500;
        let found = vec![
            detection(
                0,
                "person",
                "Person",
                [0.35 + 0.03 * step as f32, 0.4, 0.1, 0.3],
            ),
            detection(2, "car", "Car", [0.4, 0.4, 0.2, 0.3]),
        ];
        let kept = keep(found, &settings);
        objects.observe(&kept, &settings, now_ms);
        actions.extend(activity.observe(&objects.presence(&settings, now_ms), now_ms, None));
        let boxes = drawing::objects(&objects, &settings, now_ms);
        assert_eq!(boxes.len(), 1);
        assert!(
            matches!(&boxes[0], OverlayItem::Box { label: Some(label), .. }
                         if label.starts_with("Person "))
        );
        if step >= 2 {
            assert!(matches!(&boxes[0], OverlayItem::Box { style, .. }
                             if *style == drawing::style(0)));
        }
    }
    assert_eq!(activity.open_of("person"), 1);
    assert_eq!(activity.open_of("car"), 0);
    assert!(matches!(
        actions.as_slice(),
        [Action::Start { kind, alert: true, .. }, Action::Update { zones, alert: true, .. }]
            if kind == "person" && zones == &["driveway"]
    ));
}

#[test]
fn watched_area_box_sizes_are_offered_and_checked_by_the_daemon() {
    let mut node = Node::connect();
    let manifest = hello(&mut node);
    let area = &manifest["config_schema"]["properties"]["zones"]["items"];
    let limits = &area["properties"]["size_limits"];
    assert_eq!(limits["x-nw-zone-kinds"], json!(["include"]));
    assert_eq!(limits["default"], json!([]));
    // Every limit of an area is there to set, none folded away.
    assert_eq!(
        limits["items"]["x-nw-order"],
        json!(["confidence", "confirm", "min_size", "max_size"])
    );
    for key in ["size_limits", "loiter_sec", "frames"] {
        assert!(
            area["properties"][key].get("x-nw-advanced").is_none(),
            "{key}"
        );
    }
    // The name NeuroWatch's own plugin list and the docs use.
    assert_eq!(manifest["name"], "NeuroWatch Detect");
    assert_eq!(
        limits["items"]["properties"]["id"]["x-nw-labels"]["person"],
        "Person"
    );
    let mut config = json!({"classes": [{"id": "person", "min_size": 2}],
        "zones": [{"id": "gate", "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                   "size_limits": [{"id": "person", "min_size": 0.5, "max_size": 1.5,
                                    "confidence": 30, "confirm": 40}]}]});
    let validate = |node: &mut Node, config: &Value| {
        node.call(method::VALIDATE_CONFIG, json!({"config": config}))
            .0
            .unwrap()["ok"]
            == true
    };
    assert!(validate(&mut node, &config));
    node.call(
        method::ATTACH,
        json!({"binding": 1, "camera": {"id": "gate", "name": "Gate"}, "config": config}),
    )
    .0
    .unwrap();
    for limits in [
        json!([{"id": "person"}, {"id": "person", "min_size": 1}]),
        json!([{"id": "dragon"}]),
        json!([{"id": "person", "min_size": 3, "max_size": 2}]),
        json!([{"id": "person", "min_size": -1}]),
        json!([{"id": "person", "max_size": 101}]),
        json!([{"id": "person", "confidence": 5}]),
        json!([{"id": "person", "confirm": 100}]),
    ] {
        config["zones"][0]["size_limits"] = limits;
        assert!(!validate(&mut node, &config));
        let (bad, _) = node.call(method::CONFIGURE, json!({"binding": 1, "config": config}));
        assert_eq!(bad.unwrap_err(), error_code::INVALID_CONFIG);
    }
    config["zones"][0]["size_limits"] = json!([]);
    assert!(validate(&mut node, &config));
    config["zones"][0]
        .as_object_mut()
        .unwrap()
        .remove("size_limits");
    assert!(validate(&mut node, &config));
    node.call(method::CONFIGURE, json!({"binding": 1, "config": config}))
        .0
        .unwrap();
}

#[test]
fn area_box_sizes_decide_which_detections_become_events() {
    use nw_detect::{
        activity::{Action, Activity},
        classes::ClassList,
        detector::{keep, Detection},
        objects::Objects,
        settings::validate,
    };
    let config = json!({
        "classes": [{"id": "person", "min_size": 2, "max_size": 4}],
        "min_duration_sec": 0, "cooldown_sec": 1,
        "zones": [
            {"id": "gate", "points": [[0, 0], [0.4, 0], [0.4, 1], [0, 1]],
             "size_limits": [{"id": "person", "min_size": 0.5, "max_size": 2}]},
            {"id": "drive", "points": [[0.6, 0], [1, 0], [1, 1], [0.6, 1]],
             "size_limits": [{"id": "person", "min_size": 4, "max_size": 10}]}
        ]
    });
    let settings = validate(&config, &ClassList::built_in().unwrap()).unwrap();
    let mut objects = Objects::new();
    let mut activity = Activity::new(&settings);
    let person = |x, w| Detection {
        class: 0,
        id: "person".into(),
        label: "Person".into(),
        score: 0.9,
        rect: [x, 0.2, w, 0.25],
    };
    // 1% at the gate, 5% on the drive: both outside the camera's size
    // limits. A 3% box on the drive passes the camera but cannot enter the area.
    let found = vec![person(0.1, 0.04), person(0.7, 0.2), person(0.6, 0.12)];
    let kept = keep(found, &settings);
    assert_eq!(kept.len(), 3);
    for now in [0, 500] {
        objects.observe(&kept, &settings, now);
        assert!(activity
            .observe(&objects.presence(&settings, now), now, None)
            .is_empty());
    }
    objects.observe(&kept, &settings, 1000);
    let present = objects.presence(&settings, 1000);
    assert_eq!(present.len(), 2);
    assert_eq!(present[0].zones, ["gate"]);
    assert_eq!(present[1].zones, ["drive"]);
    let actions = activity.observe(&present, 1000, None);
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::Start { alert: true, .. }))
            .count(),
        2
    );
    assert_eq!(activity.open_of("person"), 2);
    assert!(actions
        .iter()
        .any(|a| matches!(a, Action::Update { zones, .. } if zones == &["gate"])));
    assert!(actions
        .iter()
        .any(|a| matches!(a, Action::Update { zones, .. } if zones == &["drive"])));
    // The same small box outside the gate is no longer kept.
    let kept = keep(vec![person(0.45, 0.04)], &settings);
    assert!(kept.is_empty());
    objects.observe(&kept, &settings, 2000);
    let actions = activity.observe(&objects.presence(&settings, 2000), 2000, None);
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a, Action::End { .. }))
            .count(),
        2
    );
}

#[test]
fn local_desktop_pictures_prove_locality_and_keep_capture_identity() {
    use nw_analytics_sdk::{
        local::write_descriptor,
        locality::LocalityProbe,
        ring::{PictureIdentity, RawFormat, RawLayout, RingWriter},
    };
    gstreamer::init().unwrap();
    let dir = std::env::temp_dir().join(format!("nw-detect-raw-{}", std::process::id()));
    let (conn, plugin) = UnixStream::pair().unwrap();
    std::thread::spawn(move || server::serve_local(plugin, Options::default()).unwrap());
    conn.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let probe = LocalityProbe::create(&dir).unwrap();
    let challenge = nw_analytics_sdk::identity::challenge().unwrap();
    write_descriptor(&conn, &Frame::Message(Message::request(1, method::HELLO, json!({
        "protocol": 1, "node": {"name": "Test", "version": "0"}, "locality": probe.offer(), "challenge": challenge,
    })).to_value()), &probe.ring.descriptor().unwrap()).unwrap();
    let mut node = Node { conn, next_id: 2 };
    let Message::Response {
        result: Ok(manifest),
        ..
    } = node.read()
    else {
        panic!("manifest");
    };
    assert!(probe.verify(manifest["locality_proof"].as_str()));
    let manifest: nw_analytics_protocol::messages::Manifest =
        serde_json::from_value(manifest).unwrap();
    assert!(nw_analytics_sdk::identity::verify_manifest(
        &manifest, &challenge, ""
    ));
    let auth = nw_analytics_sdk::identity::authenticate(
        &nw_analytics_sdk::identity::SigningKey::from_bytes(&[9; 32]),
        &challenge,
        manifest.identity.as_ref().unwrap(),
        None,
    );
    assert!(node
        .call(method::AUTHENTICATE, serde_json::to_value(auth).unwrap())
        .0
        .is_ok());
    let (accepted, _) = node.call(method::ATTACH, json!({"binding": 3, "camera": {"id": "raw", "name": "Raw"}, "config": {"min_duration_sec":0,"cooldown_sec":0.5,"analysis_fps":5}}));
    assert!(accepted.is_ok());
    let layout = RawLayout {
        width: 416,
        height: 234,
        format: RawFormat::Rgb24,
        color: None,
    };
    let mut ring = RingWriter::create(&dir, layout).unwrap();
    let first = 1u64 << 40;
    ring.write(
        PictureIdentity {
            seq: first,
            time_us: 1_700_000_000_000_000,
            pts_ns: None,
        },
        [&vec![0; 416 * 234 * 3], &[]],
        [416 * 3, 0],
    )
    .unwrap();
    write_descriptor(
        &node.conn,
        &Frame::Message(
            Message::notification(
                method::DECODED_AVAILABLE,
                json!({
                    "binding":3,"layout":layout,"ring":{"ring_id":ring.id(),"bytes":ring.bytes()}
                }),
            )
            .to_value(),
        ),
        &ring.descriptor().unwrap(),
    )
    .unwrap();
    for seq in 1..18 {
        let pixels = vec![(seq * 10) as u8; 416 * 234 * 3];
        ring.write(
            PictureIdentity {
                seq: first + seq,
                time_us: 1_700_000_000_000_000 + seq as i64 * 200_000,
                pts_ns: None,
            },
            [&pixels, &[]],
            [416 * 3, 0],
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(210));
    }
    let (detached, notices) = node.call(method::DETACH, json!({"binding":3,"reason":"test"}));
    assert!(detached.is_ok());
    assert!(
        notices.iter().any(|(m, p)| m == method::STATUS
            && p["bindings"][0]["decoder"]
                .as_str()
                .is_some_and(|decoder| decoder.starts_with("NeuroWatch's pictures")
                    && decoder.contains(" · CPU detection")
                    && decoder.ends_with(" · scaled down on the CPU"))
            && p["bindings"][0]["frames"].as_u64().unwrap_or(0) > 0),
        "shared raw pictures must be analysed: {notices:?}"
    );
    assert!(!notices.iter().any(|(m, _)| m == method::EVENT_START));
    drop(ring);
    drop(probe);
    let _ = std::fs::remove_dir(dir);
}

fn reply(conn: &mut UnixStream) -> Result<Value, nw_analytics_protocol::rpc::RpcError> {
    match read_frame(conn).unwrap() {
        Frame::Message(value) => match Message::from_value(value).unwrap() {
            Message::Response { result, .. } => result,
            other => panic!("unexpected {other:?}"),
        },
        Frame::Media(_) => panic!("plugins never send media"),
    }
}

/// Hello, then `authenticate` with `credential`, as NeuroWatch does: the
/// refusal's code when turned away.
fn authenticate(conn: &mut UnixStream, credential: Option<&str>) -> Result<(), String> {
    let challenge = nw_analytics_sdk::identity::challenge().unwrap();
    let hello =
        json!({"protocol": 1, "node": {"name": "x", "version": "0"}, "challenge": challenge});
    write_frame(
        conn,
        &Frame::Message(Message::request(1, method::HELLO, hello).to_value()),
    )
    .unwrap();
    let manifest: nw_analytics_protocol::messages::Manifest =
        serde_json::from_value(reply(conn).unwrap()).unwrap();
    let auth = nw_analytics_sdk::identity::authenticate(
        &nw_analytics_sdk::identity::SigningKey::from_bytes(&[9; 32]),
        &challenge,
        manifest.identity.as_ref().unwrap(),
        credential.map(str::to_owned),
    );
    let auth = serde_json::to_value(auth).unwrap();
    write_frame(
        conn,
        &Frame::Message(Message::request(2, method::AUTHENTICATE, auth).to_value()),
    )
    .unwrap();
    reply(conn).map(|_| ()).map_err(|error| {
        assert_eq!(error.code, error_code::REJECTED);
        error.data.unwrap()["code"].as_str().unwrap().to_owned()
    })
}

fn ping(conn: &mut UnixStream) -> Result<Value, nw_analytics_protocol::rpc::RpcError> {
    write_frame(
        conn,
        &Frame::Message(Message::request(9, method::PING, Value::Null).to_value()),
    )
    .unwrap();
    reply(conn)
}

/// The connection was closed by the daemon (end of stream).
fn closed(conn: &mut UnixStream) -> bool {
    matches!(read_frame(conn), Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof)
}

struct Codes {
    path: std::path::PathBuf,
    file: nw_detect::access::CodeFile,
}

impl Codes {
    fn new(codes: &[(&str, &str, usize)]) -> Self {
        let mut file = nw_detect::access::CodeFile::new().unwrap();
        file.iterations = nw_detect::access::MIN_ITERATIONS;
        for (name, code, max) in codes {
            file.add(name, code, *max).unwrap();
        }
        let path = std::env::temp_dir().join(format!(
            "nw-detect-daemon-codes-{}.json",
            nw_detect::access::new_code().unwrap()
        ));
        file.write(&path).unwrap();
        Self { path, file }
    }

    fn save(&self) {
        self.file.write(&self.path).unwrap();
    }
}

impl Drop for Codes {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Connect over a real Unix socket (so the daemon can close it), the way
/// `listen` serves one.
fn connect(access: &std::sync::Arc<nw_detect::access::Access>, silence: Duration) -> UnixStream {
    // The daemon loads its model at start; a slow first load must not count
    // as a recorder's silence.
    load_models();
    let (node, plugin) = UnixStream::pair().unwrap();
    let access = std::sync::Arc::clone(access);
    let options = Options {
        silence_limit: silence,
    };
    std::thread::spawn(move || server::serve_local_with_access(plugin, options, access));
    node.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    node
}

#[test]
fn access_codes_admit_nodes_up_to_each_codes_limit() {
    let codes = Codes::new(&[("site-a", "site-a-secret", 2)]);
    let access = std::sync::Arc::new(nw_detect::access::Access::load(&codes.path).unwrap());
    let connect = || connect(&access, Duration::from_secs(15));

    let mut nameless = connect();
    assert_eq!(
        authenticate(&mut nameless, None).unwrap_err(),
        "ACCESS_CODE"
    );
    // Turned away: nothing else is served on that connection.
    write_frame(
        &mut nameless,
        &Frame::Message(
            Message::request(3, method::VALIDATE_CONFIG, json!({"config": {}})).to_value(),
        ),
    )
    .unwrap();
    assert_eq!(reply(&mut nameless).unwrap_err().code, error_code::REJECTED);
    assert_eq!(
        authenticate(&mut connect(), Some("site-b-secret")).unwrap_err(),
        "ACCESS_CODE"
    );

    let mut first = connect();
    authenticate(&mut first, Some("site-a-secret")).unwrap();
    let mut second = connect();
    authenticate(&mut second, Some("site-a-secret")).unwrap();
    assert_eq!(
        authenticate(&mut connect(), Some("site-a-secret")).unwrap_err(),
        "CONNECTION_LIMIT"
    );

    // A recorder that disconnects gives its place back.
    drop(first);
    let deadline = Instant::now() + Duration::from_secs(5);
    while access.holding("site-a") > 1 {
        assert!(Instant::now() < deadline, "the place was never given back");
        std::thread::sleep(Duration::from_millis(10));
    }
    authenticate(&mut connect(), Some("site-a-secret")).unwrap();
}

#[test]
fn a_silent_recorder_is_closed_and_its_place_given_back() {
    let codes = Codes::new(&[("site-a", "site-a-secret", 1)]);
    let access = std::sync::Arc::new(nw_detect::access::Access::load(&codes.path).unwrap());
    let silence = Duration::from_millis(400);

    // Pinging keeps a connection open well past the limit.
    let mut alive = connect(&access, silence);
    authenticate(&mut alive, Some("site-a-secret")).unwrap();
    for _ in 0..8 {
        std::thread::sleep(silence / 4);
        ping(&mut alive).unwrap();
    }
    // Then it goes quiet, as over a lost network: closed, place given back.
    let started = Instant::now();
    assert!(closed(&mut alive));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(access.holding("site-a"), 0);
    authenticate(&mut connect(&access, silence), Some("site-a-secret")).unwrap();
}

#[test]
fn editing_the_code_file_disconnects_recorders_it_no_longer_admits() {
    let mut codes = Codes::new(&[
        ("site-a", "site-a-secret", 2),
        ("site-b", "site-b-secret", 1),
    ]);
    let access = std::sync::Arc::new(nw_detect::access::Access::load(&codes.path).unwrap());
    let connect = || connect(&access, Duration::from_secs(15));
    let mut a1 = connect();
    authenticate(&mut a1, Some("site-a-secret")).unwrap();
    std::thread::sleep(Duration::from_millis(5));
    let mut a2 = connect();
    authenticate(&mut a2, Some("site-a-secret")).unwrap();
    let mut b = connect();
    authenticate(&mut b, Some("site-b-secret")).unwrap();

    codes.file.set_limit("site-a", 1);
    codes.file.remove("site-b");
    codes.save();
    assert!(access.reload());

    assert!(
        closed(&mut a2),
        "the newest connection over the new limit is closed"
    );
    assert!(closed(&mut b), "a removed code's connection is closed");
    ping(&mut a1).unwrap();
    assert_eq!(
        authenticate(&mut connect(), Some("site-b-secret")).unwrap_err(),
        "ACCESS_CODE"
    );
    assert_eq!(
        authenticate(&mut connect(), Some("site-a-secret")).unwrap_err(),
        "CONNECTION_LIMIT"
    );
}
