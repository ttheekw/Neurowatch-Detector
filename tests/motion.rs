#![cfg(unix)]
//! The worker with a real ONNX model and decoded pictures, at two pictures a
//! second in capture time. The small test model reports a box when a bright
//! patch is visible, even for changes too slight for the motion check.
use nw_analytics_protocol::{method, rpc::Message};
use nw_analytics_sdk::ring::{PictureIdentity, RawFormat, RawLayout, RingReader, RingWriter};
use nw_detect::{
    detector,
    engine::{Device, EngineOptions},
    settings::{self, DetectSettings},
    worker::{Input, Sender, Worker},
};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::{atomic::AtomicU64, mpsc, Arc},
    time::{Duration, Instant},
};

const SIDE: usize = 416;

struct Sent(mpsc::Sender<Message>);
impl Sender for Sent {
    fn send(&self, message: Message) {
        let _ = self.0.send(message);
    }
}

struct Camera {
    worker: Worker,
    ring: RingWriter,
    received: mpsc::Receiver<Message>,
    seq: u64,
    dir: PathBuf,
}

impl Camera {
    fn new(config: Value) -> Self {
        gstreamer::init().unwrap();
        let model = detector::install_with(
            Some(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/motion.onnx")),
            None,
            &EngineOptions {
                device: Device::Cpu,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let settings = settings::validate(&config, &model.classes).unwrap();
        let (send, received) = mpsc::channel();
        let worker = Worker::start(
            1,
            "Test".into(),
            settings,
            Arc::new(AtomicU64::new(0)),
            Arc::new(Sent(send)),
        )
        .unwrap();
        let dir = std::env::temp_dir().join(format!(
            "nw-detect-motion-{}",
            nw_detect::access::new_code().unwrap()
        ));
        let ring = RingWriter::create(
            &dir,
            RawLayout {
                width: SIDE as u32,
                height: SIDE as u32,
                format: RawFormat::Rgb24,
                color: None,
            },
        )
        .unwrap();
        worker.offer(Input::Decoded(
            RingReader::open(ring.descriptor().unwrap(), ring.id(), ring.bytes()).unwrap(),
        ));
        Self {
            worker,
            ring,
            received,
            seq: 0,
            dir,
        }
    }

    /// Wait for this picture's own drawing, so none of the input pictures can
    /// be lost to the latest-picture queue, even on a busy test machine.
    fn picture(&mut self, rgb: &[u8]) -> Vec<(String, Value)> {
        self.seq += 1;
        self.ring
            .write(
                PictureIdentity {
                    seq: self.seq,
                    time_us: self.seq as i64 * 500_000,
                    pts_ns: None,
                },
                [rgb, &[]],
                [SIDE * 3, 0],
            )
            .unwrap();
        let mut seen = vec![];
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let Message::Notification { method, params } = self
                .received
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap()
            else {
                continue;
            };
            let done = method == method::OVERLAY
                && params["layer"] == "objects"
                && params["seq"] == self.seq;
            seen.push((method, params));
            if done {
                return seen;
            }
        }
    }

    fn settings(&self, settings: DetectSettings) {
        self.worker.offer(Input::Settings(settings));
        // Wait for the old drawing to be cleared before sending the next
        // picture, so that picture is analysed with the new settings.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let Message::Notification { method, params } = self
                .received
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap()
            else {
                continue;
            };
            if method == method::OVERLAY && params["layer"] == "objects" && params["seq"].is_null()
            {
                return;
            }
        }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.dir);
    }
}

fn patch(x: usize, level: u8) -> Vec<u8> {
    let mut rgb = vec![0; SIDE * SIDE * 3];
    for y in 120..240 {
        let start = (y * SIDE + x) * 3;
        rgb[start..start + 64 * 3].fill(level);
    }
    rgb
}

fn event(seen: &[(String, Value)], method: &str) -> Option<u64> {
    seen.iter()
        .find(|(name, _)| name == method)
        .and_then(|(_, params)| params["event"].as_u64())
}

fn boxed(seen: &[(String, Value)]) -> bool {
    seen.last().unwrap().1["items"][0]["type"] == "box"
}

#[test]
fn motion_and_very_slow_movement_are_reported_and_end_after_the_cooldown() {
    let mut camera = Camera::new(json!({
        "motion_only": true, "min_duration_sec": 0, "cooldown_sec": 3,
        "stationary_after_sec": 0
    }));
    let still = patch(0, 0);
    for _ in 0..8 {
        assert!(!boxed(&camera.picture(&still)));
    }
    // A large change wakes the model at once.
    let first = camera.picture(&patch(120, 200));
    assert!(boxed(&first));
    let started = camera.picture(&patch(128, 200));
    let number = event(&started, method::EVENT_START).expect("the object counts");
    // Still in the picture, even after the motion hold and regular check.
    for _ in 0..10 {
        let seen = camera.picture(&patch(128, 200));
        assert!(boxed(&seen));
        assert_eq!(event(&seen, method::EVENT_END), None);
    }
    // The open event keeps the model running until cooldown completes.
    for _ in 0..5 {
        let seen = camera.picture(&still);
        assert!(!boxed(&seen));
        assert_eq!(event(&seen, method::EVENT_END), None);
    }
    assert_eq!(
        event(&camera.picture(&still), method::EVENT_END),
        Some(number)
    );

    for _ in 0..8 {
        assert!(!boxed(&camera.picture(&still)));
    }
    // A low-contrast object moves just one pixel per picture. Its blocks
    // never change enough to trigger motion, so the regular checks must find
    // it, then it must be followed on every picture.
    let mut started = None;
    for step in 0..20 {
        let seen = camera.picture(&patch(160 + step, 8));
        if let Some(number) = event(&seen, method::EVENT_START) {
            assert!(started.is_none(), "one event for the same slow object");
            started = Some(number);
            assert!(step <= 4, "the object was found by the next regular check");
        }
        if started.is_some() {
            assert!(boxed(&seen));
            assert_eq!(event(&seen, method::EVENT_END), None);
        }
    }
    let slow = started.expect("even very slow movement is reported");
    assert_ne!(slow, number);
    for _ in 0..5 {
        let seen = camera.picture(&still);
        assert!(!boxed(&seen));
        assert_eq!(event(&seen, method::EVENT_END), None);
    }
    assert_eq!(
        event(&camera.picture(&still), method::EVENT_END),
        Some(slow)
    );
}

#[test]
fn stationary_objects_keep_their_drawings_and_end_their_events() {
    let mut camera = Camera::new(json!({
        "motion_only": true, "min_duration_sec": 0, "cooldown_sec": 1,
        "stationary_after_sec": 2
    }));
    let still = patch(0, 0);
    let person = patch(128, 200);
    for _ in 0..8 {
        camera.picture(&still);
    }
    assert!(boxed(&camera.picture(&person)));
    let number = event(&camera.picture(&person), method::EVENT_START).unwrap();
    for _ in 0..3 {
        let seen = camera.picture(&person);
        assert!(boxed(&seen));
        assert_eq!(event(&seen, method::EVENT_END), None);
    }
    let ended = camera.picture(&person);
    assert_eq!(event(&ended, method::EVENT_END), Some(number));
    assert!(boxed(&ended));
    for _ in 0..6 {
        let seen = camera.picture(&person);
        assert!(boxed(&seen));
        assert_eq!(event(&seen, method::EVENT_START), None);
        assert!(seen.last().unwrap().1["items"][0]["label"]
            .as_str()
            .unwrap()
            .contains("still"));
    }
    // Saving settings starts a fresh detector, including its motion reference.
    let settings = settings::validate(
        &json!({"motion_only": true, "min_duration_sec": 0}),
        &detector::shared_classes(),
    )
    .unwrap();
    camera.settings(settings);
    assert!(boxed(&camera.picture(&person)));
    assert!(event(&camera.picture(&person), method::EVENT_START).is_some());
}
