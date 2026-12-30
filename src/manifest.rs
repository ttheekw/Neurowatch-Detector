//! What this plugin tells NeuroWatch about itself.
use crate::classes::{ClassList, CONFIDENCE_RANGE};
use crate::engine::Device;
use crate::settings::{CONFIRM_RANGE, SURE_RANGE};
use nw_analytics_protocol::{
    messages::{
        Codec, EventKindInfo, Manifest, MediaRequest, OverlayLayer, StreamChoice, VideoRequest,
    },
    PROTOCOL_VERSION,
};
use serde_json::json;

pub const PLUGIN_ID: &str = "nw.detect";
/// A box around each object reported.
pub const OBJECTS: &str = "objects";
/// The watched and ignored zones.
pub const ZONES: &str = "zones";

/// The manifest of the process's model.
pub fn manifest() -> Manifest {
    manifest_for(&crate::detector::shared_classes())
}

/// The manifest of a plugin running a model with these classes.
pub fn manifest_for(classes: &ClassList) -> Manifest {
    Manifest {
        id: PLUGIN_ID.into(),
        name: "NeuroWatch Detect".into(),
        vendor: "NeuroWatch".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        protocol: PROTOCOL_VERSION,
        ping: true,
        locality_proof: None,
        identity: None,
        web_ui: None,
        permissions: vec![
            "video".into(),
            "events".into(),
            "overlays".into(),
            "decoded_frames".into(),
        ],
        media: MediaRequest {
            decoded: Some(nw_analytics_protocol::decoded::DecodedRequest {
                formats: vec![
                    nw_analytics_protocol::decoded::RawFormat::Rgb24,
                    nw_analytics_protocol::decoded::RawFormat::Nv12,
                ],
                max_fps: 10,
                min_width: 416,
                min_height: 234,
            }),
            video: VideoRequest {
                // The model looks at 416×416: the sub stream is enough.
                stream: StreamChoice::Sub,
                codecs: vec![Codec::H264, Codec::H265],
                keyframes_only: false,
                delivery: nw_analytics_protocol::messages::DeliveryMode::Latest,
                max_buffer_ms: 1000,
            },
        },
        config_schema: Some(config_schema(classes)),
        event_kinds: classes
            .iter()
            .map(|class| EventKindInfo {
                id: class.id.to_string(),
                label: class.label.to_string(),
            })
            .collect(),
        overlay_layers: vec![
            OverlayLayer {
                id: OBJECTS.into(),
                label: "Object boxes".into(),
                default_on: true,
            },
            OverlayLayer {
                id: ZONES.into(),
                label: "Watched and ignored areas".into(),
                default_on: false,
            },
        ],
    }
}

/// A device's name in the form; Automatic names what the plugin was told to
/// use when it was started, if anything.
fn device_label(device: Device, started_on: Device) -> String {
    match (device, started_on) {
        (Device::Auto, Device::Auto) => device.label().into(),
        (Device::Auto, started_on) => format!("{} ({})", device.label(), started_on.shown()),
        _ => device.label().into(),
    }
}

/// `usable`: what the form offers.
fn device_description(usable: &[Device]) -> String {
    let mut text = String::from("What runs the detection model for this camera.");
    if usable.len() > 2 {
        text.push_str(
            " A graphics card is usually faster and leaves the processor free. If the one chosen \
             can't be used, the processor does it and the status says so.",
        );
    } else {
        text.push_str(" On this computer that is the processor.");
    }
    text
}

/// The models of `x-nw-models`. An added model's classes begin with `prefix`.
fn models_offered() -> Vec<serde_json::Value> {
    crate::detector::models()
        .into_iter()
        .map(|model| {
            let prefix = if model.id.is_empty() {
                String::new()
            } else {
                format!("{}{}", model.id, crate::models::SEPARATOR)
            };
            json!({"id": model.id, "name": model.name, "prefix": prefix, "state": model.state,
                   "kinds": model.kinds, "start": model.start, "error": model.error})
        })
        .collect()
}

/// JSON Schema of a binding's settings (`crate::settings::DetectSettings`).
fn config_schema(classes: &ClassList) -> serde_json::Value {
    let point = json!({"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                       "minItems": 2, "maxItems": 2});
    let decoder_values: Vec<&str> = crate::decoding::choices().iter().map(|c| c.0).collect();
    let decoder_labels: serde_json::Map<String, serde_json::Value> = crate::decoding::choices()
        .iter()
        .map(|(value, label)| ((*value).to_owned(), json!(label)))
        .collect();
    let ids: Vec<&str> = classes.iter().map(|class| &*class.id).collect();
    let labels: serde_json::Map<String, serde_json::Value> = classes
        .iter()
        .map(|class| (class.id.to_string(), json!(&*class.label)))
        .collect();
    let starts: serde_json::Map<String, serde_json::Value> = classes
        .iter()
        .map(|class| (class.id.to_string(), json!(class.confidence)))
        .collect();
    let defaults = crate::settings::DetectSettings::default_classes(classes);
    let alert_defaults: Vec<String> = crate::settings::DetectSettings::default()
        .alert_classes
        .into_iter()
        .filter(|id| classes.find(id).is_some())
        .collect();
    let class_list = json!({"type": "array", "uniqueItems": true,
                            "items": {"enum": ids, "x-nw-labels": labels}});
    let include = json!(["include"]);
    let (started_on, usable) = crate::detector::started_with();
    let devices: Vec<&str> = usable.iter().map(|device| device.id()).collect();
    let device_labels: serde_json::Map<String, serde_json::Value> = usable
        .iter()
        .map(|&device| {
            (
                device.id().to_owned(),
                json!(device_label(device, started_on)),
            )
        })
        .collect();
    let mut schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        // The order the settings form shows them in (JSON objects lose theirs).
        // What to detect and where come first; `x-nw-section` folds the rest away.
        "x-nw-order": ["classes", "alert_classes", "zones", "min_duration_sec", "cooldown_sec",
                       "stationary_after_sec", "sure_at", "analysis_fps", "min_fps", "low_cpu", "motion_only", "device", "threads", "decoder"],
        "properties": {
            "classes": {
                "type": "array", "x-nw-widget": "nw:classes", "uniqueItems": true,
                "maxItems": classes.len().max(1),
                "title": "What to detect",
                "description": "Choose what to look for. Every kind is recorded and listed; those with Alert on can also notify you.",
                // The list below is shown as a switch on each kind's row.
                "x-nw-alerts": "alert_classes",
                // Whose classes these are: the form asks for the models first
                // when there is more than one.
                "x-nw-models": models_offered(),
                // The desktop app may add models, on this computer.
                "x-nw-add-models": crate::detector::followed(),
                // Only what a new camera chooses: every other per-class rule
                // takes its own field's default.
                "default": defaults
                    .iter()
                    .map(|c| json!({"id": c.id, "confidence": c.confidence}))
                    .collect::<Vec<_>>(),
                "items": {
                    "type": "object", "required": ["id"],
                    "x-nw-order": ["confidence", "confirm", "min_size", "max_size", "min_ratio", "max_ratio"],
                    "properties": {
                        "id": {"enum": ids, "x-nw-labels": labels},
                        "confidence": {
                            "type": "integer", "minimum": 10, "maximum": 95,
                            "default": crate::classes::DEFAULT_CONFIDENCE,
                            "title": "Confidence (%)",
                            "description": "How sure the detector must be of one sighting. Lower finds more and makes more mistakes.",
                            "x-nw-ends": ["Finds more", "Fewer mistakes"],
                            "x-nw-defaults": starts
                        },
                        "confirm": {
                            "type": "integer", "minimum": 0, "maximum": CONFIRM_RANGE.end(),
                            "default": 0, "x-nw-zero": "Automatic",
                            "title": "Confirmed at (%)", "x-nw-advanced": true,
                            "description": "How sure it must be over several sightings before an event starts, so one lucky sighting cannot start one. Automatic (0) follows Confidence: 70 at 50 or more, 42 at 30, 28 at 20. Or set 10 to 99 yourself; raise it if you get false events."
                        },
                        "min_size": {
                            "type": "number", "minimum": 0, "maximum": 100, "default": 0,
                            "title": "Smallest (% of picture)", "x-nw-advanced": true,
                            "description": "Boxes smaller than this share of the picture are ignored, such as a 'person' that is really a distant sign. 0: no limit."
                        },
                        "max_size": {
                            "type": "number", "minimum": 0, "maximum": 100, "default": 100,
                            "title": "Largest (% of picture)", "x-nw-advanced": true,
                            "description": "Boxes larger than this share of the picture are ignored, such as a 'person' the size of a car. 100: no limit."
                        },
                        "min_ratio": {
                            "type": "number", "minimum": 0, "maximum": 20, "default": 0,
                            "title": "Narrowest (width ÷ height)", "x-nw-advanced": true,
                            "description": "The box's width divided by its height: 1 is square, 0.5 tall and narrow (a standing person). Narrower boxes are ignored. 0: no limit."
                        },
                        "max_ratio": {
                            "type": "number", "minimum": 0, "maximum": 20, "default": 20,
                            "title": "Widest (width ÷ height)", "x-nw-advanced": true,
                            "description": "The box's width divided by its height: 2 is wide and flat (a car from the side). Wider boxes are ignored. 20: no limit."
                        }
                    }
                }
            },
            "min_duration_sec": {"type": "number", "minimum": 0, "maximum": 60, "default": 1,
                                 "title": "Minimum duration (seconds)", "x-nw-section": "Event timing",
                                 "description": "An object counting for less than this is not reported."},
            "cooldown_sec": {"type": "number", "minimum": 0, "maximum": 600, "default": 10,
                             "title": "Ends after (seconds)", "x-nw-section": "Event timing",
                             "description": "An object's event ends once it has not counted for this long (it left, stopped or went out of the areas)."},
            "alert_classes": {
                "type": "array", "uniqueItems": true, "default": alert_defaults,
                "items": {"enum": ids, "x-nw-labels": labels},
                "title": "Alerts for",
                "description": "Events of these kinds are alerts and can send notifications. The others are detections: recorded and listed, never sending alerts. Watched areas can also require an object to have been in them for an alert."
            },
            "stationary_after_sec": {
                "type": "number", "minimum": 0, "maximum": 600, "default": 10,
                "title": "Stationary after (seconds)", "x-nw-section": "Event timing",
                "description": "Something that has not moved for this long, such as a parked car, stops counting until it moves again. A person loitering in a watched area keeps counting. 0: everything always counts."
            },
            "sure_at": {
                "type": "integer", "minimum": 0, "maximum": SURE_RANGE.end(), "default": 0,
                "title": "One sighting is enough at (%)", "x-nw-section": "Event timing",
                "description": "For a slow model that may see a passing car only once: a single sighting this sure starts an event at once, without waiting for the minimum duration or an area's pictures in a row. 50 to 99, for example 85; lower gives more false events. 0: never, an event needs at least two sightings."
            },
            "analysis_fps": {"type": "integer", "minimum": 1, "maximum": 10, "default": 2,
                             "title": "Pictures analysed per second", "x-nw-section": "Speed and hardware",
                             "description": "More catches quick visits and uses more processing. Two is enough for people walking past."},
            "min_fps": {"type": "number", "minimum": 0, "maximum": 10, "default": 1,
                        "title": "Warn below (pictures per second)", "x-nw-section": "Speed and hardware",
                        "description": "The camera is shown as slow while fewer pictures than this are analysed, averaged over half a minute. 0.5 is one picture every two seconds; 0 never warns. Not used with keyframes only."},
            "low_cpu": {"type": "boolean", "default": false, "title": "Keyframes only (low CPU)", "x-nw-section": "Speed and hardware",
                        "description": "Looks at about one picture every one or two seconds. Uses far less processing, and can miss quick visits."},
            "motion_only": {"type": "boolean", "default": false, "title": "Detect when there is motion", "x-nw-section": "Speed and hardware",
                            "description": "Saves processing when the picture is still. Also looks for objects every two seconds to catch slow movement, and keeps looking while following an object or while its event is ending."},
            "device": {
                "enum": devices, "default": "auto", "x-nw-labels": device_labels,
                "title": "Run detection on", "x-nw-section": "Speed and hardware",
                "description": device_description(&usable)
            },
            "threads": {
                "type": "integer", "minimum": 0, "maximum": crate::detector::cores(), "default": 0,
                "title": "Processor threads", "x-nw-section": "Speed and hardware",
                "description": "How many processor threads look at one picture while detection runs on the CPU. 0: as the plugin was started, normally one. More can help a larger model; the built-in one gains little."
            },
            "decoder": {
                "enum": decoder_values, "default": "auto", "x-nw-labels": decoder_labels,
                "x-nw-widget": "nw:decoder",
                "title": "Video decoder", "x-nw-section": "Speed and hardware",
                "description": "What decodes this camera's video. Automatic and hardware decoders leave more of the processor free; a choice that cannot be used here falls back to the CPU, and the status says so."
            },
            "zones": {
                "type": "array", "maxItems": 32, "x-nw-widget": "nw:zones",
                "title": "Watched areas",
                "description": "Draw where things count, or where to ignore them. An object is where it touches the ground: the middle of its box's bottom edge.",
                "items": {
                    "type": "object", "required": ["id", "points"],
                    "x-nw-order": ["classes", "size_limits", "loiter_sec", "frames", "events", "alerts",
                                   "min_speed_kmh", "sides_m"],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "name": {"type": "string"},
                        "kind": {"enum": ["include", "exclude"], "default": "include"},
                        "points": {"type": "array", "items": point, "minItems": 3, "maxItems": 64},
                        "classes": {
                            "type": "array", "uniqueItems": true, "default": [],
                            "items": class_list["items"].clone(),
                            "title": "Applies to",
                            "description": "None chosen: every kind you detect."
                        },
                        "size_limits": {
                            "type": "array", "uniqueItems": true, "default": [],
                            "x-nw-zone-kinds": include,
                            "title": "Confidence and size here",
                            "description": "How sure the detector must be of a kind in this area, and the smallest and largest boxes that count. Added kinds use these sizes instead of the camera's; kinds you do not add keep the camera's limits from What to detect.",
                            "items": {
                                "type": "object", "required": ["id"],
                                "x-nw-order": ["confidence", "confirm", "min_size", "max_size"],
                                "properties": {
                                    "id": {"enum": ids, "x-nw-labels": labels},
                                    "confidence": {
                                        "type": "integer", "minimum": 0, "maximum": CONFIDENCE_RANGE.end(), "default": 0,
                                        "x-nw-zero": "As the camera",
                                        "title": "Confidence (%)",
                                        "description": "Sightings scored below this do not count in this area. Lower than the camera's finds more here; higher makes fewer mistakes here. 10 to 95, or 0 for the camera's."
                                    },
                                    "confirm": {
                                        "type": "integer", "minimum": 0, "maximum": CONFIRM_RANGE.end(), "default": 0,
                                        "x-nw-zero": "As the camera",
                                        "title": "Confirmed at (%)",
                                        "description": "An object counts in this area once its typical score over its last pictures reaches this. 10 to 99, or 0 for the camera's."
                                    },
                                    "min_size": {
                                        "type": "number", "minimum": 0, "maximum": 100, "default": 0,
                                        "title": "Smallest (% of picture)",
                                        "description": "Boxes smaller than this share of the picture do not count in this area. 0: no limit."
                                    },
                                    "max_size": {
                                        "type": "number", "minimum": 0, "maximum": 100, "default": 100,
                                        "title": "Largest (% of picture)",
                                        "description": "Boxes larger than this share of the picture do not count in this area. 100: no limit."
                                    }
                                }
                            }
                        },
                        "frames": {
                            "type": "integer", "minimum": 1, "maximum": 30, "default": 3,
                            "x-nw-zone-kinds": include,
                            "title": "Pictures in a row",
                            "description": "An object is in the area once it has stood in it on this many analysed pictures in a row, so a box that jitters over the edge does not count."
                        },
                        "loiter_sec": {
                            "type": "number", "minimum": 0, "maximum": 3600, "default": 0,
                            "x-nw-zone-kinds": include,
                            "title": "Time in the area (seconds)",
                            "description": "Count something only once it has stayed in the area this long, such as someone loitering. 0: at once."
                        },
                        "min_speed_kmh": {
                            "type": "number", "minimum": 0, "maximum": 300, "default": 0,
                            "x-nw-zone-kinds": include,
                            "title": "Minimum speed (km/h)", "x-nw-advanced": true,
                            "description": "Only an object moving at least this fast counts in the area. An estimate, measured from how far the object's foot moves across a 4-corner area on the ground, so it needs the side lengths below; without them this is ignored. 0: any speed."
                        },
                        "sides_m": {
                            "type": "array", "minItems": 4, "maxItems": 4, "default": [0, 0, 0, 0],
                            "items": {"type": "number", "minimum": 0, "maximum": 10000},
                            "x-nw-zone-kinds": include,
                            "title": "Side lengths (metres)", "x-nw-advanced": true,
                            "description": "For a 4-corner area drawn on the ground: the real length of each side, in the order the corners were drawn (first to second corner, second to third, and so on). Used to measure speed."
                        },
                        "events": {
                            "type": "boolean", "default": true, "x-nw-zone-kinds": include,
                            "title": "Only record events from here",
                            "description": "Something must have been in this area (or another with this on) to become an event."
                        },
                        "alerts": {
                            "type": "boolean", "default": true, "x-nw-zone-kinds": include,
                            "title": "Only alert from here",
                            "description": "Something must have been in this area (or another with this on) to send an alert."
                        }
                    }
                }
            }
        }
    });
    crate::schedule::describe(&mut schema);
    schema
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_event_rules_are_settings_with_their_meaning_in_the_form() {
        let classes = crate::classes::ClassList::built_in().unwrap();
        let schema = config_schema(&classes);
        let props = &schema["properties"];
        let per_class = &props["classes"]["items"]["properties"];
        for key in ["confirm", "min_size", "max_size", "min_ratio", "max_ratio"] {
            assert!(
                per_class[key]["description"]
                    .as_str()
                    .is_some_and(|d| d.len() > 20),
                "{key}"
            );
        }
        assert_eq!(per_class["confirm"]["default"], 0);
        assert_eq!(per_class["confirm"]["x-nw-zero"], "Automatic");
        let per_area = &props["zones"]["items"]["properties"];
        assert!(per_area["classes"].get("x-nw-zone-kinds").is_none());
        assert_eq!(per_area["classes"]["default"], json!([]));
        assert_eq!(per_area["classes"]["title"], "Applies to");
        assert!(per_area["classes"]["items"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("car")));
        assert!(per_area["classes"]["description"]
            .as_str()
            .is_some_and(|d| d.len() > 20));
        for key in [
            "size_limits",
            "frames",
            "loiter_sec",
            "min_speed_kmh",
            "sides_m",
            "events",
            "alerts",
        ] {
            assert_eq!(
                per_area[key]["x-nw-zone-kinds"],
                serde_json::json!(["include"]),
                "{key}"
            );
            assert!(
                per_area[key]["description"]
                    .as_str()
                    .is_some_and(|d| d.len() > 20),
                "{key}"
            );
        }
        assert_eq!(per_area["frames"]["default"], 3);
        assert_eq!(
            (
                per_area["sides_m"]["minItems"].clone(),
                per_area["sides_m"]["maxItems"].clone()
            ),
            (serde_json::json!(4), serde_json::json!(4))
        );
        assert_eq!(
            props["alert_classes"]["default"],
            serde_json::json!(["person", "car"])
        );
        assert_eq!(props["stationary_after_sec"]["default"], 10);
        assert_eq!(props["sure_at"]["default"], 0, "off unless chosen");
        // The form's defaults are what a binding gets when it leaves them out.
        let settings = crate::settings::validate(&serde_json::json!({}), &classes).unwrap();
        assert_eq!(settings.classes[0].confirm_at(), 70);
        assert_eq!(settings.sure_at, 0);
        assert_eq!(settings.alert_classes, ["person", "car"]);
    }

    #[test]
    fn an_areas_box_sizes_use_the_models_classes_and_the_same_limits_as_the_camera() {
        let list =
            ClassList::parse(r#"{"name": "T", "classes": [{"id": "ball", "label": "Ball"}]}"#)
                .unwrap();
        let schema = config_schema(&list);
        let camera = &schema["properties"]["classes"]["items"]["properties"];
        let area = &schema["properties"]["zones"]["items"];
        assert!(area["x-nw-order"]
            .as_array()
            .unwrap()
            .contains(&json!("size_limits")));
        let limits = &area["properties"]["size_limits"];
        assert_eq!(limits["type"], "array");
        assert_eq!(limits["uniqueItems"], true);
        assert_eq!(limits["default"], json!([]));
        let item = &limits["items"];
        assert_eq!(item["type"], "object");
        assert_eq!(item["required"], json!(["id"]));
        assert_eq!(
            item["x-nw-order"],
            json!(["confidence", "confirm", "min_size", "max_size"])
        );
        // How sure: the camera's unless set, up to what the camera allows.
        for key in ["confidence", "confirm"] {
            assert_eq!(item["properties"][key]["default"], 0, "{key}");
            assert_eq!(item["properties"][key]["minimum"], 0, "{key}");
            assert_eq!(item["properties"][key]["x-nw-zero"], "As the camera");
            assert_eq!(
                item["properties"][key]["maximum"], camera[key]["maximum"],
                "{key}"
            );
        }
        let properties = &item["properties"];
        assert_eq!(properties["id"], camera["id"]);
        assert_eq!(properties["id"]["enum"], json!(["ball"]));
        assert_eq!(properties["id"]["x-nw-labels"]["ball"], "Ball");
        for size in ["min_size", "max_size"] {
            for key in ["type", "minimum", "maximum", "default", "title"] {
                assert_eq!(properties[size][key], camera[size][key], "{size}.{key}");
            }
            assert!(properties[size]["description"].is_string());
        }
    }

    #[test]
    fn where_detection_runs_is_in_the_form_with_what_this_system_offers() {
        let schema = config_schema(&crate::classes::ClassList::built_in().unwrap());
        let device = &schema["properties"]["device"];
        let (_, usable) = crate::detector::started_with();
        let usable: Vec<&str> = usable.iter().map(|device| device.id()).collect();
        assert_eq!(device["enum"], json!(usable));
        assert!(usable.starts_with(&["auto", "cpu"]));
        assert_eq!(device["default"], "auto");
        assert_eq!(device["x-nw-labels"]["cpu"], "CPU");
        for id in usable {
            assert!(device["x-nw-labels"][id].is_string(), "{id}");
        }
        let threads = &schema["properties"]["threads"];
        assert_eq!(
            (&threads["minimum"], &threads["default"]),
            (&json!(0), &json!(0))
        );
        assert!(threads["maximum"]
            .as_u64()
            .is_some_and(|n| (1..=64).contains(&n)));
        // Every setting has its place in the form.
        let order = schema["x-nw-order"].as_array().unwrap();
        for key in schema["properties"].as_object().unwrap().keys() {
            assert!(order.contains(&json!(key)), "{key}");
        }
        assert_eq!(device_label(Device::Auto, Device::Cuda), "Automatic (CUDA)");
        assert_eq!(device_label(Device::Cpu, Device::Cuda), "CPU");
        let without = device_description(&[Device::Auto, Device::Cpu]);
        assert!(without.contains("that is the processor"), "{without}");
        let with = device_description(&[Device::Auto, Device::Cpu, Device::DirectMl]);
        assert!(with.contains("graphics card"), "{with}");
        for text in [without, with] {
            assert!(!text.contains("ONNX") && !text.contains("driver"), "{text}");
        }
    }

    /// Documents CURRENT behaviour, not a decided one: Detector asks for a
    /// minimum picture size (416x234), so NeuroWatch may move it to another
    /// of the camera's desktop streams (e.g. the main stream) when its own
    /// stalls. Motion asks for 0x0 and never moves (its manifest test). Changing
    /// Detector's request is a product decision, pending: when it is taken,
    /// change this test with it.
    #[test]
    fn detector_currently_permits_a_larger_desktop_stream_by_its_minimum_size() {
        let decoded = manifest()
            .media
            .decoded
            .expect("uses NeuroWatch's pictures");
        assert_eq!((decoded.min_width, decoded.min_height), (416, 234));
        assert_eq!(manifest().media.video.stream, StreamChoice::Sub);
    }

    #[test]
    fn every_class_is_an_event_and_a_choice() {
        let manifest = manifest();
        assert_eq!(manifest.event_kinds.len(), 80);
        assert_eq!(manifest.event_kinds[0].id, "person");
        assert_eq!(manifest.event_kinds[9].id, "traffic_light");
        assert_eq!(manifest.event_kinds[9].label, "Traffic light");
        let schema = manifest.config_schema.unwrap();
        let classes = &schema["properties"]["classes"];
        assert_eq!(classes["x-nw-widget"], "nw:classes");
        assert_eq!(
            classes["items"]["properties"]["id"]["enum"][79],
            "toothbrush"
        );
        assert_eq!(
            classes["items"]["properties"]["id"]["x-nw-labels"]["fire_hydrant"],
            "Fire hydrant"
        );
        assert_eq!(
            classes["default"],
            json!([{"id": "person", "confidence": 50}, {"id": "car", "confidence": 50}])
        );
        assert_eq!(
            classes["items"]["properties"]["confidence"]["x-nw-defaults"]["dog"],
            50
        );
        assert!(schema["properties"].get("objects").is_none());
        assert!(schema["properties"].get("confidence").is_none());
        // Defaults in the form are the defaults the plugin uses.
        let defaults = crate::settings::DetectSettings::default();
        assert_eq!(
            schema["properties"]["analysis_fps"]["default"],
            json!(defaults.analysis_fps)
        );
        let motion = &schema["properties"]["motion_only"];
        assert_eq!(motion["type"], "boolean");
        assert_eq!(motion["default"], json!(defaults.motion_only));
        assert_eq!(motion["default"], false);
        assert_eq!(motion["title"], "Detect when there is motion");
    }

    #[test]
    fn another_models_classes_are_what_is_offered() {
        let list = ClassList::parse(
            r#"{"name": "T", "classes": [{"id": "ball", "label": "Ball", "default": true, "confidence": 30}]}"#,
        )
        .unwrap();
        let manifest = manifest_for(&list);
        assert_eq!(manifest.event_kinds.len(), 1);
        let schema = manifest.config_schema.unwrap();
        assert_eq!(
            schema["properties"]["classes"]["default"],
            json!([{"id": "ball", "confidence": 30}])
        );
    }
}
