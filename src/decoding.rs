//! Which decoder a camera's video goes through: a setting per camera, with the
//! same choices as NeuroWatch's own Settings → Video Wall.
//!
//! The decoder is named outright rather than left to `decodebin`, so the choice
//! is the one used and the status can say so. A choice that cannot be used never
//! stops object detection: the camera falls back, ends on the CPU, and reports why.
use nw_analytics_protocol::messages::Codec;
use serde::{Deserialize, Serialize};

/// `decoder` in a binding's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecoderChoice {
    /// The first hardware decoder that works here, else the CPU.
    #[default]
    Auto,
    Vaapi,
    Nvdec,
    Qsv,
    V4l2,
    D3d11,
    D3d12,
    Software,
}

/// What the settings form offers on this system, with the names it shows.
pub fn choices() -> &'static [(&'static str, &'static str)] {
    if cfg!(windows) {
        &[
            ("auto", "Automatic"),
            ("nvdec", "NVIDIA NVDEC"),
            ("d3d11", "Direct3D 11"),
            ("d3d12", "Direct3D 12"),
            ("qsv", "Intel Quick Sync"),
            ("software", "CPU (software)"),
        ]
    } else {
        &[
            ("auto", "Automatic"),
            ("vaapi", "VA-API (Intel, AMD)"),
            ("nvdec", "NVIDIA NVDEC"),
            ("qsv", "Intel Quick Sync"),
            ("v4l2", "V4L2 (ARM boards)"),
            ("software", "CPU (software)"),
        ]
    }
}

/// What the status shows for the decoder in use: its name in the settings
/// form ("VA-API (Intel, AMD)", "CPU (software)"), not a GStreamer element,
/// and why it is not the one chosen, if it is not.
pub fn status_text(element: &str, note: Option<&str>) -> String {
    let shown: &str = DecoderChoice::of_element(element).map_or(element, |choice| choice.shown());
    match note {
        Some(note) => format!(
            "{shown}: {}",
            note.strip_prefix("on the CPU: ").unwrap_or(note)
        ),
        None => shown.to_owned(),
    }
}

/// `Automatic`'s order, as NeuroWatch's own.
const AUTO: [DecoderChoice; 4] = [
    DecoderChoice::Vaapi,
    DecoderChoice::Nvdec,
    DecoderChoice::D3d11,
    DecoderChoice::V4l2,
];

impl DecoderChoice {
    const ALL: [Self; 8] = [
        Self::Auto,
        Self::Vaapi,
        Self::Nvdec,
        Self::Qsv,
        Self::V4l2,
        Self::D3d11,
        Self::D3d12,
        Self::Software,
    ];

    /// The choice a decoder element belongs to.
    pub fn of_element(element: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|choice| {
            [Codec::H264, Codec::H265]
                .into_iter()
                .any(|codec| choice.elements(codec).contains(&element))
        })
    }

    /// Its name in the settings form ([`choices`]).
    pub fn shown(self) -> &'static str {
        match self {
            Self::Auto => "Automatic",
            Self::Vaapi => "VA-API (Intel, AMD)",
            Self::Nvdec => "NVIDIA NVDEC",
            Self::Qsv => "Intel Quick Sync",
            Self::V4l2 => "V4L2 (ARM boards)",
            Self::D3d11 => "Direct3D 11",
            Self::D3d12 => "Direct3D 12",
            Self::Software => "CPU (software)",
        }
    }

    /// The name people know it by.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Automatic",
            Self::Vaapi => "VA-API",
            Self::Nvdec => "NVDEC",
            Self::Qsv => "Quick Sync",
            Self::V4l2 => "V4L2",
            Self::D3d11 => "Direct3D 11",
            Self::D3d12 => "Direct3D 12",
            Self::Software => "CPU",
        }
    }

    /// Its elements for a codec, preferred first. Modern VA and QSV come before
    /// their legacy plugins, whose GPU memory the rest may not accept.
    fn elements(self, codec: Codec) -> &'static [&'static str] {
        let h264 = matches!(codec, Codec::H264);
        match (self, h264) {
            (Self::Auto, _) => &[],
            (Self::Vaapi, true) => &["vah264dec", "vaapih264dec"],
            (Self::Vaapi, false) => &["vah265dec", "vaapih265dec"],
            (Self::Nvdec, true) => &["nvh264dec"],
            (Self::Nvdec, false) => &["nvh265dec"],
            (Self::Qsv, true) => &["qsvh264dec", "msdkh264dec"],
            (Self::Qsv, false) => &["qsvh265dec", "msdkh265dec"],
            (Self::V4l2, true) => &["v4l2slh264dec", "v4l2h264dec"],
            (Self::V4l2, false) => &["v4l2slh265dec", "v4l2h265dec"],
            (Self::D3d11, true) => &["d3d11h264dec"],
            (Self::D3d11, false) => &["d3d11h265dec"],
            (Self::D3d12, true) => &["d3d12h264dec"],
            (Self::D3d12, false) => &["d3d12h265dec"],
            (Self::Software, true) => &["avdec_h264"],
            (Self::Software, false) => &["avdec_h265"],
        }
    }
}

/// The decoder to use, and what to tell the user if it is not the one chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pick {
    pub element: &'static str,
    /// Hardware that may turn out not to work; the CPU is the last resort.
    pub hardware: bool,
    pub note: Option<String>,
}

/// Choose from `choice`, skipping `failed` elements (they have let this camera
/// down) and any family this GStreamer must not use. `installed`: can GStreamer
/// create this element here. None: not even the CPU's is here.
pub fn pick(
    choice: DecoderChoice,
    codec: Codec,
    failed: &[&'static str],
    va_blocked: Option<&str>,
    installed: &dyn Fn(&str) -> bool,
) -> Option<Pick> {
    let families: &[DecoderChoice] = match choice {
        DecoderChoice::Auto => &AUTO,
        DecoderChoice::Software => &[],
        DecoderChoice::Vaapi => &[DecoderChoice::Vaapi],
        DecoderChoice::Nvdec => &[DecoderChoice::Nvdec],
        DecoderChoice::Qsv => &[DecoderChoice::Qsv],
        DecoderChoice::V4l2 => &[DecoderChoice::V4l2],
        DecoderChoice::D3d11 => &[DecoderChoice::D3d11],
        DecoderChoice::D3d12 => &[DecoderChoice::D3d12],
    };
    for family in families {
        if *family == DecoderChoice::Vaapi && va_blocked.is_some() {
            continue;
        }
        let usable = family
            .elements(codec)
            .iter()
            .find(|element| !failed.contains(element) && installed(element));
        if let Some(element) = usable {
            return Some(Pick {
                element,
                hardware: true,
                note: None,
            });
        }
    }
    let element = DecoderChoice::Software
        .elements(codec)
        .iter()
        .find(|element| installed(element))?;
    // Automatic and CPU got what they asked for: nothing was refused.
    let note = match choice {
        DecoderChoice::Auto | DecoderChoice::Software => None,
        chosen => Some(if chosen == DecoderChoice::Vaapi && va_blocked.is_some() {
            format!(
                "on the CPU: {}",
                va_blocked.unwrap_or("VA-API cannot be used")
            )
        } else if chosen.elements(codec).iter().any(|e| failed.contains(e)) {
            format!("on the CPU: {} could not decode this video", chosen.label())
        } else {
            format!("on the CPU: {} is not available here", chosen.label())
        }),
    };
    Some(Pick {
        element,
        hardware: false,
        note,
    })
}

/// This board's name as Linux gives it on ARM boards (`Raspberry Pi 5 Model B
/// Rev 1.0`); None elsewhere.
pub fn board() -> Option<&'static str> {
    static BOARD: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BOARD
        .get_or_init(|| {
            let name = std::fs::read_to_string("/proc/device-tree/model").ok()?;
            let name = name.trim_matches(['\0', ' ', '\n']).to_owned();
            (!name.is_empty()).then_some(name)
        })
        .as_deref()
}

/// Whether `board` is a Raspberry Pi with an H.265 decoder (4 and 5, their
/// keyboard and Compute Module versions; a Pi 3 has none).
fn pi_with_h265(board: &str) -> bool {
    board.strip_prefix("Raspberry Pi ").is_some_and(|model| {
        let model = model.strip_prefix("Compute Module ").unwrap_or(model);
        model.starts_with(['4', '5'])
    })
}

/// What to tell the user when H.265 is decoded on the CPU of a Raspberry Pi
/// that has a decoder for it: GStreamer's element for that one
/// (`v4l2slh265dec`) is not in this package. Nothing when the CPU was chosen,
/// or when the element is there and failed (its own note says so).
pub fn h265_board_note(
    choice: DecoderChoice,
    codec: Codec,
    pick: &Pick,
    failed: &[&'static str],
    board: Option<&str>,
) -> Option<String> {
    let asked = matches!(choice, DecoderChoice::Auto | DecoderChoice::V4l2);
    let tried = DecoderChoice::V4l2
        .elements(codec)
        .iter()
        .any(|element| failed.contains(element));
    let applies = matches!(codec, Codec::H265) && !pick.hardware && asked && !tried;
    (applies && board.is_some_and(pi_with_h265)).then(|| {
        "on the CPU: this Raspberry Pi's H.265 decoder is not supported yet. \
         Set the camera's stream to H.264 to use less of the processor"
            .to_owned()
    })
}

/// GStreamer's `va` plugin leaks DMA-BUF descriptors before 1.24.6, as NeuroWatch
/// itself refuses it (`pipeline/hwaccel.rs`); a leak here ends in a dead process
/// hours later. An unknown version counts as unsafe, as it does there.
pub fn va_leaks(version: &str) -> bool {
    let mut parts = version.split('.');
    let mut next = || parts.next().and_then(|part| part.parse::<u32>().ok());
    match (next(), next(), next()) {
        (Some(1), Some(24), Some(micro)) => micro < 6,
        (Some(_), Some(_), Some(_)) => false,
        _ => true,
    }
}

/// A running hardware decoder (or scaler) that fails this many times within
/// [`RUNNING_WINDOW`] is given up for the camera: it worked once, so the first
/// failure is a retry, the second a pattern.
pub const RUNNING_FAILURES: usize = 2;
pub const RUNNING_WINDOW: std::time::Duration = std::time::Duration::from_secs(600);

/// Failures of components that had produced pictures, to tell a hiccup from
/// one that keeps coming back. Only what the component itself got wrong goes
/// in: never a format change, a restarted stream or lost input.
#[derive(Debug, Default)]
pub struct RunningFailures {
    seen: Vec<(&'static str, std::time::Instant)>,
}

impl RunningFailures {
    /// Note a failure of `culprit` at `at`; true when it is now to be given up
    /// (its failures are forgotten then).
    pub fn note(&mut self, culprit: &'static str, at: std::time::Instant) -> bool {
        self.seen
            .retain(|(_, then)| at.saturating_duration_since(*then) < RUNNING_WINDOW);
        self.seen.push((culprit, at));
        let count = self.seen.iter().filter(|(who, _)| *who == culprit).count();
        if count >= RUNNING_FAILURES {
            self.seen.retain(|(who, _)| *who != culprit);
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.seen.clear();
    }
}

/// Why a decoder that worked was given up: "on the CPU: VA-API kept failing
/// while running" when the CPU takes over, else without the prefix (the next
/// hardware decoder).
pub fn gave_up_note(element: &str, to_cpu: bool) -> String {
    let name = DecoderChoice::of_element(element).map_or(element, |choice| choice.label());
    let prefix = if to_cpu { "on the CPU: " } else { "" };
    format!("{prefix}{name} kept failing while running")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(_: &str) -> bool {
        true
    }

    #[test]
    fn automatic_takes_the_first_hardware_there_is_and_ends_on_the_cpu() {
        let auto = |installed: &dyn Fn(&str) -> bool| {
            pick(DecoderChoice::Auto, Codec::H264, &[], None, installed).unwrap()
        };
        assert_eq!(auto(&all).element, "vah264dec");
        assert!(auto(&all).hardware);
        assert_eq!(
            auto(&|e| e != "vah264dec" && e != "vaapih264dec").element,
            "nvh264dec"
        );
        let cpu = auto(&|e| e == "avdec_h264");
        assert_eq!(cpu.element, "avdec_h264");
        assert!(!cpu.hardware);
        assert_eq!(cpu.note, None, "Automatic asked for nothing in particular");
    }

    #[test]
    fn each_choice_names_its_own_decoder_for_the_codec() {
        let one = |choice, codec| pick(choice, codec, &[], None, &all).unwrap().element;
        assert_eq!(one(DecoderChoice::Vaapi, Codec::H265), "vah265dec");
        assert_eq!(one(DecoderChoice::Nvdec, Codec::H264), "nvh264dec");
        assert_eq!(one(DecoderChoice::Nvdec, Codec::H265), "nvh265dec");
        assert_eq!(one(DecoderChoice::Qsv, Codec::H264), "qsvh264dec");
        assert_eq!(one(DecoderChoice::Software, Codec::H264), "avdec_h264");
        assert_eq!(one(DecoderChoice::Software, Codec::H265), "avdec_h265");
    }

    #[test]
    fn a_choice_that_cannot_be_used_falls_back_to_the_cpu_and_says_why() {
        let missing = pick(DecoderChoice::Nvdec, Codec::H264, &[], None, &|e| {
            !e.starts_with("nv")
        })
        .unwrap();
        assert_eq!(missing.element, "avdec_h264");
        assert_eq!(
            missing.note.as_deref(),
            Some("on the CPU: NVDEC is not available here")
        );
        // Never another GPU's decoder: it was not what was asked for.
        assert!(!missing.hardware);

        let failed = pick(
            DecoderChoice::Vaapi,
            Codec::H264,
            &["vah264dec", "vaapih264dec"],
            None,
            &all,
        )
        .unwrap();
        assert_eq!(failed.element, "avdec_h264");
        assert_eq!(
            failed.note.as_deref(),
            Some("on the CPU: VA-API could not decode this video")
        );
    }

    #[test]
    fn a_failed_decoder_gives_way_to_the_next_one() {
        let next = pick(DecoderChoice::Auto, Codec::H264, &["vah264dec"], None, &all).unwrap();
        assert_eq!(next.element, "vaapih264dec");
        let qsv = pick(DecoderChoice::Qsv, Codec::H264, &["qsvh264dec"], None, &all).unwrap();
        assert_eq!(qsv.element, "msdkh264dec");
    }

    #[test]
    fn a_pi_decoding_h265_on_the_cpu_says_so_even_on_automatic() {
        let only_h264 = |e: &str| matches!(e, "v4l2h264dec" | "avdec_h264" | "avdec_h265");
        let note = |choice, codec, board| {
            let chosen = pick(choice, codec, &[], None, &only_h264).unwrap();
            h265_board_note(choice, codec, &chosen, &[], board)
        };
        let pi = Some("Raspberry Pi 4 Model B Rev 1.4");
        let said = note(DecoderChoice::Auto, Codec::H265, pi).expect("a note");
        assert!(status_text("avdec_h265", Some(&said))
            .starts_with("CPU (software): this Raspberry Pi's H.265 decoder is not supported yet"));
        assert!(said.contains("H.264"), "what to do about it");
        assert!(note(DecoderChoice::V4l2, Codec::H265, pi).is_some());
        for board in [
            "Raspberry Pi 5 Model B Rev 1.0",
            "Raspberry Pi 400 Rev 1.0",
            "Raspberry Pi 500 Rev 1.0",
            "Raspberry Pi Compute Module 4 Rev 1.1",
        ] {
            assert!(
                note(DecoderChoice::Auto, Codec::H265, Some(board)).is_some(),
                "{board}"
            );
        }
        // Nothing lost, or nothing to say it about.
        assert_eq!(note(DecoderChoice::Software, Codec::H265, pi), None);
        assert_eq!(note(DecoderChoice::Auto, Codec::H264, pi), None);
        assert_eq!(note(DecoderChoice::Auto, Codec::H265, None), None);
        for board in ["Raspberry Pi 3 Model B Plus Rev 1.3", "NVIDIA Jetson Orin"] {
            assert_eq!(note(DecoderChoice::Auto, Codec::H265, Some(board)), None);
        }
        // With the element there it is used; when it fails, that is the news.
        let chosen = pick(DecoderChoice::V4l2, Codec::H265, &[], None, &all).unwrap();
        assert!(chosen.hardware);
        assert_eq!(
            h265_board_note(DecoderChoice::V4l2, Codec::H265, &chosen, &[], pi),
            None
        );
        let failed = ["v4l2slh265dec", "v4l2h265dec"];
        let chosen = pick(DecoderChoice::V4l2, Codec::H265, &failed, None, &all).unwrap();
        assert_eq!(
            h265_board_note(DecoderChoice::V4l2, Codec::H265, &chosen, &failed, pi),
            None
        );
    }

    #[test]
    fn a_leaking_va_plugin_is_never_used() {
        let reason = "GStreamer 1.24.2's VA-API leaks memory (fixed in 1.24.6)";
        let chosen = pick(DecoderChoice::Vaapi, Codec::H264, &[], Some(reason), &all).unwrap();
        assert_eq!(chosen.element, "avdec_h264");
        assert_eq!(
            chosen.note.as_deref(),
            Some(format!("on the CPU: {reason}").as_str())
        );
        let auto = pick(DecoderChoice::Auto, Codec::H264, &[], Some(reason), &all).unwrap();
        assert_eq!(
            auto.element, "nvh264dec",
            "Automatic moves on to the next family"
        );
        // The same versions NeuroWatch refuses.
        for version in [
            "1.24.0", "1.24.2", "1.24.5", "1.24.5.1", "", "unknown", "1.24",
        ] {
            assert!(va_leaks(version), "{version}");
        }
        for version in ["1.22.12", "1.24.6", "1.24.13", "1.26.0", "1.28.8"] {
            assert!(!va_leaks(version), "{version}");
        }
    }

    #[test]
    fn the_status_names_decoders_as_the_form_does() {
        assert_eq!(status_text("vah264dec", None), "VA-API (Intel, AMD)");
        assert_eq!(status_text("vaapih265dec", None), "VA-API (Intel, AMD)");
        assert_eq!(status_text("nvh265dec", None), "NVIDIA NVDEC");
        assert_eq!(status_text("msdkh264dec", None), "Intel Quick Sync");
        assert_eq!(status_text("v4l2slh264dec", None), "V4L2 (ARM boards)");
        assert_eq!(status_text("d3d12h265dec", None), "Direct3D 12");
        assert_eq!(status_text("avdec_h264", None), "CPU (software)");
        assert_eq!(
            status_text(
                "avdec_h264",
                Some("on the CPU: NVDEC is not available here")
            ),
            "CPU (software): NVDEC is not available here"
        );
        // Not one of ours: as it is.
        assert_eq!(status_text("somedec", None), "somedec");
    }

    #[test]
    fn nothing_at_all_is_an_answer_not_a_panic() {
        assert_eq!(
            pick(DecoderChoice::Auto, Codec::H264, &[], None, &|_| false),
            None
        );
    }

    #[test]
    fn the_form_offers_what_settings_accept() {
        for (value, label) in choices() {
            let parsed: DecoderChoice = serde_json::from_value(serde_json::json!(value)).unwrap();
            assert_eq!(
                serde_json::to_value(parsed).unwrap(),
                serde_json::json!(value)
            );
            assert!(!label.is_empty());
        }
        assert_eq!(choices()[0].0, "auto");
        for (value, label) in choices() {
            let parsed: DecoderChoice = serde_json::from_value(serde_json::json!(value)).unwrap();
            assert_eq!(
                parsed.shown(),
                *label,
                "the status names it as the form does"
            );
        }
        assert_eq!(DecoderChoice::default(), DecoderChoice::Auto);
    }

    #[test]
    fn a_decoder_that_keeps_failing_while_running_is_given_up() {
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let mut log = RunningFailures::default();
        assert!(!log.note("vah264dec", at(0)), "once is a retry");
        assert!(log.note("vah264dec", at(300)), "twice within 10 minutes");
        assert!(!log.note("vah264dec", at(301)), "forgotten after giving up");
        // Too far apart.
        let mut log = RunningFailures::default();
        assert!(!log.note("vah264dec", at(0)));
        assert!(!log.note("vah264dec", at(601)), "10 minutes passed");
        assert!(
            log.note("vah264dec", at(1100)),
            "the 601 s one is within 600 s"
        );
        // Another component's failure is not this one's.
        let mut log = RunningFailures::default();
        assert!(!log.note("vah264dec", at(0)));
        assert!(!log.note("vapostproc", at(1)));
        assert!(log.note("vapostproc", at(2)));
        assert!(log.note("vah264dec", at(3)));
        log.clear();
        assert!(!log.note("vah264dec", at(4)));
    }

    #[test]
    fn the_note_for_a_decoder_given_up_names_it_as_people_do() {
        assert_eq!(
            gave_up_note("vah264dec", true),
            "on the CPU: VA-API kept failing while running"
        );
        assert_eq!(
            status_text("avdec_h264", Some(&gave_up_note("vah264dec", true))),
            "CPU (software): VA-API kept failing while running"
        );
        assert_eq!(
            gave_up_note("nvh265dec", false),
            "NVDEC kept failing while running"
        );
    }
}
