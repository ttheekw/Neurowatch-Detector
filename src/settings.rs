//! A binding's configuration document: what to look for, how sure the
//! detector must be, how long something must stay, and where to look.
use crate::classes::{ClassList, CONFIDENCE_RANGE, DEFAULT_CONFIDENCE};
use serde::{Deserialize, Serialize};

/// Whether a zone is watched or ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ZoneKind {
    #[default]
    Include,
    Exclude,
}

/// A polygon on the picture, in coordinates normalised to 0..1, so it
/// survives a change of stream resolution. An ignored (exclude) area ignores
/// objects of the classes it applies to. Watched (include) areas also have
/// rules for when an object counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: ZoneKind,
    pub points: Vec<[f32; 2]>,
    /// The classes this area applies to; empty: every class.
    #[serde(default)]
    pub classes: Vec<String>,
    /// Limits for individual classes in this area, overriding the camera's:
    /// box sizes, and how sure the detector must be.
    #[serde(default)]
    pub size_limits: Vec<SizeLimit>,
    /// Pictures in a row an object must stand in it to be in it.
    #[serde(default = "default_frames")]
    pub frames: u8,
    /// Seconds it must stay in it before it counts.
    #[serde(default)]
    pub loiter_sec: f32,
    /// It counts only moving at least this fast (0: any speed; needs `sides_m`).
    #[serde(default)]
    pub min_speed_kmh: f32,
    /// The real lengths of a 4-corner area's sides, in metres, in drawing order.
    #[serde(default)]
    pub sides_m: [f32; 4],
    /// Events need this area: with any such area, an object must have been in
    /// one to raise an event.
    #[serde(default = "yes")]
    pub events: bool,
    /// Alerts need this area: with any such area, an object must have been in
    /// one for its event to be an alert.
    #[serde(default = "yes")]
    pub alerts: bool,
}

fn default_frames() -> u8 {
    3
}

fn yes() -> bool {
    true
}

impl Zone {
    /// At least three points, every one inside the picture.
    pub fn is_valid(&self) -> bool {
        !self.id.is_empty()
            && self.points.len() >= 3
            && self
                .points
                .iter()
                .all(|[x, y]| (0.0..=1.0).contains(x) && (0.0..=1.0).contains(y))
    }

    /// Whether its rules apply to `class` (a class id).
    pub fn applies_to(&self, class: &str) -> bool {
        self.classes.is_empty() || self.classes.iter().any(|c| c == class)
    }

    /// Whether a box has an allowed size in this area.
    pub fn fits_size(&self, choice: &ClassChoice, rect: [f32; 4]) -> bool {
        match self.limit(&choice.id) {
            Some(limit) => fits_size(rect, limit.min_size, limit.max_size),
            None => choice.fits_size(rect),
        }
    }

    /// This area's limits for a class, if it has its own.
    fn limit(&self, class: &str) -> Option<&SizeLimit> {
        self.size_limits.iter().find(|limit| limit.id == class)
    }

    /// The confidence (percent) a sighting needs in this area: its own, or
    /// the camera's.
    pub fn confidence(&self, choice: &ClassChoice) -> u8 {
        self.limit(&choice.id)
            .map(|limit| limit.confidence)
            .filter(|own| *own > 0)
            .unwrap_or(choice.confidence)
    }

    /// Where an object is confirmed in this area (percent): its own, or the
    /// camera's; while that is automatic it follows this area's confidence.
    pub fn confirm(&self, choice: &ClassChoice) -> u8 {
        self.limit(&choice.id)
            .map(|limit| limit.confirm)
            .filter(|own| *own > 0)
            .unwrap_or_else(|| match choice.confirm {
                0 => confirm_for(self.confidence(choice)),
                own => own,
            })
    }

    /// Even-odd test of a normalised point.
    pub fn contains(&self, x: f32, y: f32) -> bool {
        let mut inside = false;
        let mut j = self.points.len() - 1;
        for i in 0..self.points.len() {
            let [xi, yi] = self.points[i];
            let [xj, yj] = self.points[j];
            if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
                inside = !inside;
            }
            j = i;
        }
        inside
    }
}

/// One class's limits in a watched area: its smallest and largest box, and
/// how sure the detector must be of it there (0: as the camera's).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeLimit {
    pub id: String,
    #[serde(default)]
    pub min_size: f32,
    #[serde(default = "default_max_size")]
    pub max_size: f32,
    #[serde(default)]
    pub confidence: u8,
    #[serde(default)]
    pub confirm: u8,
}

/// One class a binding reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassChoice {
    pub id: String,
    /// A sighting scored below this (percent) is ignored.
    pub confidence: u8,
    /// An object counts once the median of its recent scores (padded to three
    /// with zeros) reaches this, in percent; 0: it follows `confidence`
    /// ([`ClassChoice::confirm_at`]).
    #[serde(default)]
    pub confirm: u8,
    /// Its box's size, in percent of the picture: smaller or larger is ignored.
    #[serde(default)]
    pub min_size: f32,
    #[serde(default = "default_max_size")]
    pub max_size: f32,
    /// Its box's width divided by its height: narrower or wider is ignored.
    #[serde(default)]
    pub min_ratio: f32,
    #[serde(default = "default_max_ratio")]
    pub max_ratio: f32,
}

/// The most an automatic `confirm` asks for: what the default confidence gets.
pub const DEFAULT_CONFIRM: u8 = 70;
pub const CONFIRM_RANGE: std::ops::RangeInclusive<u8> = 10..=99;
pub const SURE_RANGE: std::ops::RangeInclusive<u8> = 50..=99;
pub const MAX_RATIO: f32 = 20.0;

/// The automatic `confirm` of a confidence: 70 at the default 50 and above it,
/// and lower along with a lower confidence (30 gives 42, 20 gives 28). A fixed
/// 70 made a lowered confidence useless: weak sightings were let in and never
/// became an event.
pub fn confirm_for(confidence: u8) -> u8 {
    let at = u16::from(confidence) * u16::from(DEFAULT_CONFIRM) / u16::from(DEFAULT_CONFIDENCE);
    at.min(u16::from(DEFAULT_CONFIRM)) as u8
}

fn default_max_size() -> f32 {
    100.0
}

fn default_max_ratio() -> f32 {
    MAX_RATIO
}

impl ClassChoice {
    /// `id` at `confidence`, every other rule at its default.
    pub fn new(id: impl Into<String>, confidence: u8) -> Self {
        Self {
            id: id.into(),
            confidence,
            confirm: 0,
            min_size: 0.0,
            max_size: default_max_size(),
            min_ratio: 0.0,
            max_ratio: MAX_RATIO,
        }
    }

    /// Where it is confirmed (percent): as set, or following its confidence.
    pub fn confirm_at(&self) -> u8 {
        match self.confirm {
            0 => confirm_for(self.confidence),
            own => own,
        }
    }

    /// Whether a box `[x, y, w, h]` (normalised) has an allowed size and shape.
    pub fn fits(&self, rect: [f32; 4]) -> bool {
        self.fits_size(rect) && self.fits_shape(rect)
    }

    pub fn fits_size(&self, rect: [f32; 4]) -> bool {
        fits_size(rect, self.min_size, self.max_size)
    }

    pub fn fits_shape(&self, rect: [f32; 4]) -> bool {
        let ratio = if rect[3] > 0.0 {
            rect[2] / rect[3]
        } else {
            f32::INFINITY
        };
        ratio >= self.min_ratio && (self.max_ratio >= MAX_RATIO || ratio <= self.max_ratio)
    }
}

fn fits_size(rect: [f32; 4], min_size: f32, max_size: f32) -> bool {
    let size = rect[2] * rect[3] * 100.0;
    size >= min_size && size <= max_size
}

/// Fields left out take their defaults, so a client may send only what it sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectSettings {
    /// What to report, each class with how sure the detector must be of it
    /// (percent). Each is its own event kind.
    pub classes: Vec<ClassChoice>,
    /// Something seen for less than this is not reported.
    pub min_duration_sec: f32,
    /// An event ends once nothing of its kind has been seen for this long.
    pub cooldown_sec: f32,
    /// Pictures analysed a second.
    pub analysis_fps: u8,
    /// Analyse keyframes only: far less work, and quick visits may be missed.
    pub low_cpu: bool,
    /// Save processing on still pictures when there are no objects to follow.
    pub motion_only: bool,
    /// What decodes the camera's video (Automatic: the first hardware decoder
    /// that works here, else the CPU).
    pub decoder: crate::decoding::DecoderChoice,
    /// Where the model runs for this camera (Automatic: as the plugin was
    /// started). One that cannot be used leaves it on the CPU.
    pub device: crate::engine::Device,
    /// CPU threads for one picture (0: as the plugin was started).
    pub threads: u8,
    /// Fewer pictures a second than this are a warning (0: never).
    pub min_fps: f32,
    /// Include and exclude zones. An object counts where it stands: the
    /// middle of its box's bottom edge.
    #[serde(deserialize_with = "deserialize_zones")]
    pub zones: Vec<Zone>,
    /// Events of these classes are alerts (when their areas allow); the
    /// others are detections: recorded and listed, never sending alerts.
    pub alert_classes: Vec<String>,
    /// An object that has not moved for this long is stationary: it no longer
    /// starts or keeps an event (0: never).
    pub stationary_after_sec: f32,
    /// One sighting at least this sure (percent) counts at once, without the
    /// others an event otherwise waits for (0: never).
    pub sure_at: u8,
    /// When it runs: always, or at chosen times of the week.
    #[serde(flatten)]
    pub schedule: crate::schedule::Schedule,
}

impl Default for DetectSettings {
    fn default() -> Self {
        Self {
            classes: vec![],
            alert_classes: vec!["person".into(), "car".into()],
            stationary_after_sec: 10.0,
            sure_at: 0,
            min_duration_sec: 1.0,
            cooldown_sec: 10.0,
            analysis_fps: 2,
            low_cpu: false,
            motion_only: false,
            decoder: crate::decoding::DecoderChoice::default(),
            device: crate::engine::Device::default(),
            threads: 0,
            min_fps: 1.0,
            zones: vec![],
            schedule: crate::schedule::Schedule::default(),
        }
    }
}

impl DetectSettings {
    /// The classes a model's class file marks as chosen on a new camera.
    pub fn default_classes(classes: &ClassList) -> Vec<ClassChoice> {
        classes
            .iter()
            .filter(|class| class.default)
            .map(|class| ClassChoice::new(class.id.to_string(), class.confidence))
            .collect()
    }

    /// The chosen class `id`, if it is chosen.
    pub fn class(&self, id: &str) -> Option<&ClassChoice> {
        self.classes.iter().find(|choice| choice.id == id)
    }

    /// Whether an object of this class standing at `(x, y)` is ignored.
    pub fn ignored(&self, class: &str, x: f32, y: f32) -> bool {
        self.zones.iter().any(|zone| {
            zone.is_valid()
                && zone.kind == ZoneKind::Exclude
                && zone.applies_to(class)
                && zone.contains(x, y)
        })
    }

    /// The valid watched areas.
    pub fn watched_zones(&self) -> impl Iterator<Item = &Zone> {
        self.zones
            .iter()
            .filter(|zone| zone.is_valid() && zone.kind == ZoneKind::Include)
    }

    /// The confidence chosen for a class, if it is chosen.
    pub fn confidence_of(&self, id: &str) -> Option<u8> {
        self.classes
            .iter()
            .find(|choice| choice.id == id)
            .map(|choice| choice.confidence)
    }

    /// The lowest chosen confidence, as a score (0..1).
    pub fn lowest_score(&self) -> Option<f32> {
        self.classes
            .iter()
            .map(|choice| choice.confidence)
            .min()
            .map(|percent| f32::from(percent) / 100.0)
    }

    /// Each model class's score threshold, `None` for one not chosen.
    pub fn thresholds(&self, classes: &ClassList) -> Vec<Option<f32>> {
        let mut thresholds = vec![None; classes.len()];
        for choice in &self.classes {
            if let Some(index) = classes.index_of(&choice.id) {
                // An area may accept weaker sightings than the camera does.
                let lowest = self
                    .watched_zones()
                    .filter(|zone| zone.applies_to(&choice.id))
                    .map(|zone| zone.confidence(choice))
                    .fold(choice.confidence, u8::min);
                thresholds[index] = Some(f32::from(lowest) / 100.0);
            }
        }
        thresholds
    }

    /// Whether an object of this class standing at `(x, y)` is in a watched place.
    pub fn watched(&self, class: &str, x: f32, y: f32) -> bool {
        let zones: Vec<&Zone> = self.zones.iter().filter(|zone| zone.is_valid()).collect();
        let includes = zones.iter().any(|zone| zone.kind == ZoneKind::Include);
        (!includes
            || zones
                .iter()
                .any(|zone| zone.kind == ZoneKind::Include && zone.contains(x, y)))
            && !self.ignored(class, x, y)
    }

    /// The watched zones an object standing at `(x, y)` is in.
    pub fn zones_at(&self, x: f32, y: f32) -> Vec<String> {
        self.zones
            .iter()
            .filter(|zone| zone.is_valid() && zone.kind == ZoneKind::Include && zone.contains(x, y))
            .map(|zone| zone.id.clone())
            .collect()
    }
}

fn deserialize_zones<'de, D>(deserializer: D) -> Result<Vec<Zone>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Vec::<serde_json::Value>::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .filter_map(|value| serde_json::from_value::<Zone>(value).ok())
        .filter(Zone::is_valid)
        .collect())
}

/// What a v0.1.1 binding saved (`objects` and one `confidence`) as the
/// classes it means, keeping the ones this model has.
fn legacy_classes(value: &serde_json::Value, classes: &ClassList) -> Vec<serde_json::Value> {
    const VEHICLE: [&str; 5] = ["bicycle", "car", "motorcycle", "bus", "truck"];
    const ANIMAL: [&str; 10] = [
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    ];
    let confidence = value
        .get("confidence")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(40);
    let mut ids: Vec<&str> = Vec::new();
    for object in value
        .get("objects")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
    {
        match object {
            "person" => ids.push("person"),
            "vehicle" => ids.extend(VEHICLE),
            "animal" => ids.extend(ANIMAL),
            _ => {}
        }
    }
    let mut seen = std::collections::HashSet::new();
    ids.into_iter()
        .filter(|id| classes.find(id).is_some() && seen.insert(*id))
        .map(|id| serde_json::json!({"id": id, "confidence": confidence}))
        .collect()
}

/// Whether a camera may name class `id`. One of an added model that is gone
/// is kept, not refused: the camera goes on detecting everything else.
fn known(id: &str, classes: &ClassList) -> bool {
    classes.find(id).is_some() || crate::models::is_added(id)
}

/// Check a configuration document against the loaded models' classes.
pub fn validate(value: &serde_json::Value, classes: &ClassList) -> Result<DetectSettings, String> {
    let Some(object) = value.as_object() else {
        return Err("Detection settings must be an object".into());
    };
    let mut document = object.clone();
    match document.get_mut("classes") {
        Some(serde_json::Value::Array(items)) => {
            // An item without a confidence starts at its class's own.
            for item in items.iter_mut() {
                if let Some(item) = item.as_object_mut() {
                    if !item.contains_key("confidence") {
                        let start = item
                            .get("id")
                            .and_then(serde_json::Value::as_str)
                            .and_then(|id| classes.find(id))
                            .map_or(DEFAULT_CONFIDENCE, |class| class.confidence);
                        item.insert("confidence".into(), start.into());
                    }
                }
            }
        }
        Some(_) => return Err("Invalid detection settings".into()),
        None if object.contains_key("objects") => {
            document.insert(
                "classes".into(),
                serde_json::Value::Array(legacy_classes(value, classes)),
            );
        }
        None => {
            document.insert(
                "classes".into(),
                serde_json::to_value(DetectSettings::default_classes(classes))
                    .map_err(|_| "Invalid detection settings".to_owned())?,
            );
        }
    }
    if !object.contains_key("alert_classes") {
        // The default alert classes this model has.
        let defaults: Vec<serde_json::Value> = DetectSettings::default()
            .alert_classes
            .into_iter()
            .filter(|id| classes.find(id).is_some())
            .map(serde_json::Value::from)
            .collect();
        document.insert("alert_classes".into(), serde_json::Value::Array(defaults));
    }
    let settings: DetectSettings = serde_json::from_value(serde_json::Value::Object(document))
        .map_err(|_| "Invalid detection settings".to_owned())?;
    let mut ids = std::collections::HashSet::new();
    for choice in &settings.classes {
        if !known(&choice.id, classes) {
            return Err(format!("Unknown class {:?}", choice.id));
        }
        if !ids.insert(choice.id.as_str()) {
            return Err(format!("Class {:?} is chosen twice", choice.id));
        }
        if !CONFIDENCE_RANGE.contains(&choice.confidence) {
            return Err("Confidence must be 10–95% for every class".into());
        }
        let numbers = [
            choice.min_size,
            choice.max_size,
            choice.min_ratio,
            choice.max_ratio,
        ];
        if (choice.confirm != 0 && !CONFIRM_RANGE.contains(&choice.confirm))
            || numbers.iter().any(|n| !n.is_finite())
            || !(0.0..=100.0).contains(&choice.min_size)
            || !(0.0..=100.0).contains(&choice.max_size)
            || choice.min_size > choice.max_size
            || !(0.0..=MAX_RATIO).contains(&choice.min_ratio)
            || !(0.0..=MAX_RATIO).contains(&choice.max_ratio)
            || choice.min_ratio > choice.max_ratio
        {
            return Err(format!(
                "{}: confirmed at 10–99% (or 0 for automatic), size 0–100% and width ÷ height 0–20, each minimum at most its maximum",
                choice.id
            ));
        }
    }
    for id in &settings.alert_classes {
        if !known(id, classes) {
            return Err(format!("Unknown alert class {id:?}"));
        }
    }
    settings.schedule.validate()?;
    if !settings.stationary_after_sec.is_finite()
        || !(0.0..=600.0).contains(&settings.stationary_after_sec)
    {
        return Err("Stationary after must be 0–600 seconds".into());
    }
    if settings.sure_at != 0 && !SURE_RANGE.contains(&settings.sure_at) {
        return Err("One sighting is enough at 50–99%, or 0 for never".into());
    }
    if !(1..=10).contains(&settings.analysis_fps)
        || !settings.cooldown_sec.is_finite()
        || !(0.0..=600.0).contains(&settings.cooldown_sec)
        || !settings.min_duration_sec.is_finite()
        || !(0.0..=60.0).contains(&settings.min_duration_sec)
    {
        return Err("Analysis must be 1–10 pictures a second, ends after 0–600 seconds and minimum duration 0–60 seconds".into());
    }
    if usize::from(settings.threads) > crate::detector::MAX_THREADS {
        return Err("Processor threads must be 0–64".into());
    }
    if !settings.min_fps.is_finite() || !(0.0..=10.0).contains(&settings.min_fps) {
        return Err("The minimum must be 0–10 pictures a second".into());
    }
    if settings.min_fps > f32::from(settings.analysis_fps) {
        return Err("The minimum can't be more than the pictures analysed per second".into());
    }
    if let Some(raw) = value.get("zones") {
        let zones: Vec<Zone> =
            serde_json::from_value(raw.clone()).map_err(|_| "Invalid zones".to_owned())?;
        let mut ids = std::collections::HashSet::new();
        if zones.len() > 32
            || zones
                .iter()
                .any(|zone| !zone.is_valid() || zone.points.len() > 64 || !ids.insert(&zone.id))
        {
            return Err(
                "Use at most 32 uniquely named zones, each with 3–64 points inside the picture"
                    .into(),
            );
        }
        for zone in &zones {
            if !(1..=30).contains(&zone.frames)
                || !zone.loiter_sec.is_finite()
                || !(0.0..=3600.0).contains(&zone.loiter_sec)
                || !zone.min_speed_kmh.is_finite()
                || !(0.0..=300.0).contains(&zone.min_speed_kmh)
                || zone
                    .sides_m
                    .iter()
                    .any(|s| !s.is_finite() || *s < 0.0 || *s > 10_000.0)
            {
                return Err(format!(
                    "{}: 1–30 pictures in a row, loitering 0–3600 seconds, speed 0–300 km/h and side lengths 0–10000 m",
                    zone.id
                ));
            }
            if let Some(unknown) = zone.classes.iter().find(|id| !known(id, classes)) {
                return Err(format!("{}: unknown class {unknown:?}", zone.id));
            }
            let mut ids = std::collections::HashSet::new();
            for limit in &zone.size_limits {
                if !known(&limit.id, classes) {
                    return Err(format!("{}: unknown class {:?}", zone.id, limit.id));
                }
                if !ids.insert(&limit.id) {
                    return Err(format!(
                        "{}: limits for class {:?} are set twice",
                        zone.id, limit.id
                    ));
                }
                if !(0.0..=100.0).contains(&limit.min_size)
                    || !(0.0..=100.0).contains(&limit.max_size)
                    || limit.min_size > limit.max_size
                {
                    return Err(format!(
                        "{}: {} size must be 0–100%, smallest at most largest",
                        zone.id, limit.id
                    ));
                }
                if (limit.confidence != 0 && !CONFIDENCE_RANGE.contains(&limit.confidence))
                    || (limit.confirm != 0 && !CONFIRM_RANGE.contains(&limit.confirm))
                {
                    return Err(format!(
                        "{}: {} confidence must be 10–95% and confirmed at 10–99%, or 0 for the camera's",
                        zone.id, limit.id
                    ));
                }
            }
        }
    }
    Ok(settings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn classes() -> ClassList {
        ClassList::built_in().unwrap()
    }

    fn ids(settings: &DetectSettings) -> Vec<(&str, u8)> {
        settings
            .classes
            .iter()
            .map(|c| (c.id.as_str(), c.confidence))
            .collect()
    }

    #[test]
    fn a_camera_can_run_at_chosen_times_and_always_does_without() {
        let classes = ClassList::built_in().unwrap();
        let validate = |value| super::validate(&value, &classes);
        assert_eq!(
            validate(serde_json::json!({})).unwrap().schedule,
            crate::schedule::Schedule::default()
        );
        let window = |start: &str| serde_json::json!({"run_windows": [{"days": [5, 6], "start": start, "end": "00:00"}]});
        let settings = validate(window("08:30")).unwrap();
        assert_eq!(settings.schedule.run_windows.len(), 1);
        let saved = serde_json::to_value(&settings).unwrap();
        let expected = window("08:30");
        assert_eq!(
            saved["run_windows"], expected["run_windows"],
            "beside the other settings"
        );
        assert!(validate(window("8")).is_err());
    }

    #[test]
    fn a_class_of_a_model_that_is_gone_is_kept_and_not_looked_for() {
        let list = classes();
        let settings = validate(
            &json!({"classes": [{"id": "dog"}, {"id": "site__crane"}],
                    "alert_classes": ["site__crane"],
                    "zones": [{"id": "z", "kind": "include", "classes": ["site__crane"],
                               "points": [[0, 0], [1, 0], [1, 1]],
                               "size_limits": [{"id": "site__crane"}]}]}),
            &list,
        )
        .unwrap();
        assert_eq!(settings.classes.len(), 2);
        assert_eq!(
            settings.zones[0].classes,
            ["site__crane"],
            "never 'any kind'"
        );
        assert_eq!(settings.thresholds(&list).iter().flatten().count(), 1);
    }

    #[test]
    fn missing_fields_take_their_defaults() {
        let settings = validate(&json!({}), &classes()).unwrap();
        assert!(!settings.motion_only);
        assert_eq!(ids(&settings), vec![("person", 50), ("car", 50)]);
        assert_eq!(
            DetectSettings {
                classes: vec![],
                ..settings
            },
            DetectSettings::default()
        );
    }

    #[test]
    fn motion_only_is_an_optional_boolean_of_each_camera() {
        for enabled in [false, true] {
            let settings = validate(&json!({"motion_only": enabled}), &classes()).unwrap();
            assert_eq!(settings.motion_only, enabled);
            assert_eq!(
                serde_json::to_value(settings).unwrap()["motion_only"],
                enabled
            );
        }
        assert!(validate(&json!({"motion_only": "true"}), &classes()).is_err());
        assert!(validate(&json!({"motion_only": 1}), &classes()).is_err());
    }

    #[test]
    fn chosen_classes_and_numbers_are_kept_and_checked() {
        let settings = validate(
            &json!({"classes": [{"id": "dog", "confidence": 70}, {"id": "cell_phone"}],
                    "analysis_fps": 4}),
            &classes(),
        )
        .unwrap();
        assert_eq!(ids(&settings), vec![("dog", 70), ("cell_phone", 50)]);
        assert_eq!(settings.confidence_of("dog"), Some(70));
        assert_eq!(settings.lowest_score(), Some(0.5));
        let bad = |value: serde_json::Value| validate(&value, &classes()).is_err();
        assert!(bad(json!({"classes": [{"id": "dog", "confidence": 5}]})));
        assert!(bad(json!({"classes": [{"id": "dog", "confidence": 96}]})));
        assert!(bad(json!({"classes": [{"id": "dragon"}]})));
        assert!(bad(json!({"classes": [{"id": "dog"}, {"id": "dog"}]})));
        assert!(bad(json!({"analysis_fps": 0})));
        assert!(!bad(json!({"classes": []})));
    }

    #[test]
    fn where_the_model_runs_is_a_setting_of_each_camera() {
        use crate::engine::Device;
        let settings = validate(&json!({}), &classes()).unwrap();
        assert_eq!((settings.device, settings.threads), (Device::Auto, 0));
        let settings = validate(&json!({"device": "cuda", "threads": 4}), &classes()).unwrap();
        assert_eq!((settings.device, settings.threads), (Device::Cuda, 4));
        // One this system lacks is kept: the camera runs on the CPU, saying so.
        assert!(validate(&json!({"device": "directml"}), &classes()).is_ok());
        assert!(validate(&json!({"device": "abacus"}), &classes()).is_err());
        assert!(validate(&json!({"threads": 65}), &classes()).is_err());
        assert_eq!(settings.min_fps, 1.0);
        assert!(validate(&json!({"min_fps": 0.2}), &classes()).is_ok());
        assert!(validate(&json!({"min_fps": 0, "analysis_fps": 1}), &classes()).is_ok());
        assert!(validate(&json!({"min_fps": 3, "analysis_fps": 2}), &classes()).is_err());
        assert!(validate(&json!({"min_fps": -1}), &classes()).is_err());
        for (sure_at, allowed) in [(0, true), (50, true), (99, true), (49, false), (100, false)] {
            let read = validate(&json!({"sure_at": sure_at}), &classes());
            assert_eq!(read.is_ok(), allowed, "{sure_at}");
        }
        assert!(validate(&json!({"threads": -1}), &classes()).is_err());
    }

    #[test]
    fn a_class_starts_at_its_own_confidence() {
        let list = ClassList::parse(
            r#"{"name": "T", "classes": [{"id": "a", "label": "A", "confidence": 30}]}"#,
        )
        .unwrap();
        let settings = validate(&json!({"classes": [{"id": "a"}]}), &list).unwrap();
        assert_eq!(ids(&settings), vec![("a", 30)]);
    }

    #[test]
    fn a_v0_1_1_binding_keeps_what_it_looked_for() {
        let settings = validate(
            &json!({"objects": ["person", "vehicle", "animal"], "confidence": 65}),
            &classes(),
        )
        .unwrap();
        let found: Vec<&str> = settings.classes.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            found,
            vec![
                "person",
                "bicycle",
                "car",
                "motorcycle",
                "bus",
                "truck",
                "bird",
                "cat",
                "dog",
                "horse",
                "sheep",
                "cow",
                "elephant",
                "bear",
                "zebra",
                "giraffe"
            ]
        );
        assert!(settings.classes.iter().all(|c| c.confidence == 65));
        let only = validate(&json!({"objects": ["animal"]}), &classes()).unwrap();
        assert!(only.classes.iter().all(|c| c.confidence == 40));
        // `classes` wins when both are there; no objects means none chosen.
        let both = validate(
            &json!({"objects": ["person"], "classes": [{"id": "dog"}]}),
            &classes(),
        )
        .unwrap();
        assert_eq!(ids(&both), vec![("dog", 50)]);
        assert!(validate(&json!({"objects": []}), &classes())
            .unwrap()
            .classes
            .is_empty());
    }

    #[test]
    fn zones_decide_where_an_object_counts() {
        let square = |id: &str, kind: &str, x0: f32, x1: f32| json!({"id": id, "kind": kind, "points": [[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]]});
        let settings = validate(&json!({"zones": [square("drive", "include", 0.0, 0.5), square("road", "exclude", 0.4, 0.5)]}), &classes()).unwrap();
        assert!(settings.watched("person", 0.2, 0.9));
        assert!(
            !settings.watched("person", 0.45, 0.9),
            "inside the ignored area"
        );
        assert!(
            !settings.watched("person", 0.8, 0.9),
            "outside every watched zone"
        );
        assert_eq!(settings.zones_at(0.2, 0.9), vec!["drive".to_owned()]);
        assert!(
            DetectSettings::default().watched("person", 0.9, 0.9),
            "no zones: everywhere"
        );
        assert!(validate(
            &json!({"zones": [{"id": "x", "points": [[0, 0], [2, 0], [0, 1]]}]}),
            &classes()
        )
        .is_err());
    }

    #[test]
    fn each_area_can_choose_its_own_box_sizes_for_each_class() {
        let list = classes();
        let mut zone = json!({"id": "gate", "points": [[0, 0], [1, 0], [1, 1]]});
        let read = |zone| validate(&json!({"zones": [zone]}), &list).unwrap();
        let absent = read(zone.clone());
        zone["size_limits"] = json!([]);
        assert_eq!(read(zone.clone()), absent);
        zone["size_limits"] = json!([
            {"id": "person", "min_size": 0.5, "max_size": 2.0},
            {"id": "car"},
            {"id": "dog", "min_size": 100.0},
            {"id": "cat", "max_size": 0.0}
        ]);
        let settings = read(zone);
        let limits = &settings.zones[0].size_limits;
        assert_eq!(
            limits
                .iter()
                .map(|l| (l.id.as_str(), l.min_size, l.max_size))
                .collect::<Vec<_>>(),
            [
                ("person", 0.5, 2.0),
                ("car", 0.0, 100.0),
                ("dog", 100.0, 100.0),
                ("cat", 0.0, 0.0)
            ]
        );
        assert_eq!(
            validate(&serde_json::to_value(&settings).unwrap(), &list).unwrap(),
            settings
        );
    }

    #[test]
    fn a_lower_confidence_brings_where_it_is_confirmed_down_with_it() {
        for (confidence, at) in [(95, 70), (50, 70), (40, 56), (30, 42), (20, 28), (10, 14)] {
            assert_eq!(ClassChoice::new("car", confidence).confirm_at(), at);
        }
        let list = classes();
        let read = |confirm: u8| {
            validate(
                &json!({"classes": [{"id": "car", "confidence": 50, "confirm": confirm}],
                        "zones": [{"id": "z", "points": [[0, 0], [1, 0], [1, 1]],
                                   "size_limits": [{"id": "car", "confidence": 20}]}]}),
                &list,
            )
        };
        // An area's own confidence counts there; a value set by hand stays.
        let auto = read(0).unwrap();
        assert_eq!(auto.classes[0].confirm_at(), 70);
        assert_eq!(auto.zones[0].confirm(&auto.classes[0]), 28);
        let own = read(80).unwrap();
        assert_eq!(own.classes[0].confirm_at(), 80);
        assert_eq!(own.zones[0].confirm(&own.classes[0]), 80);
        assert!(read(5).is_err());
    }

    #[test]
    fn each_area_can_choose_how_sure_the_detector_must_be() {
        let list = classes();
        let zone = |kind: &str, limits| {
            json!({"id": kind, "kind": kind, "points": [[0, 0], [1, 0], [1, 1]],
                   "size_limits": limits})
        };
        let read = |zone| {
            validate(
                &json!({"classes": [{"id": "person", "confidence": 50, "confirm": 70},
                                    {"id": "car", "confidence": 40}], "zones": [zone]}),
                &list,
            )
            .unwrap()
        };
        let person = list.index_of("person").unwrap();
        let car = list.index_of("car").unwrap();
        // Not set, or 0: the camera's.
        for limits in [json!([]), json!([{"id": "person", "min_size": 1}])] {
            let settings = read(zone("include", limits));
            let area = &settings.zones[0];
            assert_eq!(area.confidence(&settings.classes[0]), 50);
            assert_eq!(area.confirm(&settings.classes[0]), 70);
            assert_eq!(settings.thresholds(&list)[person], Some(0.5));
        }
        // A lower one makes the model's weaker sightings available; a higher
        // one does not take the camera's away.
        for (own, threshold) in [(30, 0.3), (80, 0.5)] {
            let limits = json!([{"id": "person", "confidence": own, "confirm": 90}]);
            let settings = read(zone("include", limits.clone()));
            let area = &settings.zones[0];
            assert_eq!(area.confidence(&settings.classes[0]), own);
            assert_eq!(area.confirm(&settings.classes[0]), 90);
            assert_eq!(area.confidence(&settings.classes[1]), 40, "another kind");
            assert_eq!(settings.thresholds(&list)[person], Some(threshold));
            assert_eq!(settings.thresholds(&list)[car], Some(0.4));
            // An ignored area has no say in it.
            let ignored = read(zone("exclude", limits));
            assert_eq!(ignored.thresholds(&list)[person], Some(0.5));
        }
    }

    #[test]
    fn invalid_area_box_sizes_are_refused() {
        let list = classes();
        for limits in [
            json!([{"id": "person"}, {"id": "person", "min_size": 2}]),
            json!([{"id": "dragon"}]),
            json!([{"id": "person", "min_size": 3, "max_size": 2}]),
            json!([{"id": "person", "min_size": -0.5}]),
            json!([{"id": "person", "max_size": -0.5}]),
            json!([{"id": "person", "min_size": 101}]),
            json!([{"id": "person", "max_size": 101}]),
            json!([{"id": "person", "max_size": "large"}]),
            json!([{"id": "person", "confidence": 9}]),
            json!([{"id": "person", "confidence": 96}]),
            json!([{"id": "person", "confirm": 9}]),
            json!([{"id": "person", "confirm": 100}]),
            json!([{"min_size": 2}]),
            json!(null),
            json!({"id": "person"}),
        ] {
            let config = json!({"zones": [{"id": "gate", "points": [[0, 0], [1, 0], [1, 1]],
                                         "size_limits": limits}]});
            assert!(validate(&config, &list).is_err(), "{limits}");
        }
    }

    #[test]
    fn ignored_areas_keep_and_check_their_chosen_classes() {
        let classes = classes();
        let mut zone = json!({"id": "parking", "kind": "exclude",
                              "points": [[0, 0], [1, 0], [1, 1], [0, 1]]});
        let checked = |zone: &serde_json::Value| validate(&json!({"zones": [zone]}), &classes);
        for class_list in [None, Some(json!([])), Some(json!(["car", "truck"]))] {
            if let Some(list) = &class_list {
                zone["classes"] = list.clone();
            }
            let settings = checked(&zone).unwrap();
            assert_eq!(
                serde_json::to_value(&settings.zones[0].classes).unwrap(),
                class_list.unwrap_or(json!([]))
            );
            assert!(settings.ignored("car", 0.5, 0.5));
            assert!(settings.ignored("truck", 0.5, 0.5));
            assert_eq!(
                settings.ignored("person", 0.5, 0.5),
                settings.zones[0].classes.is_empty()
            );
            assert_eq!(
                settings.watched("person", 0.5, 0.5),
                !settings.zones[0].classes.is_empty()
            );
            assert!(!settings.ignored("car", 1.0, 0.5));
        }
        zone["classes"] = json!(["car", "dragon"]);
        assert_eq!(
            checked(&zone).unwrap_err(),
            "parking: unknown class \"dragon\""
        );
    }
}
