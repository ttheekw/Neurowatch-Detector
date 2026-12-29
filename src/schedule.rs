//! When a camera is analysed: always, or only at chosen times of the week.
//! Outside them nothing is decoded or analysed, and no events are sent. The
//! same file in NeuroWatch Motion and NeuroWatch Detect.
use serde::{Deserialize, Serialize};
use serde_json::json;

const DAY: u16 = 24 * 60;
/// The forms offer every quarter of an hour; nothing else is accepted, so a
/// form always shows the time that is used.
const STEP: u16 = 15;
const SECTION: &str = "When it runs";

/// A day of the week and the minute of that day, on this computer's clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moment {
    /// Monday is 0.
    pub day: u8,
    pub minute: u16,
}

impl Moment {
    /// `minutes` later on the clock.
    fn after(self, minutes: u16) -> Self {
        let total = self.minute + minutes % DAY;
        let days = minutes / DAY + total / DAY;
        Self {
            day: ((u16::from(self.day) + days) % 7) as u8,
            minute: total % DAY,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Always,
    Times,
}

/// What a day of the week does, while the camera runs at chosen times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Day {
    /// From the start time until the stop time, which may be the next morning.
    #[default]
    Times,
    AllDay,
    Off,
}

const WEEK: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// A time of day, written `HH:MM`, on a quarter of an hour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Time(u16);

impl TryFrom<String> for Time {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        (0..DAY)
            .step_by(usize::from(STEP))
            .map(Self)
            .find(|time| String::from(*time) == text)
            .ok_or_else(|| "Use a time on a quarter of an hour, such as 22:15".into())
    }
}

impl From<Time> for String {
    fn from(Time(minute): Time) -> Self {
        format!("{:02}:{:02}", minute / 60, minute % 60)
    }
}

/// A camera's settings for when it is analysed, beside its other settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Schedule {
    pub schedule: Mode,
    pub schedule_from: Time,
    pub schedule_until: Time,
    pub schedule_mon: Day,
    pub schedule_tue: Day,
    pub schedule_wed: Day,
    pub schedule_thu: Day,
    pub schedule_fri: Day,
    pub schedule_sat: Day,
    pub schedule_sun: Day,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            schedule: Mode::Always,
            schedule_from: Time(22 * 60),
            schedule_until: Time(6 * 60),
            schedule_mon: Day::Times,
            schedule_tue: Day::Times,
            schedule_wed: Day::Times,
            schedule_thu: Day::Times,
            schedule_fri: Day::Times,
            schedule_sat: Day::Times,
            schedule_sun: Day::Times,
        }
    }
}

impl Schedule {
    /// Monday first.
    fn days(&self) -> [Day; 7] {
        [
            self.schedule_mon,
            self.schedule_tue,
            self.schedule_wed,
            self.schedule_thu,
            self.schedule_fri,
            self.schedule_sat,
            self.schedule_sun,
        ]
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schedule == Mode::Times && self.days().iter().all(|day| *day == Day::Off) {
            return Err("Choose at least one day it runs on".into());
        }
        Ok(())
    }

    /// A stop at or before the start is on the next day, so the same time
    /// twice is 24 hours.
    pub fn runs_at(&self, at: Moment) -> bool {
        if self.schedule == Mode::Always {
            return true;
        }
        let days = self.days();
        let of = |day: u8| days.get(usize::from(day)).copied().unwrap_or_default();
        let (Time(from), Time(until)) = (self.schedule_from, self.schedule_until);
        let overnight = until <= from;
        let today = match of(at.day) {
            Day::AllDay => true,
            Day::Times => at.minute >= from && (overnight || at.minute < until),
            Day::Off => false,
        };
        today || overnight && at.minute < until && of((at.day + 6) % 7) == Day::Times
    }

    /// While it does not run at `at`: until when, for people. A clock that
    /// can't be read (`None`) never stops the analysis.
    pub fn paused(&self, at: Option<Moment>) -> Option<String> {
        let at = at?;
        if self.runs_at(at) {
            return None;
        }
        let start = (1..=7 * DAY).find(|minutes| self.runs_at(at.after(*minutes)));
        Some(match start {
            Some(minutes) => {
                let then = at.after(minutes);
                let time = String::from(Time(then.minute));
                match WEEK.get(usize::from(then.day)) {
                    Some(name) if minutes >= DAY => format!("Paused until {name} {time}"),
                    _ => format!("Paused until {time}"),
                }
            }
            None => "Paused: no times to run".into(),
        })
    }
}

/// The settings' keys in the order the form shows them; the days are last.
pub const KEYS: [&str; 10] = [
    "schedule",
    "schedule_from",
    "schedule_until",
    "schedule_mon",
    "schedule_tue",
    "schedule_wed",
    "schedule_thu",
    "schedule_fri",
    "schedule_sat",
    "schedule_sun",
];

/// Add the settings to a binding's JSON Schema: its `properties`, and its
/// `x-nw-order` at the end. Drop-downs only: every NeuroWatch app draws them
/// well inside a folded section.
pub fn describe(schema: &mut serde_json::Value) {
    let times: Vec<String> = (0..DAY)
        .step_by(usize::from(STEP))
        .map(|minute| Time(minute).into())
        .collect();
    let mut fields = vec![
        json!({"enum": ["always", "times"], "default": "always",
               "x-nw-labels": {"always": "Always", "times": "Only at chosen times"},
               "title": "Run", "x-nw-section": SECTION,
               "description": "For this camera only. Outside its times it is not analysed: no events, no alerts, no boxes, and nearly no processing. Recording goes on, and a camera that keeps only events keeps all its video meanwhile. The settings below are used with Only at chosen times."}),
        json!({"enum": times, "default": "22:00", "title": "From", "x-nw-section": SECTION,
               "description": "When it starts, on the clock of the computer this plugin runs on."}),
        json!({"enum": times, "default": "06:00", "title": "Until", "x-nw-section": SECTION,
               "description": "When it stops. Earlier than the start means the next morning: 22:00 until 06:00 on Friday ends on Saturday at 06:00."}),
    ];
    fields.extend(WEEK.map(|day| {
        json!({"enum": ["times", "all_day", "off"], "default": "times",
               "x-nw-labels": {"times": "At these times", "all_day": "All day", "off": "Off"},
               "title": day, "x-nw-section": SECTION})
    }));
    if let Some(properties) = schema["properties"].as_object_mut() {
        for (key, field) in KEYS.into_iter().zip(fields) {
            properties.insert(key.into(), field);
        }
    }
    if let Some(order) = schema["x-nw-order"].as_array_mut() {
        order.extend(KEYS.map(|key| json!(key)));
    }
}

/// Now on this computer's clock, daylight saving included; `None` when it
/// can't be read.
#[cfg(unix)]
pub fn now() -> Option<Moment> {
    let mut parts = std::mem::MaybeUninit::<libc::tm>::uninit();
    // SAFETY: `time` accepts a null pointer; `tzset` takes nothing (it lets a
    // changed time zone be noticed); `localtime_r` fills `parts` or returns null.
    let parts = unsafe {
        let at = libc::time(std::ptr::null_mut());
        tzset();
        if libc::localtime_r(&at, parts.as_mut_ptr()).is_null() {
            return None;
        }
        parts.assume_init()
    };
    Some(Moment {
        day: u8::try_from((parts.tm_wday + 6) % 7).ok()?,
        minute: u16::try_from(parts.tm_hour * 60 + parts.tm_min).ok()?,
    })
}

#[cfg(unix)]
extern "C" {
    fn tzset();
}

/// Now on this computer's clock, daylight saving included.
#[cfg(windows)]
pub fn now() -> Option<Moment> {
    let mut parts = std::mem::MaybeUninit::<windows_sys::Win32::Foundation::SYSTEMTIME>::uninit();
    // SAFETY: `GetLocalTime` fills the structure it is given.
    let parts = unsafe {
        windows_sys::Win32::System::SystemInformation::GetLocalTime(parts.as_mut_ptr());
        parts.assume_init()
    };
    Some(Moment {
        day: u8::try_from((parts.wDayOfWeek + 6) % 7).ok()?,
        minute: parts.wHour * 60 + parts.wMinute,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(day: u8, hour: u16, minute: u16) -> Moment {
        Moment {
            day,
            minute: hour * 60 + minute,
        }
    }

    fn schedule(value: serde_json::Value) -> Schedule {
        let schedule: Schedule = serde_json::from_value(value).unwrap();
        schedule.validate().unwrap();
        schedule
    }

    #[test]
    fn a_camera_without_times_always_runs() {
        let always = schedule(json!({}));
        assert_eq!(always, Schedule::default());
        for day in 0..7 {
            assert!((0..DAY).all(|minute| always.runs_at(Moment { day, minute })));
        }
        // The times are there to be chosen, and unused until they are.
        assert!(schedule(json!({"schedule_mon": "off"})).runs_at(at(0, 12, 0)));
    }

    #[test]
    fn a_night_runs_into_the_next_morning_of_the_days_it_starts_on() {
        let nights = schedule(json!({
            "schedule": "times", "schedule_from": "22:00", "schedule_until": "06:00",
            "schedule_mon": "off", "schedule_tue": "off", "schedule_wed": "off",
            "schedule_thu": "off", "schedule_sat": "off"
        }));
        for (moment, runs) in [
            (at(4, 21, 59), false),
            (at(4, 22, 0), true),
            (at(5, 5, 59), true),
            (at(5, 6, 0), false),
            (at(5, 22, 0), false),
            (at(6, 5, 0), false),
            (at(6, 23, 0), true),
            (at(0, 3, 0), true), // Sunday's night, over the end of the week
            (at(0, 6, 0), false),
        ] {
            assert_eq!(nights.runs_at(moment), runs, "{moment:?}");
        }
    }

    #[test]
    fn weekday_nights_and_the_whole_weekend_fit_in_one_camera() {
        let office = schedule(json!({
            "schedule": "times", "schedule_from": "18:00", "schedule_until": "08:00",
            "schedule_sat": "all_day", "schedule_sun": "all_day"
        }));
        assert!(!office.runs_at(at(0, 12, 0)));
        assert!(office.runs_at(at(4, 18, 0)));
        for day in [5, 6] {
            assert!((0..DAY).all(|minute| office.runs_at(Moment { day, minute })));
        }
        // The weekend ends at midnight.
        assert!(!office.runs_at(at(0, 0, 0)));
    }

    #[test]
    fn a_time_within_the_day_stays_within_it() {
        let work = schedule(json!({
            "schedule": "times", "schedule_from": "08:00", "schedule_until": "17:30",
            "schedule_sun": "off"
        }));
        for (moment, runs) in [
            (at(0, 7, 59), false),
            (at(0, 8, 0), true),
            (at(0, 17, 29), true),
            (at(0, 17, 30), false),
            (at(1, 0, 0), false),
            (at(6, 12, 0), false),
        ] {
            assert_eq!(work.runs_at(moment), runs, "{moment:?}");
        }
        // Until midnight.
        let evening = schedule(json!({
            "schedule": "times", "schedule_from": "18:00", "schedule_until": "00:00"
        }));
        assert!(evening.runs_at(at(0, 23, 59)) && !evening.runs_at(at(1, 0, 0)));
    }

    #[test]
    fn the_same_time_twice_is_24_hours_from_it() {
        let day = schedule(json!({
            "schedule": "times", "schedule_from": "09:00", "schedule_until": "09:00",
            "schedule_mon": "off", "schedule_wed": "off", "schedule_thu": "off",
            "schedule_fri": "off", "schedule_sat": "off", "schedule_sun": "off"
        }));
        let minutes = (0..7 * DAY)
            .filter(|minutes| day.runs_at(at(0, 0, 0).after(*minutes)))
            .count();
        assert_eq!(minutes, usize::from(DAY));
        assert!(
            !day.runs_at(at(1, 8, 59)) && day.runs_at(at(1, 9, 0)) && day.runs_at(at(2, 8, 59))
        );
    }

    #[test]
    fn a_pause_says_until_when() {
        let nights = schedule(json!({
            "schedule": "times", "schedule_from": "22:15", "schedule_until": "06:00",
            "schedule_tue": "off", "schedule_wed": "off", "schedule_thu": "off",
            "schedule_fri": "off", "schedule_sat": "off", "schedule_sun": "off"
        }));
        let text = |moment| nights.paused(Some(moment));
        assert_eq!(text(at(0, 12, 0)).as_deref(), Some("Paused until 22:15"));
        assert_eq!(text(at(0, 22, 15)), None);
        assert_eq!(
            text(at(1, 6, 0)).as_deref(),
            Some("Paused until Monday 22:15")
        );
        // Less than a day away needs no day, also over midnight.
        assert_eq!(text(at(6, 23, 0)).as_deref(), Some("Paused until 22:15"));
        assert_eq!(
            nights.paused(None),
            None,
            "an unreadable clock never stops it"
        );
    }

    #[test]
    fn times_that_cannot_be_used_are_refused() {
        let mut none = json!({"schedule": "times"});
        for key in &KEYS[3..] {
            none[*key] = json!("off");
        }
        let none: Schedule = serde_json::from_value(none).unwrap();
        assert!(none.validate().is_err());
        for bad in ["24:00", "9:00", "22:05", "", "-1:00", "22:00:00"] {
            assert!(
                serde_json::from_value::<Schedule>(json!({"schedule_from": bad})).is_err(),
                "{bad:?}"
            );
        }
        assert!(serde_json::from_value::<Schedule>(json!({"schedule_mon": "maybe"})).is_err());
    }

    #[test]
    fn the_form_offers_what_is_accepted_and_starts_at_the_defaults() {
        let mut schema = json!({"x-nw-order": ["first"], "properties": {}});
        describe(&mut schema);
        assert_eq!(schema["x-nw-order"].as_array().unwrap().len(), 11);
        let saved = serde_json::to_value(Schedule::default()).unwrap();
        for key in KEYS {
            let field = &schema["properties"][key];
            assert_eq!(field["default"], saved[key], "{key}");
            assert_eq!(field["x-nw-section"], SECTION, "{key}");
            for choice in field["enum"].as_array().unwrap() {
                serde_json::from_value::<Schedule>(json!({key: choice})).unwrap();
            }
        }
        assert_eq!(saved.as_object().unwrap().len(), KEYS.len());
        let times = schema["properties"]["schedule_from"]["enum"]
            .as_array()
            .unwrap();
        assert_eq!(times.len(), 96);
    }

    #[test]
    fn this_computers_clock_is_read() {
        let now = now().unwrap();
        assert!(now.day < 7 && now.minute < DAY);
    }
}
