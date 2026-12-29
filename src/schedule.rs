//! When a camera is analysed: always, or only at chosen times of the week.
//! Outside them nothing is decoded or analysed, and no events are sent. The
//! same file in NeuroWatch Motion and NeuroWatch Detect.
use serde::{Deserialize, Serialize};
use serde_json::json;

const DAY: u16 = 24 * 60;
/// As many windows as a camera's recording schedule may have.
const MAX_WINDOWS: usize = 64;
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

const WEEK: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

/// A time of day, written `HH:MM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Time(u16);

impl TryFrom<String> for Time {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        (0..DAY)
            .map(Self)
            .find(|time| String::from(*time) == text)
            .ok_or_else(|| "Use a time such as 22:15".into())
    }
}

impl From<Time> for String {
    fn from(Time(minute): Time) -> Self {
        format!("{:02}:{:02}", minute / 60, minute % 60)
    }
}

/// A part of the week it runs in, as a camera's recording schedule has them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    /// The days it starts on, Monday being 0.
    pub days: Vec<u8>,
    pub start: Time,
    /// Before the start: on the next day. The same: the whole day.
    pub end: Time,
}

impl Window {
    fn covers(&self, at: Moment) -> bool {
        let (Time(start), Time(end)) = (self.start, self.end);
        let today = self.days.contains(&at.day);
        if start == end {
            today
        } else if start < end {
            today && (start..end).contains(&at.minute)
        } else {
            today && at.minute >= start
                || at.minute < end && self.days.contains(&((at.day + 6) % 7))
        }
    }
}

/// A camera's setting for when it is analysed, beside its other settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Schedule {
    /// None: always.
    pub run_windows: Vec<Window>,
}

impl Schedule {
    pub fn validate(&self) -> Result<(), String> {
        if self.run_windows.len() > MAX_WINDOWS {
            return Err(format!("Use at most {MAX_WINDOWS} times to run"));
        }
        for Window { days, .. } in &self.run_windows {
            let repeated = days.iter().enumerate().any(|(i, d)| days[..i].contains(d));
            if days.is_empty() || repeated || days.iter().any(|day| *day > 6) {
                return Err("Choose the days of each time to run, once each".into());
            }
        }
        Ok(())
    }

    pub fn runs_at(&self, at: Moment) -> bool {
        self.run_windows.is_empty() || self.run_windows.iter().any(|window| window.covers(at))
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
            None => "Paused".into(),
        })
    }
}

const KEY: &str = "run_windows";

/// Add the setting to a binding's JSON Schema: its `properties`, and its
/// `x-nw-order` at the end. `nw:week` is a week to paint, like a camera's
/// recording schedule; an app that does not know it leaves the setting alone.
pub fn describe(schema: &mut serde_json::Value) {
    if let Some(properties) = schema["properties"].as_object_mut() {
        properties.insert(
            KEY.into(),
            json!({
                "type": "array", "x-nw-widget": "nw:week", "default": [], "maxItems": MAX_WINDOWS,
                "title": "Weekly schedule", "x-nw-section": SECTION,
                "description": "For this camera only, on the clock of the computer this plugin runs on. While paused there are no events, alerts or boxes, and nearly no processing. Recording goes on, and a camera that keeps only events keeps all its video meanwhile.",
                "items": {"type": "object", "required": ["days", "start", "end"], "properties": {
                    "days": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 6}},
                    "start": {"type": "string"},
                    "end": {"type": "string"}
                }}
            }),
        );
    }
    if let Some(order) = schema["x-nw-order"].as_array_mut() {
        order.push(json!(KEY));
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

    /// Runs in those windows of (days, start, end).
    fn windows(windows: &[(&[u8], &str, &str)]) -> Schedule {
        let windows: Vec<_> = windows
            .iter()
            .map(|(days, start, end)| json!({"days": days, "start": start, "end": end}))
            .collect();
        schedule(json!({ KEY: windows }))
    }

    #[test]
    fn a_camera_without_times_always_runs() {
        let always = schedule(json!({}));
        assert_eq!(always, Schedule::default());
        for day in 0..7 {
            assert!((0..DAY).all(|minute| always.runs_at(Moment { day, minute })));
        }
    }

    #[test]
    fn a_night_runs_into_the_next_morning_of_the_days_it_starts_on() {
        let nights = windows(&[(&[4, 6], "22:00", "06:00")]);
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
    fn painted_nights_and_a_whole_weekend_run_together() {
        // As the apps save what is painted: each day's parts, up to midnight.
        let office = windows(&[
            (&[0, 1, 2, 3, 4], "00:00", "08:00"),
            (&[0, 1, 2, 3, 4], "18:00", "00:00"),
            (&[5, 6], "00:00", "00:00"),
        ]);
        for (moment, runs) in [
            (at(0, 7, 59), true),
            (at(0, 8, 0), false),
            (at(0, 12, 0), false),
            (at(4, 18, 0), true),
            (at(4, 23, 59), true),
        ] {
            assert_eq!(office.runs_at(moment), runs, "{moment:?}");
        }
        for day in [5, 6] {
            assert!((0..DAY).all(|minute| office.runs_at(Moment { day, minute })));
        }
    }

    #[test]
    fn a_time_within_the_day_stays_within_it_to_the_minute() {
        let work = windows(&[(&[0, 1], "08:05", "17:30")]);
        for (moment, runs) in [
            (at(0, 8, 4), false),
            (at(0, 8, 5), true),
            (at(0, 17, 29), true),
            (at(0, 17, 30), false),
            (at(1, 0, 0), false),
            (at(2, 12, 0), false),
        ] {
            assert_eq!(work.runs_at(moment), runs, "{moment:?}");
        }
        let evening = windows(&[(&[0], "18:00", "00:00")]);
        assert!(evening.runs_at(at(0, 23, 59)) && !evening.runs_at(at(1, 0, 0)));
        assert!(!evening.runs_at(at(0, 0, 0)));
    }

    #[test]
    fn a_pause_says_until_when() {
        let nights = windows(&[(&[0], "22:15", "06:00")]);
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
        let read = |days: serde_json::Value, start: &str, count: usize| {
            let window = json!({"days": days, "start": start, "end": "06:00"});
            serde_json::from_value::<Schedule>(json!({ KEY: vec![window; count] }))
                .map_err(|e| e.to_string())
                .and_then(|schedule| schedule.validate())
        };
        read(json!([0, 6]), "22:00", 64).unwrap();
        for days in [json!([]), json!([7]), json!([1, 1]), json!([-1])] {
            assert!(read(days.clone(), "22:00", 1).is_err(), "{days}");
        }
        for start in ["24:00", "9:00", "22:60", "", "-1:00", "22:00:00"] {
            assert!(read(json!([0]), start, 1).is_err(), "{start:?}");
        }
        assert!(read(json!([0]), "22:00", 65).is_err());
    }

    #[test]
    fn the_form_starts_at_the_defaults() {
        let mut schema = json!({"x-nw-order": ["first"], "properties": {}});
        describe(&mut schema);
        assert_eq!(schema["x-nw-order"], json!(["first", KEY]));
        let saved = serde_json::to_value(Schedule::default()).unwrap();
        assert_eq!(saved, json!({ KEY: schema["properties"][KEY]["default"] }));
    }

    #[test]
    fn this_computers_clock_is_read() {
        let now = now().unwrap();
        assert!(now.day < 7 && now.minute < DAY);
    }
}
