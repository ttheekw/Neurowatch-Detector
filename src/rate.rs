//! Whether a camera is analysed as often as its settings ask at least.
//!
//! The rate is an average over [`WINDOW`], so one slow picture or a change of
//! picture source is no warning. The apps know the warning by its first word,
//! `Slow: `, and show the camera as a warning instead of "Running".
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

const WINDOW: Duration = Duration::from_secs(30);
/// Without video for longer than this, the rate is measured anew.
const IDLE: Duration = Duration::from_secs(10);
/// A rate this close to the minimum still counts as reaching it: a camera's
/// pictures never come at exactly their nominal rate.
const REACHED: f32 = 0.9;
/// A warning ends a little above where it starts, so it does not flicker.
const RECOVERED: f32 = 0.95;

#[derive(Default)]
pub struct RateWatch {
    pictures: VecDeque<Instant>,
    since: Option<Instant>,
    /// Waiting for video since then.
    idle: Option<Instant>,
    low: bool,
}

impl RateWatch {
    /// A picture was analysed.
    pub fn note(&mut self, now: Instant) {
        self.since.get_or_insert(now);
        self.idle = None;
        self.pictures.push_back(now);
        self.forget_old(now);
    }

    /// No video to analyse now. A moment of it, as when the pictures come from
    /// another decoder, does not hide a warning for the next half minute.
    pub fn idle(&mut self, now: Instant) {
        let since = *self.idle.get_or_insert(now);
        if now.saturating_duration_since(since) >= IDLE {
            self.reset();
        }
    }

    /// Nothing is analysed on purpose: measure anew.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The warning while fewer than `minimum` pictures a second are analysed
    /// (0: never). `advice`: what makes this plugin faster.
    pub fn warning(&mut self, minimum: f32, advice: &str, now: Instant) -> Option<String> {
        self.forget_old(now);
        let measured = self
            .since
            .is_some_and(|since| now.saturating_duration_since(since) >= WINDOW);
        if minimum <= 0.0 || !measured {
            self.low = false;
            return None;
        }
        let rate = self.pictures.len() as f32 / WINDOW.as_secs_f32();
        self.low = rate < minimum * if self.low { RECOVERED } else { REACHED };
        self.low.then(|| {
            format!(
                "Slow: {} pictures a second, below the minimum of {} set for this camera. {advice}",
                short(rate),
                short(minimum)
            )
        })
    }

    fn forget_old(&mut self, now: Instant) {
        while self
            .pictures
            .front()
            .is_some_and(|at| now.saturating_duration_since(*at) > WINDOW)
        {
            self.pictures.pop_front();
        }
    }
}

/// The warning before what else there is to say.
pub fn with_notes(warning: Option<String>, notes: Option<&str>) -> Option<String> {
    match (warning, notes) {
        (Some(warning), Some(notes)) => Some(format!("{warning}; {notes}")),
        (warning, notes) => warning.or_else(|| notes.map(str::to_owned)),
    }
}

/// `2`, `0.3`, `0.05`: as few digits as say something.
fn short(rate: f32) -> String {
    let text = if rate >= 0.1 || rate == 0.0 {
        format!("{rate:.1}")
    } else {
        format!("{rate:.2}")
    };
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pictures every `gap_ms` for `seconds`, then the warning.
    fn after(watch: &mut RateWatch, start: Instant, gap_ms: u64, seconds: u64) -> Instant {
        let mut at = start;
        while at < start + Duration::from_secs(seconds) {
            watch.note(at);
            at += Duration::from_millis(gap_ms);
        }
        at
    }

    #[test]
    fn a_camera_analysed_too_seldom_is_reported_after_half_a_minute() {
        let (mut watch, start) = (RateWatch::default(), Instant::now());
        let early = after(&mut watch, start, 4000, 20);
        assert_eq!(watch.warning(1.0, "Help.", early), None, "too early to say");
        let later = after(&mut watch, early, 4000, 40);
        assert_eq!(
            watch.warning(1.0, "Help.", later).as_deref(),
            Some("Slow: 0.2 pictures a second, below the minimum of 1 set for this camera. Help.")
        );
        assert_eq!(watch.warning(0.0, "Help.", later), None, "0 never warns");
        assert_eq!(watch.warning(0.2, "Help.", later), None);
        // Quick again: the warning ends once the slow time has passed.
        let quick = after(&mut watch, later, 500, 40);
        assert_eq!(watch.warning(1.0, "Help.", quick), None);
    }

    #[test]
    fn the_nominal_rate_counts_as_reached_and_a_pause_measures_anew() {
        let (mut watch, start) = (RateWatch::default(), Instant::now());
        let end = after(&mut watch, start, 204, 60);
        assert_eq!(watch.warning(5.0, "", end), None);
        watch.reset();
        assert_eq!(watch.warning(5.0, "", end + WINDOW), None);
        // Pictures that stop altogether are too few as well.
        watch.note(end);
        assert!(watch.warning(5.0, "", end + WINDOW * 2).is_some());
    }

    #[test]
    fn a_moment_without_video_keeps_the_warning_and_an_outage_does_not() {
        let (mut watch, start) = (RateWatch::default(), Instant::now());
        let end = after(&mut watch, start, 4000, 60);
        watch.idle(end);
        watch.idle(end + Duration::from_secs(2));
        assert!(watch.warning(1.0, "", end).is_some());
        watch.idle(end + IDLE);
        assert_eq!(watch.warning(1.0, "", end + IDLE), None);
    }

    #[test]
    fn the_warning_comes_before_other_notes() {
        let slow = || Some("Slow: x.".to_owned());
        assert_eq!(
            with_notes(slow(), Some("a")).as_deref(),
            Some("Slow: x.; a")
        );
        assert_eq!(with_notes(None, Some("a")).as_deref(), Some("a"));
        assert_eq!(with_notes(slow(), None), slow());
        assert_eq!(with_notes(None, None), None);
    }
}
