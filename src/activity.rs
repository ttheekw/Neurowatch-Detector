//! One camera's events, one per object: an object's event starts once it has
//! counted (`crate::objects`: confirmed, in the areas events need, not
//! stationary) for the minimum duration, and ends once it has not counted for
//! the cooldown. An object lost and found again where it was, before its
//! event ended, keeps that event. An event is an alert or a detection; a
//! detection becomes an alert when its object comes to make it one. Pure:
//! presence and times in, event actions out. The daemon sends them as
//! `event.start` / `event.update` / `event.end`.
use crate::objects::{same_place, Presence};
use crate::settings::DetectSettings;
use std::collections::{BTreeMap, BTreeSet};

/// How often an open event's peak score, area and zones are sent.
pub const UPDATE_INTERVAL_MS: i64 = 2000;
/// A sighting not yet long enough to report is forgotten after this gap, or
/// after the longer one slow analysis needs ([`Activity::set_patience`]).
const CANDIDATE_GAP_MS: i64 = 2000;

/// `event` numbers this camera's events, from 1 (the daemon gives each its
/// protocol number at its start).
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Start {
        event: u64,
        kind: String,
        score: f32,
        alert: bool,
    },
    Update {
        event: u64,
        peak: f32,
        /// The analysed picture `peak` was measured on, when it was known.
        peak_seq: Option<u64>,
        bbox: Option<[f32; 4]>,
        zones: Vec<String>,
        alert: bool,
    },
    End {
        event: u64,
    },
}

#[derive(Debug)]
struct Track {
    kind: String,
    /// The object it follows now ([`Presence::object`]).
    object: u64,
    /// Where that object was last.
    rect: [f32; 4],
    open: bool,
    /// Since when it has counted (not yet reported).
    first_seen_ms: i64,
    last_seen_ms: i64,
    updated_ms: i64,
    peak: f32,
    /// The picture where `peak` was first reached, when it was known.
    peak_seq: Option<u64>,
    bbox: Option<[f32; 4]>,
    zones: BTreeSet<String>,
    alert: bool,
}

#[derive(Debug)]
pub struct Activity {
    /// The objects counting lately, by event number.
    tracks: BTreeMap<u64, Track>,
    next: u64,
    min_duration_ms: i64,
    cooldown_ms: i64,
    candidate_gap_ms: i64,
    /// The time between two pictures.
    gap_ms: i64,
}

impl Activity {
    pub fn new(settings: &DetectSettings) -> Self {
        Self {
            tracks: BTreeMap::new(),
            next: 0,
            min_duration_ms: (settings.min_duration_sec * 1000.0) as i64,
            cooldown_ms: (settings.cooldown_sec * 1000.0) as i64,
            candidate_gap_ms: CANDIDATE_GAP_MS,
            gap_ms: 0,
        }
    }

    /// How long the objects are followed unseen
    /// ([`crate::objects::Objects::patience_ms`]).
    pub fn set_patience(&mut self, patience_ms: i64) {
        self.candidate_gap_ms = patience_ms.max(CANDIDATE_GAP_MS);
    }

    /// The time between two pictures ([`crate::objects::Objects::gap_ms`]).
    /// Longer than the minimum duration, an object that counts has been there
    /// longer than that: waiting for one more picture would lose a passing car.
    pub fn set_gap(&mut self, gap_ms: Option<i64>) {
        self.gap_ms = gap_ms.unwrap_or(0);
    }

    /// Whether there are no pending or open events.
    pub(crate) fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// Open events of `kind`.
    pub fn open_of(&self, kind: &str) -> usize {
        self.tracks
            .values()
            .filter(|track| track.open && track.kind == kind)
            .count()
    }

    /// One analysed picture (`seq`, when known): its counting objects.
    pub fn observe(&mut self, present: &[Presence], now_ms: i64, seq: Option<u64>) -> Vec<Action> {
        let mut actions = Vec::new();
        let mut seen: BTreeSet<u64> = BTreeSet::new();
        for presence in present {
            let event = self.track_of(presence, present, &seen, now_ms);
            seen.insert(event);
            let (min_duration, gap) = (self.min_duration_ms, self.gap_ms);
            let Some(track) = self.tracks.get_mut(&event) else {
                continue;
            };
            track.object = presence.object;
            track.rect = presence.rect;
            track.last_seen_ms = now_ms;
            // A higher score names its picture; the same score again names
            // its picture only if the first one was not known.
            if presence.score > track.peak
                || (presence.score == track.peak && track.peak_seq.is_none())
            {
                track.peak = presence.score;
                track.peak_seq = seq;
            }
            track.zones.extend(presence.zones.iter().cloned());
            let upgraded = track.open && presence.alert && !track.alert;
            track.alert |= presence.alert;
            let long_enough =
                gap > min_duration || now_ms.saturating_sub(track.first_seen_ms) >= min_duration;
            if !track.open && (long_enough || presence.at_once) {
                track.open = true;
                // The event's box is its object on the picture it started on
                // (near its thumbnail's moment), not where it went later.
                track.bbox = Some(presence.rect);
                actions.push(Action::Start {
                    event,
                    kind: track.kind.clone(),
                    score: track.peak,
                    alert: track.alert,
                });
                // The first update follows at once, with what was seen so far.
                track.updated_ms = now_ms.saturating_sub(UPDATE_INTERVAL_MS);
            }
            if upgraded
                || (track.open && now_ms.saturating_sub(track.updated_ms) >= UPDATE_INTERVAL_MS)
            {
                actions.push(update(event, track));
                track.updated_ms = now_ms;
            }
        }
        let cooldown = self.cooldown_ms;
        let mut gone = Vec::new();
        for (event, track) in &self.tracks {
            if seen.contains(event) {
                continue;
            }
            let since = now_ms.saturating_sub(track.last_seen_ms);
            if track.open && since >= cooldown {
                actions.push(update(*event, track));
                actions.push(Action::End { event: *event });
                gone.push(*event);
            } else if !track.open && since > self.candidate_gap_ms {
                gone.push(*event);
            }
        }
        for event in gone {
            self.tracks.remove(&event);
        }
        actions
    }

    /// The event `presence`'s object belongs to: its own; else one whose
    /// object was lost where this one is now, not yet over; else a new one.
    fn track_of(
        &mut self,
        presence: &Presence,
        present: &[Presence],
        taken: &BTreeSet<u64>,
        now_ms: i64,
    ) -> u64 {
        if let Some((event, _)) = self
            .tracks
            .iter()
            .find(|(event, track)| track.object == presence.object && !taken.contains(event))
        {
            return *event;
        }
        let (cooldown, candidate_gap) = (self.cooldown_ms, self.candidate_gap_ms);
        let lost = |track: &Track| !present.iter().any(|other| other.object == track.object);
        let found = self
            .tracks
            .iter()
            .filter(|(event, track)| {
                !taken.contains(event)
                    && track.kind == presence.kind
                    && track.last_seen_ms < now_ms
                    && lost(track)
                    && now_ms.saturating_sub(track.last_seen_ms)
                        < if track.open { cooldown } else { candidate_gap }
                    && same_place(&track.rect, &presence.rect)
            })
            .max_by_key(|(_, track)| track.last_seen_ms)
            .map(|(event, _)| *event);
        if let Some(event) = found {
            return event;
        }
        self.next += 1;
        self.tracks.insert(
            self.next,
            Track {
                kind: presence.kind.clone(),
                object: presence.object,
                rect: presence.rect,
                open: false,
                first_seen_ms: now_ms,
                last_seen_ms: now_ms,
                updated_ms: now_ms,
                peak: 0.0,
                peak_seq: None,
                bbox: None,
                zones: BTreeSet::new(),
                alert: false,
            },
        );
        self.next
    }

    /// End every open event: on a gap in the stream, while the camera moves,
    /// when settings change and on stop.
    pub fn finish(&mut self) -> Vec<Action> {
        let mut actions = Vec::new();
        for (event, track) in &self.tracks {
            if track.open {
                actions.push(update(*event, track));
                actions.push(Action::End { event: *event });
            }
        }
        self.tracks.clear();
        actions
    }
}

fn update(event: u64, track: &Track) -> Action {
    Action::Update {
        event,
        peak: track.peak,
        peak_seq: track.peak_seq,
        bbox: track.bbox,
        zones: track.zones.iter().cloned().collect(),
        alert: track.alert,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(object: u64, kind: &str, x: f32, score: f32, alert: bool) -> Presence {
        Presence {
            object,
            kind: kind.into(),
            score,
            rect: [x, 0.2, 0.1, 0.4],
            zones: vec![],
            alert,
            at_once: false,
        }
    }

    fn person(score: f32) -> Presence {
        seen(1, "person", 0.2, score, true)
    }

    fn settings() -> DetectSettings {
        DetectSettings {
            min_duration_sec: 1.0,
            cooldown_sec: 5.0,
            ..DetectSettings::default()
        }
    }

    fn instant() -> DetectSettings {
        DetectSettings {
            min_duration_sec: 0.0,
            ..settings()
        }
    }

    fn starts(actions: &[Action]) -> Vec<u64> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Start { event, .. } => Some(*event),
                _ => None,
            })
            .collect()
    }

    fn ends(actions: &[Action]) -> Vec<u64> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::End { event } => Some(*event),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn an_object_is_reported_after_the_minimum_duration_and_ends_after_the_cooldown() {
        let settings = settings();
        let mut activity = Activity::new(&settings);
        assert!(activity.observe(&[person(0.6)], 0, None).is_empty());
        assert!(activity.observe(&[person(0.7)], 500, None).is_empty());
        let started = activity.observe(&[person(0.8)], 1000, None);
        assert_eq!(started.len(), 2);
        assert_eq!(
            started[0],
            Action::Start {
                event: 1,
                kind: "person".into(),
                score: 0.8,
                alert: true
            }
        );
        assert_eq!(activity.open_of("person"), 1);
        // Out of view, but not for long enough.
        assert!(activity.observe(&[], 4000, None).is_empty());
        let ended = activity.observe(&[], 6000, None);
        assert_eq!(ended.last(), Some(&Action::End { event: 1 }));
        assert_eq!(activity.open_of("person"), 0);
    }

    #[test]
    fn a_glimpse_shorter_than_the_minimum_is_forgotten() {
        let settings = settings();
        let mut activity = Activity::new(&settings);
        activity.observe(&[person(0.9)], 0, None);
        assert!(activity.observe(&[], 3000, None).is_empty());
        // A new sighting starts its own count.
        assert!(activity.observe(&[person(0.9)], 3500, None).is_empty());
        assert_eq!(activity.open_of("person"), 0);
    }

    #[test]
    fn each_car_on_a_busy_road_is_its_own_event() {
        // Cars keep coming, a new one before the last has gone: each is
        // reported, not folded into one long event of the first car.
        let settings = instant();
        let mut activity = Activity::new(&settings);
        let mut started = Vec::new();
        let mut ended = Vec::new();
        for step in 0..40i64 {
            let now = step * 500;
            // Car n is in view from picture 5n to 5n + 7, moving right.
            let present: Vec<Presence> = (0..8u64)
                .filter(|n| (5 * *n as i64..5 * *n as i64 + 8).contains(&step))
                .map(|n| seen(n + 1, "car", (step - 5 * n as i64) as f32 * 0.1, 0.9, true))
                .collect();
            let actions = activity.observe(&present, now, None);
            started.extend(starts(&actions));
            ended.extend(ends(&actions));
        }
        ended.extend(ends(&activity.finish()));
        assert_eq!(started.len(), 8, "eight cars, eight events");
        assert_eq!(started, ended, "each ends");
        assert!(activity.open_of("car") == 0);
    }

    #[test]
    fn two_objects_at_once_are_two_events_with_their_own_boxes() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        let actions = activity.observe(
            &[
                seen(1, "person", 0.1, 0.9, true),
                seen(2, "person", 0.7, 0.8, true),
            ],
            0,
            None,
        );
        assert_eq!(starts(&actions), [1, 2]);
        let boxes: Vec<_> = actions
            .iter()
            .filter_map(|a| match a {
                Action::Update { bbox, .. } => *bbox,
                _ => None,
            })
            .collect();
        assert_eq!(boxes, [[0.1, 0.2, 0.1, 0.4], [0.7, 0.2, 0.1, 0.4]]);
        assert_eq!(activity.open_of("person"), 2);
    }

    #[test]
    fn an_object_lost_and_found_again_where_it_was_keeps_its_event() {
        // The tracker gives an object hidden for a while a new id; found
        // where it was, before its event ended, it is the same event.
        let settings = instant();
        let mut activity = Activity::new(&settings);
        assert_eq!(
            starts(&activity.observe(&[seen(1, "car", 0.3, 0.9, true)], 0, None)),
            [1]
        );
        assert!(activity.observe(&[], 2500, None).is_empty());
        let again = activity.observe(&[seen(7, "car", 0.32, 0.9, true)], 3000, None);
        assert!(starts(&again).is_empty(), "{again:?}");
        // Elsewhere, or another class: a new event.
        let other = activity.observe(
            &[
                seen(7, "car", 0.34, 0.9, true),
                seen(8, "car", 0.85, 0.9, true),
                seen(9, "dog", 0.34, 0.9, false),
            ],
            3500,
            None,
        );
        assert_eq!(starts(&other), [2, 3]);
        assert_eq!(activity.open_of("car"), 2);
    }

    #[test]
    fn a_detection_becomes_an_alert_when_its_object_makes_it_one() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        let started = activity.observe(&[seen(1, "person", 0.2, 0.8, false)], 0, None);
        assert!(matches!(&started[0], Action::Start { alert: false, .. }));
        // Within the update interval, the upgrade is sent at once.
        let upgraded = activity.observe(&[seen(1, "person", 0.2, 0.8, true)], 500, None);
        assert!(
            matches!(upgraded.as_slice(), [Action::Update { alert: true, .. }]),
            "{upgraded:?}"
        );
        // And it stays an alert.
        let later = activity.observe(&[seen(1, "person", 0.2, 0.8, false)], 3000, None);
        assert!(matches!(
            later.as_slice(),
            [Action::Update { alert: true, .. }]
        ));
    }

    #[test]
    fn an_events_box_is_its_object_where_it_started_not_where_it_went() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        activity.observe(&[seen(1, "car", 0.1, 0.9, true)], 0, None);
        for (i, x) in [0.15, 0.2, 0.25, 0.3].into_iter().enumerate() {
            activity.observe(&[seen(1, "car", x, 0.9, true)], 2000 * (i as i64 + 1), None);
        }
        let ended = activity.finish();
        let bbox = ended.iter().find_map(|a| match a {
            Action::Update { bbox, .. } => *bbox,
            _ => None,
        });
        assert_eq!(bbox, Some([0.1, 0.2, 0.1, 0.4]));
    }

    /// Each update's score and the picture it names.
    fn peaks(actions: &[Action]) -> Vec<(f32, Option<u64>)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Update { peak, peak_seq, .. } => Some((*peak, *peak_seq)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn an_update_names_the_picture_its_peak_score_was_measured_on() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        let started = activity.observe(&[person(0.6)], 0, Some(10));
        assert_eq!(peaks(&started), [(0.6, Some(10))]);
        assert!(activity.observe(&[person(0.9)], 500, Some(11)).is_empty());
        // A later, lower score: the update still names the peak's picture.
        let later = activity.observe(&[person(0.7)], 2000, Some(12));
        assert_eq!(peaks(&later), [(0.9, Some(11))]);
        // The peak reached again: its first picture stays.
        activity.observe(&[person(0.9)], 2500, Some(13));
        let again = activity.observe(&[person(0.5)], 4000, Some(14));
        assert_eq!(peaks(&again), [(0.9, Some(11))]);
        // A higher one moves it.
        activity.observe(&[person(0.95)], 4500, Some(15));
        activity.observe(&[person(0.4)], 5000, Some(16));
        // The final update, on a picture that is not the peak's.
        let ended = activity.finish();
        assert_eq!(peaks(&ended), [(0.95, Some(15))]);
        assert_eq!(ends(&ended), [1]);
    }

    #[test]
    fn the_last_update_names_the_peaks_picture_when_the_object_is_gone() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        activity.observe(&[person(0.8)], 0, Some(1));
        activity.observe(&[person(0.6)], 500, Some(2));
        let ended = activity.observe(&[], 6000, Some(3));
        assert_eq!(peaks(&ended), [(0.8, Some(1))]);
        assert_eq!(ends(&ended), [1]);
    }

    #[test]
    fn a_peak_on_a_picture_not_known_names_none() {
        let settings = instant();
        let mut activity = Activity::new(&settings);
        assert_eq!(
            peaks(&activity.observe(&[person(0.7)], 0, None)),
            [(0.7, None)]
        );
        // The same score on a known picture names that picture.
        activity.observe(&[person(0.7)], 500, Some(5));
        // A higher score on a picture not known: none, not the older one.
        activity.observe(&[person(0.8)], 1000, None);
        activity.observe(&[person(0.8)], 1500, None);
        assert_eq!(peaks(&activity.finish()), [(0.8, None)]);
        let mut activity = Activity::new(&settings);
        activity.observe(&[person(0.7)], 0, None);
        activity.observe(&[person(0.7)], 500, Some(5));
        assert_eq!(peaks(&activity.finish()), [(0.7, Some(5))]);
    }

    #[test]
    fn extreme_timestamps_do_not_overflow() {
        let settings = settings();
        let mut activity = Activity::new(&settings);
        activity.observe(&[person(0.6)], i64::MIN, None);
        activity.observe(&[person(0.6)], i64::MAX, None);
        activity.observe(&[], i64::MAX, None);
    }

    #[test]
    fn pictures_further_apart_than_the_minimum_duration_need_no_other_one() {
        // Default minimum: 1 s.
        for (gap, starts) in [(None, 0), (Some(500), 0), (Some(1000), 0), (Some(4000), 1)] {
            let mut activity = Activity::new(&DetectSettings::default());
            activity.set_gap(gap);
            let started = activity.observe(&[person(0.9)], 4000, Some(2));
            let started = started.iter().filter(|a| matches!(a, Action::Start { .. }));
            assert_eq!(started.count(), starts, "{gap:?}");
        }
    }

    #[test]
    fn one_sure_sighting_starts_its_event_at_once_and_only_one() {
        let mut activity = Activity::new(&DetectSettings::default());
        let sure = Presence {
            at_once: true,
            ..person(0.9)
        };
        let started = activity.observe(&[sure], 0, Some(1));
        assert!(matches!(&started[0], Action::Start { .. }), "{started:?}");
        // Seen again, less sure: the same event goes on.
        let again = activity.observe(&[person(0.6)], 4000, Some(2));
        assert!(!again.iter().any(|a| matches!(a, Action::Start { .. })));
        assert_eq!(activity.open_of("person"), 1);
    }
}
