use super::*;
use crate::detector::tests::found;
use crate::settings::{ClassChoice, SizeLimit, ZoneKind};

const STEP: i64 = 500; // 2 pictures a second

fn person_at(x: f32, score: f32) -> Detection {
    found(0, "person", score, [x, 0.3, 0.05, 0.3])
}

fn car_at(x: f32, score: f32) -> Detection {
    found(2, "car", score, [x, 0.5, 0.2, 0.15])
}

fn area(id: &str, x0: f32, x1: f32) -> Zone {
    Zone {
        id: id.into(),
        name: String::new(),
        kind: ZoneKind::Include,
        points: vec![[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]],
        classes: vec![],
        size_limits: vec![],
        frames: 1,
        loiter_sec: 0.0,
        min_speed_kmh: 0.0,
        sides_m: [0.0; 4],
        events: true,
        alerts: true,
    }
}

fn settings(zones: Vec<Zone>) -> DetectSettings {
    DetectSettings {
        classes: vec![ClassChoice::new("person", 50), ClassChoice::new("car", 50)],
        zones,
        ..DetectSettings::default()
    }
}

/// Feed `pictures` (each a list of detections) from `from_ms`, `STEP` apart;
/// the presence after each.
fn run(
    objects: &mut Objects,
    settings: &DetectSettings,
    from_ms: i64,
    pictures: &[Vec<Detection>],
) -> Vec<Vec<Presence>> {
    pictures
        .iter()
        .enumerate()
        .map(|(i, detections)| {
            let now = from_ms + i as i64 * STEP;
            let kept = crate::detector::keep(detections.clone(), settings);
            objects.observe(&kept, settings, now);
            objects.presence(settings, now)
        })
        .collect()
}

fn kinds(presence: &[Presence]) -> Vec<&str> {
    presence.iter().map(|p| p.kind.as_str()).collect()
}

#[test]
fn one_sure_sighting_is_not_enough_the_median_must_reach_confirm() {
    let s = settings(vec![]);
    let mut objects = Objects::new();
    // Median of [0, 0, 0.9] is 0; of [0, 0.8, 0.9] is 0.8 >= 70%.
    let seen = run(
        &mut objects,
        &s,
        0,
        &[vec![person_at(0.1, 0.9)], vec![person_at(0.1, 0.8)]],
    );
    assert!(seen[0].is_empty(), "one sighting does not count");
    assert_eq!(kinds(&seen[1]), ["person"]);
    // Then weak sightings do not make it doubtful again.
    let later = run(
        &mut objects,
        &s,
        1000,
        &[vec![person_at(0.1, 0.55)], vec![person_at(0.1, 0.5)]],
    );
    assert_eq!(kinds(&later[1]), ["person"]);
}

#[test]
fn sightings_that_never_reach_confirm_never_count() {
    let s = settings(vec![]);
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.6)]; 8]);
    assert!(seen.iter().all(|p| p.is_empty()));
}

#[test]
fn each_object_keeps_its_own_identity_as_it_moves() {
    let s = settings(vec![]);
    let mut objects = Objects::new();
    let pictures: Vec<Vec<Detection>> = (0..5)
        .map(|i| {
            vec![
                person_at(0.1 + 0.01 * i as f32, 0.9),
                person_at(0.7 - 0.01 * i as f32, 0.9),
            ]
        })
        .collect();
    run(&mut objects, &s, 0, &pictures);
    let mut ids: Vec<u64> = objects.seen().map(|o| o.id).collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        vec![1, 2],
        "two people, two ids, kept over five pictures"
    );
}

#[test]
fn an_object_must_stand_in_an_area_for_its_pictures_in_a_row() {
    let s = settings(vec![Zone {
        frames: 3,
        ..area("road", 0.0, 0.5)
    }]);
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.9)]; 4]);
    assert!(seen[1].is_empty(), "two pictures in the area");
    assert_eq!(kinds(&seen[2]), ["person"], "the third in a row");
    assert_eq!(seen[2][0].zones, vec!["road".to_owned()]);
}

#[test]
fn an_object_must_stay_in_a_loitering_area_for_its_time() {
    let s = settings(vec![Zone {
        loiter_sec: 2.0,
        ..area("door", 0.0, 0.5)
    }]);
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.9)]; 6]);
    assert!(seen[3].is_empty(), "1.5 s");
    assert_eq!(kinds(&seen[4]), ["person"], "2 s");
}

#[test]
fn with_an_events_area_only_objects_that_entered_one_count_even_after_leaving_it() {
    let s = settings(vec![area("road", 0.0, 0.5)]);
    let mut objects = Objects::new();
    let outside = run(&mut objects, &s, 0, &vec![vec![person_at(0.7, 0.9)]; 4]);
    assert!(outside.iter().all(|p| p.is_empty()), "never in the area");
    // Walks out of the area (it stands at x + 0.025): in on the first three.
    let mut objects = Objects::new();
    let path: Vec<Vec<Detection>> = [0.35, 0.4, 0.45, 0.5, 0.55]
        .iter()
        .map(|x| vec![person_at(*x, 0.9)])
        .collect();
    let crossed = run(&mut objects, &s, 0, &path);
    assert_eq!(
        kinds(&crossed[4]),
        ["person"],
        "entered the area, then left it"
    );
    assert_eq!(objects.seen().count(), 1, "one person all along");
}

#[test]
fn an_area_not_needed_for_events_does_not_hold_them_back() {
    let s = settings(vec![Zone {
        events: false,
        ..area("road", 0.0, 0.5)
    }]);
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.7, 0.9)]; 3]);
    assert_eq!(kinds(&seen[2]), ["person"]);
}

#[test]
fn alerts_need_an_alert_class_and_an_alert_area() {
    // Default alert classes: person and car.
    let mut s = settings(vec![Zone {
        events: false,
        ..area("gate", 0.0, 0.3)
    }]);
    s.classes.push(ClassChoice::new("dog", 50));
    let mut objects = Objects::new();
    let dog = |x: f32| found(16, "dog", 0.9, [x, 0.4, 0.1, 0.1]);
    let seen = run(
        &mut objects,
        &s,
        0,
        &[vec![dog(0.1)], vec![dog(0.1)], vec![dog(0.1)]],
    );
    assert_eq!(kinds(&seen[2]), ["dog"]);
    assert!(
        !seen[2][0].alert,
        "a dog: a detection, even in the alert area"
    );
    // A person walks into the alert area (it stands at x + 0.025) and out again.
    let mut objects = Objects::new();
    let path: Vec<Vec<Detection>> = [0.45, 0.4, 0.35, 0.25, 0.3, 0.4]
        .iter()
        .map(|x| vec![person_at(*x, 0.9)])
        .collect();
    let seen = run(&mut objects, &s, 0, &path);
    assert!(!seen[2][0].alert, "outside the alert area: a detection");
    assert!(seen[3][0].alert, "in it: an alert");
    assert!(seen[5][0].alert, "and still one after leaving it");
}

#[test]
fn a_stationary_object_stops_counting_and_counts_again_when_it_moves() {
    let s = DetectSettings {
        stationary_after_sec: 2.0,
        ..settings(vec![])
    };
    let mut objects = Objects::new();
    let parked = run(&mut objects, &s, 0, &vec![vec![car_at(0.4, 0.9)]; 6]);
    assert_eq!(kinds(&parked[2]), ["car"], "1 s still");
    assert!(parked[4].is_empty(), "2 s still: stationary");
    let moving = run(&mut objects, &s, 3000, &[vec![car_at(0.5, 0.9)]]);
    assert_eq!(kinds(&moving[0]), ["car"], "drives off");
}

#[test]
fn a_loitering_area_keeps_a_still_person_but_a_still_car_only_for_its_time() {
    let s = DetectSettings {
        stationary_after_sec: 1.0,
        ..settings(vec![Zone {
            loiter_sec: 2.0,
            ..area("drive", 0.0, 1.0)
        }])
    };
    // Moves for 2.5 s (the loitering time is met at 2 s), then stops for 3 s.
    let path = |at: fn(f32, f32) -> Detection| -> Vec<Vec<Detection>> {
        (0..12)
            .map(|i| vec![at(0.1 + 0.02 * (i.min(5)) as f32, 0.9)])
            .collect()
    };
    let mut objects = Objects::new();
    let person = run(&mut objects, &s, 0, &path(person_at));
    assert!(
        person[3].is_empty(),
        "1.5 s: not yet in the area for its time"
    );
    assert_eq!(kinds(&person[4]), ["person"], "2 s");
    assert_eq!(
        kinds(&person[11]),
        ["person"],
        "standing still in it for 3 s: still there"
    );
    let mut objects = Objects::new();
    let car = run(&mut objects, &s, 0, &path(car_at));
    assert_eq!(kinds(&car[5]), ["car"], "moving after its loitering time");
    assert!(
        car[8].is_empty(),
        "parked for over 1 s after its loitering time: it ends"
    );
}

#[test]
fn an_area_for_cars_only_does_not_count_a_person() {
    let s = settings(vec![Zone {
        classes: vec!["car".into()],
        ..area("road", 0.0, 1.0)
    }]);
    let mut objects = Objects::new();
    let seen = run(
        &mut objects,
        &s,
        0,
        &vec![vec![person_at(0.3, 0.9), car_at(0.5, 0.9)]; 3],
    );
    assert_eq!(kinds(&seen[2]), ["car"]);
}

fn person_sizes(min_size: f32, max_size: f32) -> Vec<SizeLimit> {
    vec![SizeLimit {
        id: "person".into(),
        min_size,
        max_size,
        confidence: 0,
        confirm: 0,
    }]
}

fn person_sureness(confidence: u8, confirm: u8) -> Vec<SizeLimit> {
    vec![SizeLimit {
        confidence,
        confirm,
        ..person_sizes(0.0, 100.0).remove(0)
    }]
}

/// The areas a person at `x` counted in on each of six pictures at `score`.
fn six_pictures(s: &DetectSettings, x: f32, score: f32) -> Vec<Vec<Vec<String>>> {
    run(
        &mut Objects::new(),
        s,
        0,
        &vec![vec![person_at(x, score)]; 6],
    )
    .into_iter()
    .map(|seen| seen.into_iter().map(|p| p.zones).collect())
    .collect()
}

#[test]
fn an_area_can_accept_less_sure_sightings_than_the_camera() {
    let s = settings(vec![Zone {
        size_limits: person_sureness(30, 35),
        events: false,
        alerts: false,
        ..area("far", 0.0, 0.4)
    }]);
    // 40%: under the camera's 50%, enough for the area once confirmed there.
    let inside = six_pictures(&s, 0.1, 0.4);
    assert!(inside[0].is_empty(), "one sighting confirms nothing");
    assert_eq!(inside[5], [["far"]]);
    // The same sighting elsewhere, and a weaker one in the area, do not count.
    assert!(six_pictures(&s, 0.7, 0.4).iter().all(Vec::is_empty));
    assert!(six_pictures(&s, 0.1, 0.25).iter().all(Vec::is_empty));
}

#[test]
fn an_area_can_need_surer_sightings_than_the_camera() {
    let s = settings(vec![Zone {
        size_limits: person_sureness(80, 85),
        ..area("busy", 0.0, 0.4)
    }]);
    assert!(six_pictures(&s, 0.1, 0.75).iter().all(Vec::is_empty));
    // Over its confidence, never confirmed there.
    assert!(six_pictures(&s, 0.1, 0.82).iter().all(Vec::is_empty));
    assert_eq!(six_pictures(&s, 0.1, 0.9)[5], [["busy"]]);
}

#[test]
fn a_weak_sighting_does_not_restart_the_time_in_a_stricter_area() {
    let s = settings(vec![Zone {
        size_limits: person_sureness(80, 80),
        loiter_sec: 2.0,
        ..area("busy", 0.0, 0.4)
    }]);
    let scores = [0.9, 0.9, 0.6, 0.9, 0.9, 0.6];
    let pictures: Vec<_> = scores.map(|score| vec![person_at(0.1, score)]).into();
    let seen = run(&mut Objects::new(), &s, 0, &pictures);
    assert!(seen[3].is_empty(), "1.5 s");
    assert_eq!(seen[4][0].zones, ["busy"], "2 s, whatever happened between");
    // It has entered the area; this sighting itself is not in it.
    assert!(seen[5].iter().all(|p| p.zones.is_empty()));
}

#[test]
fn distant_and_near_areas_can_allow_smaller_and_larger_boxes_than_the_camera() {
    let mut s = settings(vec![
        Zone {
            size_limits: person_sizes(0.5, 2.0),
            ..area("gate", 0.0, 0.4)
        },
        Zone {
            size_limits: person_sizes(3.0, 10.0),
            ..area("drive", 0.6, 1.0)
        },
    ]);
    s.classes[0].min_size = 2.0;
    s.classes[0].max_size = 4.0;
    // Identical 1.5% boxes, one in each area and one outside.
    let small = vec![
        person_at(0.1, 0.9),
        person_at(0.7, 0.9),
        person_at(0.45, 0.9),
    ];
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &[small.clone(), small]);
    assert_eq!(objects.seen().count(), 1);
    assert_eq!(seen[1].len(), 1);
    assert_eq!(seen[1][0].zones, ["gate"]);
    // 5% boxes exceed the camera's largest, but the one in the drive counts.
    let large = |x| found(0, "person", 0.9, [x, 0.3, 0.1, 0.5]);
    let pictures = vec![vec![large(0.1), large(0.7), large(0.45)]; 2];
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &pictures);
    assert_eq!(objects.seen().count(), 1);
    assert_eq!(seen[1].len(), 1);
    assert_eq!(seen[1][0].zones, ["drive"]);
}

#[test]
fn each_overlapping_area_counts_only_boxes_of_its_own_sizes() {
    let mut s = settings(vec![
        Zone {
            size_limits: person_sizes(0.5, 2.0),
            alerts: false,
            ..area("gate", 0.0, 0.6)
        },
        Zone {
            size_limits: person_sizes(2.0, 4.0),
            ..area("drive", 0.0, 0.6)
        },
        area("yard", 0.0, 0.6),
    ]);
    s.classes[0].min_size = 2.0;
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.9)]; 2]);
    assert_eq!(seen[1][0].zones, ["gate"]);
    assert!(!seen[1][0].alert);
    // A 3% box passes the camera, the drive and the yard, outgrowing the gate.
    let larger = found(0, "person", 0.9, [0.1, 0.3, 0.1, 0.3]);
    let seen = run(&mut objects, &s, 1000, &[vec![larger]]);
    assert_eq!(seen[0][0].zones, ["drive", "yard"]);
    assert!(seen[0][0].alert);
}

#[test]
fn an_areas_missing_class_limits_use_the_camera_sizes() {
    for limits in [vec![], person_sizes(0.0, 100.0)] {
        let mut s = settings(vec![Zone {
            size_limits: limits,
            ..area("road", 0.0, 1.0)
        }]);
        s.classes[1].min_size = 4.0;
        s.classes[1].max_size = 6.0;
        let small = car_at(0.1, 0.9); // 3%
        let good = found(2, "car", 0.9, [0.4, 0.5, 0.2, 0.25]);
        let large = found(2, "car", 0.9, [0.7, 0.5, 0.2, 0.4]);
        let mut objects = Objects::new();
        let seen = run(&mut objects, &s, 0, &vec![vec![small, good, large]; 2]);
        assert_eq!(objects.seen().count(), 1);
        assert_eq!(seen[1].len(), 1);
        assert_eq!(seen[1][0].zones, ["road"]);
    }
}

#[test]
fn a_box_too_small_for_an_area_does_not_build_up_its_time_or_enter_it() {
    let mut s = settings(vec![Zone {
        size_limits: person_sizes(2.0, 4.0),
        frames: 3,
        loiter_sec: 1.0,
        ..area("drive", 0.0, 1.0)
    }]);
    s.classes[0].min_size = 1.0;
    let small = person_at(0.1, 0.9);
    let larger = found(0, "person", 0.9, [0.1, 0.3, 0.1, 0.3]);
    let mut objects = Objects::new();
    let seen = run(
        &mut objects,
        &s,
        0,
        &[
            vec![larger.clone()],
            vec![larger.clone()],
            vec![small],
            vec![larger.clone()],
            vec![larger.clone()],
            vec![larger],
        ],
    );
    assert!(seen[..5].iter().all(Vec::is_empty));
    assert_eq!(seen[5][0].zones, ["drive"]);
    assert!(seen[5][0].alert);
    assert_eq!(objects.seen().count(), 1);
}

#[test]
fn camera_sized_boxes_can_count_globally_after_entering_an_area() {
    let mut s = settings(vec![Zone {
        size_limits: person_sizes(2.0, 4.0),
        ..area("drive", 0.0, 1.0)
    }]);
    s.classes[0].min_size = 1.0;
    let larger = found(0, "person", 0.9, [0.1, 0.3, 0.1, 0.3]);
    let mut objects = Objects::new();
    let seen = run(
        &mut objects,
        &s,
        0,
        &[
            vec![larger.clone()],
            vec![larger],
            vec![person_at(0.1, 0.9)],
        ],
    );
    assert_eq!(seen[1][0].zones, ["drive"]);
    assert_eq!(seen[2][0].object, seen[1][0].object);
    assert!(seen[2][0].zones.is_empty());
    assert!(seen[2][0].alert, "it has already entered the alert area");
}

#[test]
fn small_boxes_in_an_area_still_need_its_rules_when_events_are_allowed_everywhere() {
    let mut s = settings(vec![Zone {
        size_limits: person_sizes(0.5, 2.0),
        frames: 3,
        events: false,
        ..area("gate", 0.0, 0.5)
    }]);
    s.classes[0].min_size = 2.0;
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.9)]; 3]);
    assert!(seen[..2].iter().all(Vec::is_empty));
    assert_eq!(seen[2][0].zones, ["gate"]);
    let outside = run(&mut objects, &s, 1500, &[vec![person_at(0.7, 0.9)]]);
    assert!(outside[0].is_empty());
    assert_eq!(objects.seen().count(), 0);
}

#[test]
fn an_area_size_override_still_needs_confidence_shape_and_an_applicable_watched_area() {
    let mut s = settings(vec![
        Zone {
            size_limits: person_sizes(0.0, 100.0),
            ..area("gate", 0.0, 0.4)
        },
        Zone {
            classes: vec!["car".into()],
            size_limits: person_sizes(0.0, 100.0),
            ..area("road", 0.4, 0.6)
        },
        Zone {
            kind: ZoneKind::Exclude,
            size_limits: person_sizes(0.0, 100.0),
            ..area("tree", 0.2, 0.3)
        },
    ]);
    s.classes[0].min_size = 2.0;
    s.classes[0].min_ratio = 0.1;
    s.classes[0].max_ratio = 1.0;
    let detections = vec![
        person_at(0.1, 0.9),
        person_at(0.1, 0.4),
        found(0, "person", 0.9, [0.05, 0.3, 0.2, 0.05]),
        person_at(0.2, 0.9),
        person_at(0.45, 0.9),
        person_at(0.7, 0.9),
    ];
    let kept = crate::detector::keep(detections, &s);
    assert_eq!(kept, [person_at(0.1, 0.9)]);
}

#[test]
fn an_ignored_area_without_chosen_classes_ignores_every_kind() {
    let classes = crate::classes::ClassList::built_in().unwrap();
    let mut zone = serde_json::json!({"id": "road", "kind": "exclude",
        "points": [[0, 0], [1, 0], [1, 1], [0, 1]]});
    let detections = vec![person_at(0.3, 0.9), car_at(0.3, 0.9)];
    for class_list in [None, Some(serde_json::json!([]))] {
        if let Some(list) = class_list {
            zone["classes"] = list;
        }
        let s = crate::settings::validate(&serde_json::json!({"zones": [zone]}), &classes).unwrap();
        let kept = crate::detector::keep(detections.clone(), &s);
        assert!(kept.is_empty());
        let mut objects = Objects::new();
        let seen = run(&mut objects, &s, 0, &[kept.clone(), kept]);
        assert!(seen.iter().all(|p| p.is_empty()));
        assert_eq!(objects.seen().count(), 0);
    }
}

#[test]
fn an_ignored_area_for_cars_only_still_reports_a_person_where_the_car_stands() {
    let s = settings(vec![Zone {
        kind: ZoneKind::Exclude,
        classes: vec!["car".into()],
        ..area("parking", 0.2, 0.8)
    }]);
    let rect = [0.3, 0.3, 0.1, 0.3];
    let kept = crate::detector::keep(
        vec![found(0, "person", 0.9, rect), found(2, "car", 0.9, rect)],
        &s,
    );
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &[kept.clone(), kept]);
    assert_eq!(kinds(&seen[1]), ["person"]);
    assert!(seen[1][0].alert);
    assert_eq!(objects.seen().count(), 1);
}

#[test]
fn a_person_can_walk_across_an_ignored_parking_spot_in_a_watched_area() {
    let s = settings(vec![
        Zone {
            frames: 3,
            ..area("driveway", 0.0, 1.0)
        },
        Zone {
            kind: ZoneKind::Exclude,
            classes: vec!["car".into()],
            ..area("parking", 0.4, 0.6)
        },
    ]);
    let pictures: Vec<Vec<Detection>> = [0.35, 0.38, 0.41, 0.44, 0.47, 0.5, 0.53, 0.56, 0.59]
        .into_iter()
        .map(|x| crate::detector::keep(vec![person_at(x, 0.9), car_at(0.4, 0.9)], &s))
        .collect();
    let mut objects = Objects::new();
    let seen = run(&mut objects, &s, 0, &pictures);
    assert!(seen[1].is_empty());
    for present in &seen[2..] {
        assert_eq!(kinds(present), ["person"]);
        assert_eq!(present[0].zones, ["driveway"]);
        assert!(present[0].alert);
        assert_eq!(present[0].object, seen[2][0].object);
    }
    assert_eq!(objects.seen().count(), 1);
}

#[test]
fn overlapping_ignored_areas_ignore_the_classes_of_each() {
    let mut s = settings(vec![
        Zone {
            kind: ZoneKind::Exclude,
            classes: vec!["car".into()],
            ..area("parking", 0.0, 0.6)
        },
        Zone {
            kind: ZoneKind::Exclude,
            classes: vec!["dog".into()],
            ..area("garden", 0.4, 0.8)
        },
    ]);
    s.classes.push(ClassChoice::new("dog", 50));
    for (x, expected) in [
        (0.25, vec!["person", "dog"]),
        (0.5, vec!["person"]),
        (0.7, vec!["person", "car"]),
        (0.9, vec!["person", "car", "dog"]),
    ] {
        let rect = [x - 0.05, 0.2, 0.1, 0.3];
        let kept = crate::detector::keep(
            vec![
                found(0, "person", 0.9, rect),
                found(2, "car", 0.9, rect),
                found(16, "dog", 0.9, rect),
            ],
            &s,
        );
        let mut objects = Objects::new();
        let seen = run(&mut objects, &s, 0, &[kept.clone(), kept]);
        assert_eq!(kinds(&seen[1]), expected);
    }
}

#[test]
fn ground_speed_comes_from_a_four_corner_areas_side_lengths() {
    // The whole picture is 40 m wide and 10 m deep.
    let road = Zone {
        points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        sides_m: [40.0, 10.0, 40.0, 10.0],
        ..area("road", 0.0, 1.0)
    };
    let ground = Ground::of(&road).unwrap();
    let corner = ground.map([1.0, 1.0]).unwrap();
    assert!((corner[0] - 40.0).abs() < 1e-3 && (corner[1] - 10.0).abs() < 1e-3);
    // 0.125 of the width (5 m) a picture, 2 pictures a second: 10 m/s = 36 km/h.
    let at = |i: usize| car_at(0.05 + 0.125 * i as f32, 0.9);
    for (min, counts) in [(20.0, true), (50.0, false)] {
        let s = settings(vec![Zone {
            min_speed_kmh: min,
            ..road.clone()
        }]);
        let mut objects = Objects::new();
        let seen = run(
            &mut objects,
            &s,
            0,
            &(0..5).map(|i| vec![at(i)]).collect::<Vec<_>>(),
        );
        assert_eq!(objects.seen().count(), 1);
        assert_eq!(
            !seen[4].is_empty(),
            counts,
            "36 km/h against at least {min}"
        );
    }
    let tilted = Zone {
        points: vec![[0.3, 0.2], [0.7, 0.2], [1.0, 0.9], [0.0, 0.9]],
        sides_m: [10.0, 30.0, 10.0, 30.0],
        ..area("road", 0.0, 1.0)
    };
    let ground = Ground::of(&tilted).unwrap();
    let far = ground.map([0.5, 0.2]).unwrap();
    let near = ground.map([0.5, 0.9]).unwrap();
    assert!((far[0] - 5.0).abs() < 1e-3 && far[1].abs() < 1e-3);
    assert!(
        (near[1] - 30.0).abs() < 1e-3,
        "the far edge to the near edge is 30 m"
    );
    let without = Zone {
        sides_m: [0.0; 4],
        ..tilted
    };
    assert!(Ground::of(&without).is_none(), "no side lengths: no speed");
}

#[test]
fn an_object_not_seen_for_a_while_is_gone() {
    let s = settings(vec![]);
    let mut objects = Objects::new();
    run(
        &mut objects,
        &s,
        0,
        &[vec![person_at(0.1, 0.9)], vec![person_at(0.1, 0.9)]],
    );
    objects.observe(&[], &s, 500 + LOST_MS + 1);
    assert_eq!(objects.objects.len(), 0);
    let again = run(&mut objects, &s, 5000, &[vec![person_at(0.1, 0.9)]]);
    assert!(again[0].is_empty(), "a new object: confirmed afresh");
}

#[test]
fn lowering_the_confidence_alone_makes_weak_sightings_count() {
    // A car at night, 35% sure on every picture.
    let night: Vec<_> = (0..4)
        .map(|i| vec![car_at(0.1 + i as f32 * 0.02, 0.35)])
        .collect();
    for (confidence, counts) in [(50, false), (30, false), (25, true), (20, true)] {
        let mut s = settings(vec![]);
        s.classes = vec![ClassChoice::new("car", confidence)];
        let seen = run(&mut Objects::new(), &s, 0, &night);
        assert_eq!(!seen[3].is_empty(), counts, "confidence {confidence}");
    }
}

#[test]
fn an_object_is_followed_with_a_model_that_takes_seconds_for_a_picture() {
    // Seen on two pictures 4 s apart: confirmed, where 2 s made it a new object
    // on every picture and nothing ever counted.
    let s = settings(vec![]);
    let mut objects = Objects::new();
    let mut presence = vec![];
    for step in 0..4 {
        let x = 0.1 + step as f32 * 0.04;
        let kept = crate::detector::keep(vec![person_at(x, 0.9)], &s);
        objects.observe(&kept, &s, step * 4000);
        presence.push(objects.presence(&s, step * 4000).len());
    }
    assert_eq!(presence, vec![0, 1, 1, 1]);
    assert_eq!(objects.patience_ms(), 10_000);
    // One picture without it does not lose it; it is not followed for ever.
    objects.observe(&[], &s, 16_000);
    assert_eq!(objects.objects.len(), 1);
    objects.observe(&[], &s, 20_000);
    objects.observe(&[], &s, 24_000);
    assert_eq!(objects.objects.len(), 0);
}

#[test]
fn one_interruption_does_not_make_a_quick_model_patient() {
    let s = settings(vec![]);
    let mut objects = Objects::new();
    run(&mut objects, &s, 0, &vec![vec![person_at(0.1, 0.9)]; 5]);
    objects.observe(&[], &s, 8000);
    assert_eq!(objects.patience_ms(), LOST_MS);
    assert_eq!(objects.objects.len(), 0);
}
