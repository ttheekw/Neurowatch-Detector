//! A cheap check of the whole picture before running the object model. Small
//! changes add up against a reference picture, and even without motion the
//! model is run regularly to catch objects the check could not see.

/// The analysis picture is already small; compare averages over 8×8 blocks.
const BLOCK: usize = 8;
/// Two blocks changing by at least this much in any colour channel count as
/// motion. Averaging keeps small changes from video noise from counting.
const CHANGE: u8 = 12;
const CHECK_MS: i64 = 2000;
const HOLD_MS: i64 = 2000;
/// After a long gap, start with a new reference picture.
const GAP_MS: i64 = 10_000;

#[derive(Default)]
pub(crate) struct Motion {
    shape: (usize, usize),
    reference: Vec<[u8; 3]>,
    last_picture_ms: i64,
    last_motion_ms: i64,
    last_detection_ms: i64,
}

impl Motion {
    /// Whether this RGB picture should go to the model. Keep the reference
    /// until enough has changed, even across the regular checks, so a slow
    /// object moving a little each picture can eventually trigger motion.
    pub(crate) fn detect(
        &mut self,
        rgb: &[u8],
        (width, height): (usize, usize),
        now_ms: i64,
        following: bool,
    ) -> bool {
        if width == 0
            || height == 0
            || width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len())
        {
            *self = Self::default();
            return true;
        }
        let picture = blocks(rgb, width, height);
        let fresh = self.reference.is_empty()
            || self.shape != (width, height)
            || now_ms < self.last_picture_ms
            || now_ms.saturating_sub(self.last_picture_ms) > GAP_MS;
        self.last_picture_ms = now_ms;
        let changed = fresh
            || picture
                .iter()
                .zip(&self.reference)
                .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) >= CHANGE))
                .take(2)
                .count()
                == 2;
        if changed {
            self.shape = (width, height);
            self.reference = picture;
            self.last_motion_ms = now_ms;
        }
        let detect = following
            || now_ms.saturating_sub(self.last_motion_ms) < HOLD_MS
            || now_ms.saturating_sub(self.last_detection_ms) >= CHECK_MS;
        if detect {
            self.last_detection_ms = now_ms;
        }
        detect
    }
}

/// Average each block's RGB channels, including partial blocks at the edges.
fn blocks(rgb: &[u8], width: usize, height: usize) -> Vec<[u8; 3]> {
    let stride = width * 3;
    let mut picture = Vec::with_capacity(width.div_ceil(BLOCK) * height.div_ceil(BLOCK));
    for y in (0..height).step_by(BLOCK) {
        for x in (0..width).step_by(BLOCK) {
            let w = BLOCK.min(width - x);
            let h = BLOCK.min(height - y);
            let mut sum = [0u32; 3];
            for row in rgb[y * stride..(y + h) * stride].chunks_exact(stride) {
                for pixel in row[x * 3..(x + w) * 3].as_chunks::<3>().0 {
                    sum[0] += u32::from(pixel[0]);
                    sum[1] += u32::from(pixel[1]);
                    sum[2] += u32::from(pixel[2]);
                }
            }
            let count = (w * h) as u32;
            picture.push(sum.map(|channel| (channel / count) as u8));
        }
    }
    picture
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (usize, usize) = (64, 64);

    fn picture(x: usize, level: u8) -> Vec<u8> {
        let mut rgb = vec![0; SIZE.0 * SIZE.1 * 3];
        for y in 16..48 {
            let start = (y * SIZE.0 + x) * 3;
            rgb[start..start + 16 * 3].fill(level);
        }
        rgb
    }

    #[test]
    fn still_pictures_and_small_noise_need_only_the_regular_checks() {
        let mut motion = Motion::default();
        let checks: Vec<i64> = (0..20)
            .map(|i| i * 500)
            .filter(|&at| {
                let rgb = vec![(at % 3) as u8; SIZE.0 * SIZE.1 * 3];
                motion.detect(&rgb, SIZE, at, false)
            })
            .collect();
        assert_eq!(checks, [0, 500, 1000, 1500, 3500, 5500, 7500, 9500]);
    }

    #[test]
    fn motion_wakes_the_model_and_keeps_it_running_for_a_moment() {
        let mut motion = Motion::default();
        let still = picture(0, 0);
        let moving = picture(40, 200);
        assert!(motion.detect(&still, SIZE, 0, false));
        assert!(motion.detect(&still, SIZE, 1500, false));
        assert!(!motion.detect(&still, SIZE, 2000, false));
        assert!(motion.detect(&moving, SIZE, 2500, false));
        assert!(motion.detect(&moving, SIZE, 4000, false));
        assert!(!motion.detect(&moving, SIZE, 4500, false));
    }

    #[test]
    fn small_movements_add_up_even_across_regular_checks() {
        let mut motion = Motion::default();
        assert!(motion.detect(&picture(16, 32), SIZE, 0, false));
        assert!(motion.detect(&picture(16, 32), SIZE, 1500, false));
        assert!(!motion.detect(&picture(17, 32), SIZE, 2000, false));
        assert!(motion.detect(&picture(18, 32), SIZE, 3500, false));
        // The regular check kept the old reference. Three one-pixel steps
        // change the edge blocks by 12, although each step changes them by 4.
        assert!(motion.detect(&picture(19, 32), SIZE, 4000, false));
        assert_eq!(motion.last_motion_ms, 4000);
        assert!(motion.detect(&picture(20, 32), SIZE, 4500, false));
    }

    #[test]
    fn following_an_object_keeps_detection_running_on_still_pictures() {
        let mut motion = Motion::default();
        let still = picture(0, 0);
        for at in (0..10_000).step_by(500) {
            assert!(motion.detect(&still, SIZE, at, true));
        }
        assert!(!motion.detect(&still, SIZE, 10_000, false));
    }

    #[test]
    fn changes_at_the_edge_of_the_picture_count_too() {
        let mut motion = Motion::default();
        let size = (65, 63);
        let mut rgb = vec![0; size.0 * size.1 * 3];
        assert!(motion.detect(&rgb, size, 0, false));
        assert!(motion.detect(&rgb, size, 1500, false));
        assert!(!motion.detect(&rgb, size, 2000, false));
        for row in rgb.chunks_exact_mut(size.0 * 3) {
            row[64 * 3..].fill(200);
        }
        assert!(motion.detect(&rgb, size, 2500, false));
    }

    #[test]
    fn new_picture_shapes_and_timelines_start_with_detection() {
        let mut motion = Motion::default();
        let still = picture(0, 0);
        assert!(motion.detect(&still, SIZE, 5000, false));
        assert!(motion.detect(&still, SIZE, 7000, true));
        assert!(!motion.detect(&still, SIZE, 7500, false));
        assert!(motion.detect(&still, SIZE, 1000, false));
        assert!(motion.detect(&still, SIZE, 20_000, false));
        let other = vec![0; 65 * 63 * 3];
        assert!(motion.detect(&other, (65, 63), 20_500, false));
        assert_eq!(motion.reference.len(), 9 * 8);
        assert!(motion.detect(&[], (65, 63), 21_000, false));
        assert!(motion.reference.is_empty());
    }
}
