//! Freed memory goes back to the system (Linux with glibc).
//!
//! By default glibc raises its malloc thresholds whenever a program frees a
//! large block (the mmap threshold to that block's size, the trim threshold to
//! twice it, up to 32 and 64 MB). One decoded picture is such a block, so after
//! it each of glibc's per-thread pools (up to 8 per core) may keep megabytes of
//! freed video memory: memory use climbs for hours although little is in use.
//! Measured in the NeuroWatch recorder on a Raspberry Pi 3 (2026-12-03): 13 MB
//! in use, 209 MB freed and kept. Setting either threshold switches the
//! automatic raising off. GStreamer allocates the video through glibc, so
//! another Rust allocator would not change this. The recorder has the same
//! code (`resource_limits.rs`): keep the two in step.

/// How much free memory glibc may keep at the end of each of its pools.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const TRIM_THRESHOLD: libc::c_int = 1024 * 1024;
/// Blocks this size and larger get their own mapping, returned when freed.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const MMAP_THRESHOLD: libc::c_int = 512 * 1024;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
static FIXED: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();

/// Fixes glibc's malloc thresholds. Call first in `main`, before any thread.
pub fn configure() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    FIXED.get_or_init(|| {
        if tuned_by_user(|name| std::env::var(name).ok()) {
            return Ok(false);
        }
        fix_thresholds().map(|()| true)
    });
}

/// Says in the log what `configure` did (call once logging is set up).
pub fn report() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    match FIXED.get() {
        Some(Ok(true)) => tracing::info!(
            trim_threshold = TRIM_THRESHOLD,
            mmap_threshold = MMAP_THRESHOLD,
            "Freed memory is returned to the system (fixed malloc thresholds)"
        ),
        Some(Ok(false)) => tracing::info!("Malloc thresholds left as set in the environment"),
        Some(Err(error)) => {
            tracing::warn!(%error, "Could not fix the malloc thresholds: freed memory may be kept")
        }
        None => {}
    }
}

/// The administrator's own malloc settings win.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tuned_by_user(var: impl Fn(&str) -> Option<String>) -> bool {
    var("MALLOC_TRIM_THRESHOLD_").is_some()
        || var("MALLOC_MMAP_THRESHOLD_").is_some()
        || var("GLIBC_TUNABLES").is_some_and(|tunables| {
            tunables.contains("glibc.malloc.trim_threshold")
                || tunables.contains("glibc.malloc.mmap_threshold")
        })
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn fix_thresholds() -> Result<(), String> {
    for (name, parameter, value) in [
        ("M_TRIM_THRESHOLD", libc::M_TRIM_THRESHOLD, TRIM_THRESHOLD),
        ("M_MMAP_THRESHOLD", libc::M_MMAP_THRESHOLD, MMAP_THRESHOLD),
    ] {
        // SAFETY: mallopt takes two integers and changes only malloc's own settings.
        if unsafe { libc::mallopt(parameter, value) } != 1 {
            return Err(format!("mallopt({name}, {value}) was refused"));
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    /// A large block freed must not teach glibc to keep blocks of that size in
    /// its pools (2026-12-03: 209 MB freed and kept in the recorder on a Pi).
    #[test]
    fn a_large_block_freed_does_not_raise_the_malloc_thresholds() {
        const CHILD: &str = "NW_TEST_MALLOC_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "memory::tests::a_large_block_freed_does_not_raise_the_malloc_thresholds",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env_remove("GLIBC_TUNABLES")
                .env_remove("MALLOC_TRIM_THRESHOLD_")
                .env_remove("MALLOC_MMAP_THRESHOLD_")
                .output()
                .unwrap();
            assert!(output.status.success(), "{:?}", output);
            return;
        }
        super::configure();
        assert_eq!(super::FIXED.get(), Some(&Ok(true)));
        // SAFETY: plain malloc/free of blocks this test owns; mallinfo2 only reads.
        // (black_box: the optimizer removes a malloc whose block nothing uses.)
        unsafe {
            // A decoded picture: by default, freeing it raises the mmap threshold to 8 MB.
            let picture = std::hint::black_box(libc::malloc(std::hint::black_box(8 << 20)));
            assert!(!picture.is_null());
            libc::free(picture);
            let before = libc::mallinfo2().hblks;
            // 4 MB is above the fixed 512 kB: still its own mapping, returned when freed.
            let block = std::hint::black_box(libc::malloc(std::hint::black_box(4 << 20)));
            assert!(!block.is_null());
            let mapped = libc::mallinfo2().hblks - before;
            libc::free(block);
            assert_eq!(
                mapped, 1,
                "a 4 MB block came from a pool: the thresholds were raised"
            );
        }
    }

    #[test]
    fn the_administrators_own_malloc_settings_are_left_alone() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.to_string())
            }
        };
        assert!(!super::tuned_by_user(env(&[])));
        assert!(!super::tuned_by_user(env(&[(
            "GLIBC_TUNABLES",
            "glibc.malloc.arena_max=4"
        )])));
        assert!(super::tuned_by_user(env(&[(
            "GLIBC_TUNABLES",
            "glibc.malloc.trim_threshold=131072"
        )])));
        assert!(super::tuned_by_user(env(&[(
            "MALLOC_MMAP_THRESHOLD_",
            "65536"
        )])));
        assert!(super::tuned_by_user(env(&[(
            "MALLOC_TRIM_THRESHOLD_",
            "65536"
        )])));
    }
}
