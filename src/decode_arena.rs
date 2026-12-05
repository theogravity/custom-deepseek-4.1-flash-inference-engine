//! `DS4_DECODE_ARENA=1`: a per-device decode scratch arena that the expert
//! cache cannot reclaim (design: `docs/decode-arena-2026-12-05.md`).
//!
//! Buffers handed out while a decode step runs (target verification pass and
//! drafter, never prompt chunks) come from size-classed allocations owned by
//! the arena. A dropped arena buffer returns to the arena's free list instead
//! of the transient pool, so `capacity()`'s idle-transient reclaim (and the
//! `cudaFree` + re-`cudaMalloc` per layer it caused) never sees it. The arena
//! grows to a high-water mark under a hard cap (`DS4_DECODE_ARENA_MIB`,
//! default 512 per device); a request that does not fit falls back to the
//! pooled path and is counted. Its bytes are taken from the device once, at
//! growth, through the same reservation path as a pooled miss; from then on
//! they are ordinary used VRAM to the expert cache, never reclaimable.
//!
//! Reuse rule: a returned buffer is quarantined behind the pool's scratch
//! epoch and reissued only after a snapshot of both GPUs' legacy streams and
//! every registered side stream (prompt staging, peer transfer, upload) has
//! completed, independent of `DS4_FREE_ALL_DEVICES`. That is the rule every
//! pooled buffer follows in production today, so arena reuse is never ordered
//! more weakly than a pooled reuse.
use super::{class_capacity, Allocation};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

const DEFAULT_MIB: usize = 512;
const LOG_STEP_BYTES: usize = 32 << 20;
const DEVICES: usize = 16;

/// Parse `DS4_DECODE_ARENA` / `DS4_DECODE_ARENA_MIB`: `Ok(None)` when the
/// arena is off, otherwise its per-device cap in f32 elements.
pub(super) fn config(
    flag: Result<String, std::env::VarError>,
    mib: Result<String, std::env::VarError>,
) -> anyhow::Result<Option<usize>> {
    use anyhow::Context;
    use std::env::VarError::NotPresent;
    match flag.as_deref() {
        Ok("1") => {}
        Ok("0") | Err(NotPresent) => return Ok(None),
        Ok(other) => anyhow::bail!("DS4_DECODE_ARENA must be 0 or 1, got {other:?}"),
        Err(e) => return Err(e.clone()).context("invalid DS4_DECODE_ARENA"),
    }
    let mib = match mib {
        Ok(raw) => raw.parse::<usize>().context("DS4_DECODE_ARENA_MIB must be a positive integer")?,
        Err(NotPresent) => DEFAULT_MIB,
        Err(e) => return Err(e).context("invalid DS4_DECODE_ARENA_MIB"),
    };
    anyhow::ensure!(mib > 0, "DS4_DECODE_ARENA_MIB must be a positive integer");
    let bytes = mib.checked_mul(1 << 20).context("DS4_DECODE_ARENA_MIB overflows bytes")?;
    Ok(Some(bytes / size_of::<f32>()))
}

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `Runtime::open` validates both variables before any buffer is handed out.
    *ON.get_or_init(|| std::env::var("DS4_DECODE_ARENA").as_deref() == Ok("1"))
}

/// Whether `/metrics` carries the arena counters: only when the variable is
/// set (either arm of an A/B), so the default response is unchanged.
pub(crate) fn reported() -> bool {
    std::env::var_os("DS4_DECODE_ARENA").is_some()
}

/// Capacity handed out for `len` elements: 256-element (1 KiB) steps up to
/// 16k elements, then the transient pool's 2^(1/4) classes (also 256-element
/// multiples). Decode shapes vary with the verified rows and the context, so
/// exact sizes would rarely match a returned buffer.
pub(super) fn class(len: usize) -> usize {
    if len <= 16384 {
        len.max(1).next_multiple_of(256)
    } else {
        class_capacity(len)
    }
}

/// A returned buffer may serve a request up to 1.5x its class below it.
/// Best fit (smallest capacity first) keeps large buffers for large requests.
pub(super) fn fits(capacity: usize, len: usize) -> bool {
    let c = class(len);
    capacity >= len && capacity <= c + c / 2
}

pub(super) struct DecodeArena {
    device: i32,
    /// Hard cap in elements (0 = arena off for this pool).
    limit: usize,
    /// Elements owned by the arena: live buffers plus `idle`.
    owned: usize,
    high_water: usize,
    logged: usize,
    pub(super) idle: Vec<Allocation>,
}

impl Default for DecodeArena {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl DecodeArena {
    pub(super) fn new(device: i32, limit: usize) -> Self {
        Self { device, limit, owned: 0, high_water: 0, logged: 0, idle: Vec::new() }
    }

    #[cfg(test)]
    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    #[cfg(test)]
    pub(super) fn owned(&self) -> usize {
        self.owned
    }

    #[cfg(test)]
    pub(super) fn high_water(&self) -> usize {
        self.high_water
    }

    /// The smallest idle buffer that serves `len` and whose readers have
    /// retired (`generation <= completed`).
    pub(super) fn best_ready(&self, len: usize, completed: u64) -> Option<usize> {
        self.idle
            .iter()
            .enumerate()
            .filter(|(_, a)| a.generation <= completed && fits(a.capacity, len))
            .min_by_key(|(_, a)| a.capacity)
            .map(|(i, _)| i)
    }

    /// Whether a fitting buffer is only waiting for its reader fence.
    pub(super) fn quarantined_fit(&self, len: usize, completed: u64) -> bool {
        self.idle.iter().any(|a| a.generation > completed && fits(a.capacity, len))
    }

    /// Hand out an idle buffer; it stays owned (and counted) by the arena.
    pub(super) fn take(&mut self, index: usize) -> Allocation {
        self.idle.swap_remove(index)
    }

    /// Account a new allocation of `capacity` elements if it fits under the
    /// cap. The caller allocates it and calls `cancel` if that fails.
    pub(super) fn admit(&mut self, capacity: usize) -> bool {
        if self.limit == 0 || self.owned.checked_add(capacity).is_none_or(|n| n > self.limit) {
            return false;
        }
        self.owned += capacity;
        if self.owned > self.high_water {
            self.high_water = self.owned;
            let bytes = self.high_water * size_of::<f32>();
            if bytes >= self.logged + LOG_STEP_BYTES {
                self.logged = bytes - bytes % LOG_STEP_BYTES;
                eprintln!(
                    "decode arena: device={} high_water_bytes={bytes} limit_bytes={}",
                    self.device,
                    self.limit * size_of::<f32>()
                );
            }
        }
        self.publish();
        true
    }

    /// An admitted allocation failed: return its share of the cap.
    pub(super) fn cancel(&mut self, capacity: usize) {
        self.owned -= capacity;
        self.publish();
    }

    /// A live arena buffer comes back; it is reissued after `generation`.
    pub(super) fn give_back(&mut self, mut a: Allocation, generation: u64) {
        a.generation = generation;
        self.idle.push(a);
    }

    /// A live arena buffer left the arena (session storage released directly).
    pub(super) fn forget(&mut self, capacity: usize) {
        self.owned -= capacity;
        self.publish();
    }

    /// Last-resort release (allocation recovery with no evictable expert
    /// slot left): give every idle buffer back to the caller to free. Live
    /// buffers stay owned and return to the free list when dropped.
    pub(super) fn release_idle(&mut self) -> Vec<Allocation> {
        let idle = std::mem::take(&mut self.idle);
        self.owned -= idle.iter().map(|a| a.capacity).sum::<usize>();
        if !idle.is_empty() {
            RELEASED.fetch_add(idle.len() as u64, Relaxed);
        }
        self.publish();
        idle
    }

    fn publish(&self) {
        if let Some(i) = usize::try_from(self.device).ok().filter(|&i| i < DEVICES) {
            BYTES[i].store(self.owned * size_of::<f32>(), Relaxed);
            HIGH_WATER[i].fetch_max(self.high_water * size_of::<f32>(), Relaxed);
            LIMIT[i].store(self.limit * size_of::<f32>(), Relaxed);
        }
    }
}

// Process-wide counters for `/metrics` (the HTTP thread has no runtime).
static SCOPE: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);
static GROWS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static EXPERT_FILLS: AtomicU64 = AtomicU64::new(0);
static BYTES: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static HIGH_WATER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static LIMIT: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];

/// Set by the model around the decode part of a scheduler step.
pub(super) fn set_scope(on: bool) {
    SCOPE.store(on, Relaxed);
}

pub(super) fn hit() {
    HITS.fetch_add(1, Relaxed);
}
pub(super) fn grow() {
    GROWS.fetch_add(1, Relaxed);
}
pub(super) fn fallback() {
    FALLBACKS.fetch_add(1, Relaxed);
}

/// A full expert slot filled (host upload or peer copy) while a decode step
/// runs: the arena takes room the cache used to borrow, so this must not rise.
pub(crate) fn note_expert_fill() {
    if SCOPE.load(Relaxed) {
        EXPERT_FILLS.fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct DeviceStats {
    device: usize,
    arena_bytes: usize,
    arena_high_water: usize,
    arena_limit: usize,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    enabled: bool,
    arena_bytes: usize,
    arena_high_water: usize,
    arena_hits: u64,
    arena_grows: u64,
    arena_fallbacks: u64,
    arena_released_buffers: u64,
    decode_expert_fills: u64,
    devices: Vec<DeviceStats>,
}

pub(crate) fn stats() -> Stats {
    let devices: Vec<_> = (0..DEVICES)
        .filter(|&i| LIMIT[i].load(Relaxed) != 0)
        .map(|i| DeviceStats {
            device: i,
            arena_bytes: BYTES[i].load(Relaxed),
            arena_high_water: HIGH_WATER[i].load(Relaxed),
            arena_limit: LIMIT[i].load(Relaxed),
        })
        .collect();
    Stats {
        enabled: enabled(),
        arena_bytes: devices.iter().map(|d| d.arena_bytes).sum(),
        arena_high_water: devices.iter().map(|d| d.arena_high_water).sum(),
        arena_hits: HITS.load(Relaxed),
        arena_grows: GROWS.load(Relaxed),
        arena_fallbacks: FALLBACKS.load(Relaxed),
        arena_released_buffers: RELEASED.load(Relaxed),
        decode_expert_fills: EXPERT_FILLS.load(Relaxed),
        devices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError::NotPresent;
    use std::ptr;

    fn alloc(device: i32, capacity: usize) -> Allocation {
        // Null pointers: dropping one never reaches CUDA (`ds_free` ignores null).
        Allocation { generation: 0, device, ptr: ptr::null_mut(), capacity }
    }

    #[test]
    fn config_is_off_by_default_and_validates_the_cap() {
        let mib = 1usize << 20;
        assert_eq!(config(Err(NotPresent), Err(NotPresent)).unwrap(), None);
        assert_eq!(config(Ok("0".into()), Ok("64".into())).unwrap(), None);
        assert_eq!(config(Ok("1".into()), Err(NotPresent)).unwrap(), Some(512 * mib / 4));
        assert_eq!(config(Ok("1".into()), Ok("64".into())).unwrap(), Some(64 * mib / 4));
        for raw in ["0", "-1", "1.5", "", "512MiB"] {
            assert!(config(Ok("1".into()), Ok(raw.into())).is_err(), "{raw}");
        }
        assert!(config(Ok("1".into()), Ok(usize::MAX.to_string())).is_err());
        assert!(config(Ok("yes".into()), Err(NotPresent)).is_err());
    }

    #[test]
    fn classes_are_aligned_bounded_and_monotonic() {
        let mut last = 0;
        for len in (1..300_000).step_by(97).chain([1, 255, 256, 257, 16384, 16385, 1 << 24]) {
            let c = class(len);
            assert!(c >= len, "{len}");
            // Whole KiB capacities (cudaMalloc itself returns 256-byte
            // aligned bases, so handing out whole allocations keeps that).
            assert_eq!(c % 256, 0, "{len}");
            assert!(c <= len + 255 || c as f64 <= len as f64 * 1.19 + 256.0, "{len} -> {c}");
            if len > last {
                assert!(c >= class(last));
                last = len;
            }
        }
        assert!(fits(class(1000), 1000));
        assert!(!fits(class(1000), 1001 + 256));
        assert!(fits(class(100_000), 90_000));
        assert!(!fits(class(400_000), 100_000), "oversized buffers stay for large requests");
        assert!(!fits(100, 101));
    }

    #[test]
    fn reuse_waits_for_the_reader_generation_and_prefers_best_fit() {
        let mut arena = DecodeArena::new(0, 1 << 20);
        for capacity in [class(40_000), class(20_000), class(30_000)] {
            assert!(arena.admit(capacity));
            arena.give_back(alloc(0, capacity), 3);
        }
        assert_eq!(arena.best_ready(20_000, 2), None, "readers of generation 3 still pending");
        assert!(arena.quarantined_fit(20_000, 2));
        assert!(!arena.quarantined_fit(200_000, 2));
        let i = arena.best_ready(20_000, 3).unwrap();
        let a = arena.take(i);
        assert_eq!(a.capacity, class(20_000));
        assert_eq!(arena.owned(), class(40_000) + class(20_000) + class(30_000), "a hit stays owned");
        arena.give_back(a, 4);
        // The returned buffer is quarantined again; the next fit is one class up
        // (the 40k class is more than 1.5x the request's class).
        assert_eq!(arena.best_ready(20_000, 3).map(|i| arena.idle[i].capacity), Some(class(30_000)));
        assert!(!fits(class(40_000), 20_000));
    }

    #[test]
    fn cap_admission_cancel_and_high_water() {
        let mut arena = DecodeArena::new(0, 1000);
        assert_eq!(arena.limit(), 1000);
        assert!(arena.admit(600));
        assert!(!arena.admit(500), "over the cap: the caller falls back to the pool");
        assert!(arena.admit(400));
        assert_eq!((arena.owned(), arena.high_water()), (1000, 1000));
        arena.cancel(400);
        assert_eq!((arena.owned(), arena.high_water()), (600, 1000));
        assert!(!DecodeArena::default().admit(1), "a pool without an arena never admits");
        assert!(!arena.admit(usize::MAX));
    }

    #[test]
    fn release_idle_keeps_live_buffers_accounted() {
        let mut arena = DecodeArena::new(0, 1 << 20);
        for capacity in [256, 512, 1024] {
            assert!(arena.admit(capacity));
        }
        arena.give_back(alloc(0, 256), 1);
        arena.give_back(alloc(0, 512), 1);
        let released = arena.release_idle();
        assert_eq!(released.iter().map(|a| a.capacity).sum::<usize>(), 768);
        assert_eq!(arena.owned(), 1024, "the live buffer is still owned");
        assert!(arena.idle.is_empty());
        arena.forget(1024);
        assert_eq!(arena.owned(), 0);
        assert_eq!(arena.high_water(), 1792);
    }

    #[test]
    fn published_stats_follow_the_device_arena() {
        // Device 13 is used by no other test.
        let mut arena = DecodeArena::new(13, 4096);
        assert!(arena.admit(1024));
        let s = stats();
        let d = s.devices.iter().find(|d| d.device == 13).unwrap();
        assert_eq!((d.arena_bytes, d.arena_high_water, d.arena_limit), (4096, 4096, 16384));
        arena.forget(1024);
        let s = stats();
        let d = s.devices.iter().find(|d| d.device == 13).unwrap();
        assert_eq!((d.arena_bytes, d.arena_high_water), (0, 4096));
    }
}
