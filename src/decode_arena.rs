//! `DS4_DECODE_ARENA=1`: a per-device decode scratch arena that the expert
//! cache cannot reclaim (design: `docs/decode-arena-2026-12-05.md`).
//!
//! Buffers handed out while a decode step runs (target verification pass and
//! drafter, never prompt chunks) come from size-classed allocations owned by
//! the arena. A dropped arena buffer returns to the arena's free list instead
//! of the transient pool, so `capacity()`'s idle-transient reclaim (and the
//! `cudaFree` + re-`cudaMalloc` per layer it caused) never sees it. The arena
//! grows to a high-water mark under a hard cap (`DS4_DECODE_ARENA_MIB`,
//! default 512 per device). At the cap it frees the oldest idle buffers that
//! cannot serve the request to admit a new size class; if that does not make
//! room the request falls back to the pooled path and is counted. Idle buffers
//! unused for `DS4_DECODE_ARENA_IDLE_STEPS` decode steps (default 256) are
//! freed, so a shape change (404k rows, then 25k rows) does not keep the old
//! family of classes. Its bytes are taken from the device at growth, through
//! the same reservation path as a pooled miss; from then on they are ordinary
//! used VRAM to the expert cache, never reclaimable.
//!
//! Reuse rule: a returned buffer is quarantined behind the pool's scratch
//! epoch and reissued only after a snapshot of both GPUs' legacy streams and
//! every registered side stream has completed. Side streams are registered
//! only with lifetime tracking on, so the arena requires
//! `DS4_FREE_ALL_DEVICES=1` (and refuses to start without it): its reuse is
//! then exactly as strong as the pool's in production. Every free (aging, cap
//! eviction, last-resort release) goes through `ds_free`, which defers the
//! `cudaFree` behind the same all-stream fence.
use super::{class_capacity, Allocation};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

const DEFAULT_MIB: usize = 512;
const DEFAULT_IDLE_STEPS: u64 = 256;
/// Aging scans the free list once every this many decode steps.
const AGING_PERIOD: u64 = 16;
const LOG_STEP_BYTES: usize = 32 << 20;
const DEVICES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    /// Hard cap in f32 elements.
    pub(super) limit: usize,
    /// Free idle buffers unused for this many decode steps (0 = never).
    pub(super) idle_steps: u64,
}

/// Parse `DS4_DECODE_ARENA`, `DS4_DECODE_ARENA_MIB` and
/// `DS4_DECODE_ARENA_IDLE_STEPS`: `Ok(None)` when the arena is off.
pub(super) fn config(
    flag: Result<String, std::env::VarError>,
    mib: Result<String, std::env::VarError>,
    idle_steps: Result<String, std::env::VarError>,
) -> anyhow::Result<Option<Config>> {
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
    let idle_steps = match idle_steps {
        Ok(raw) => raw.parse::<u64>().context("DS4_DECODE_ARENA_IDLE_STEPS must be a nonnegative integer")?,
        Err(NotPresent) => DEFAULT_IDLE_STEPS,
        Err(e) => return Err(e).context("invalid DS4_DECODE_ARENA_IDLE_STEPS"),
    };
    Ok(Some(Config { limit: bytes / size_of::<f32>(), idle_steps }))
}

/// The arena actually used: off with stream-ordered transients (they retire
/// through their own CUDA pool) and without cross-device lifetime tracking
/// (side streams would not be in the reuse fence). Returns the reason it was
/// refused, for the boot log.
pub(super) fn effective(
    requested: Option<Config>,
    async_transients: bool,
    lifetime_tracking: bool,
) -> (Option<Config>, Option<&'static str>) {
    match requested {
        None => (None, None),
        Some(_) if async_transients => (None, Some("DS4_ASYNC_TRANSIENTS=1 retires scratch through its own CUDA pool")),
        Some(_) if !lifetime_tracking => (None, Some(
            "requires DS4_FREE_ALL_DEVICES=1: side streams are registered for the reuse fence only with lifetime tracking on",
        )),
        some => (some, None),
    }
}

/// Recorded by `Runtime::open`: whether this process serves decode buffers
/// from the arena (`/metrics` `enabled`).
pub(super) fn publish_enabled(on: bool) {
    ENABLED.store(on, Relaxed);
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

/// The largest capacity that may serve `len`: 1.5x its class, so up to about
/// 1.78x `len` (classes add up to 19 %). Best fit takes the smallest first.
pub(super) fn max_fit(len: usize) -> usize {
    let c = class(len);
    c + c / 2
}

pub(super) fn fits(capacity: usize, len: usize) -> bool {
    capacity >= len && capacity <= max_fit(len)
}

struct Idle {
    allocation: Allocation,
    /// Arena step at which the buffer was returned (for aging and eviction).
    step: u64,
}

pub(super) struct DecodeArena {
    device: i32,
    /// Hard cap in elements (0 = arena off for this pool).
    limit: usize,
    idle_steps: u64,
    /// Elements owned by the arena: live buffers plus the free list.
    owned: usize,
    high_water: usize,
    logged: usize,
    step: u64,
    /// Free list bucketed by capacity (classes are discrete), each bucket in
    /// return order.
    idle: BTreeMap<usize, VecDeque<Idle>>,
    idle_count: usize,
}

impl Default for DecodeArena {
    fn default() -> Self {
        Self::new(0, Config { limit: 0, idle_steps: 0 })
    }
}

impl DecodeArena {
    pub(super) fn new(device: i32, config: Config) -> Self {
        let arena = Self {
            device,
            limit: config.limit,
            idle_steps: config.idle_steps,
            owned: 0,
            high_water: 0,
            logged: 0,
            step: 0,
            idle: BTreeMap::new(),
            idle_count: 0,
        };
        if arena.limit != 0 {
            arena.publish();
        }
        arena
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

    #[cfg(test)]
    pub(super) fn idle_len(&self) -> usize {
        self.idle_count
    }

    /// The smallest idle buffer that serves `len` and whose readers have
    /// retired (`generation <= completed`); the newest such entry within its
    /// class, so after a burst the surplus copies stay idle and age out
    /// instead of rotating through every step.
    pub(super) fn best_ready(&self, len: usize, completed: u64) -> Option<(usize, usize)> {
        self.idle.range(len..=max_fit(len)).find_map(|(&capacity, bucket)| {
            bucket
                .iter()
                .rposition(|e| e.allocation.generation <= completed)
                .map(|i| (capacity, i))
        })
    }

    /// Whether a fitting buffer is only waiting for its reader fence.
    pub(super) fn quarantined_fit(&self, len: usize, completed: u64) -> bool {
        self.idle
            .range(len..=max_fit(len))
            .any(|(_, bucket)| bucket.iter().any(|e| e.allocation.generation > completed))
    }

    fn remove(&mut self, capacity: usize, index: usize) -> Allocation {
        let bucket = self.idle.get_mut(&capacity).expect("arena bucket");
        let entry = bucket.remove(index).expect("arena entry");
        if bucket.is_empty() {
            self.idle.remove(&capacity);
        }
        self.idle_count -= 1;
        entry.allocation
    }

    /// Hand out an idle buffer; it stays owned (and counted) by the arena.
    pub(super) fn take(&mut self, (capacity, index): (usize, usize)) -> Allocation {
        self.remove(capacity, index)
    }

    /// Account a new allocation of `capacity` elements for a request of
    /// `len`. At the cap, free the oldest idle buffers that cannot serve the
    /// request if that makes room; otherwise refuse (the caller falls back to
    /// the pool). Returns whether it was admitted and the evicted buffers,
    /// which the caller drops (`ds_free`, fenced). On success the caller
    /// allocates and calls `cancel` if that fails.
    pub(super) fn admit(&mut self, len: usize, capacity: usize) -> (bool, Vec<Allocation>) {
        let Some(wanted) = self.owned.checked_add(capacity).filter(|_| self.limit != 0) else {
            return (false, Vec::new());
        };
        let mut evicted = Vec::new();
        if wanted > self.limit {
            let shortfall = wanted - self.limit;
            let mut victims: Vec<(u64, usize, usize)> = self
                .idle
                .iter()
                .filter(|(&c, _)| !fits(c, len))
                .flat_map(|(&c, bucket)| bucket.iter().enumerate().map(move |(i, e)| (e.step, c, i)))
                .collect();
            if victims.iter().map(|&(_, c, _)| c).sum::<usize>() < shortfall {
                return (false, Vec::new());
            }
            victims.sort_unstable();
            let mut chosen = Vec::new();
            let mut freed = 0;
            for (_, c, i) in victims {
                if freed >= shortfall {
                    break;
                }
                freed += c;
                chosen.push((c, i));
            }
            // Remove from the back of each bucket first so indices stay valid.
            chosen.sort_unstable_by(|a, b| b.cmp(a));
            for (c, i) in chosen {
                let a = self.remove(c, i);
                self.owned -= a.capacity;
                evicted.push(a);
            }
            EVICTED.fetch_add(evicted.len() as u64, Relaxed);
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
        (true, evicted)
    }

    /// An admitted allocation failed: return its share of the cap.
    pub(super) fn cancel(&mut self, capacity: usize) {
        self.owned -= capacity;
        self.publish();
    }

    /// A live arena buffer comes back; it is reissued after `generation`.
    pub(super) fn give_back(&mut self, mut allocation: Allocation, generation: u64) {
        allocation.generation = generation;
        self.idle
            .entry(allocation.capacity)
            .or_default()
            .push_back(Idle { allocation, step: self.step });
        self.idle_count += 1;
    }

    /// A live arena buffer left the arena (session storage released
    /// directly, or a failed hand-out).
    pub(super) fn forget(&mut self, capacity: usize) {
        self.owned -= capacity;
        self.publish();
    }

    /// Start of a decode step: advance the step clock and return the idle
    /// buffers unused for more than `idle_steps` steps, for the caller to drop.
    pub(super) fn tick(&mut self) -> Vec<Allocation> {
        self.step += 1;
        if self.idle_steps == 0 || self.step % AGING_PERIOD != 0 {
            return Vec::new();
        }
        let horizon = self.step.saturating_sub(self.idle_steps);
        let mut aged = Vec::new();
        for bucket in self.idle.values_mut() {
            // Entries are in return order: the stale ones lead each bucket.
            while bucket.front().is_some_and(|e| e.step < horizon) {
                aged.push(bucket.pop_front().unwrap().allocation);
            }
        }
        self.idle.retain(|_, bucket| !bucket.is_empty());
        self.idle_count -= aged.len();
        if !aged.is_empty() {
            self.owned -= aged.iter().map(|a| a.capacity).sum::<usize>();
            AGED.fetch_add(aged.len() as u64, Relaxed);
            self.publish();
        }
        aged
    }

    /// Last-resort release (allocation recovery with no evictable expert
    /// slot left): give every idle buffer back to the caller to free. Live
    /// buffers stay owned and return to the free list when dropped.
    pub(super) fn release_idle(&mut self) -> Vec<Allocation> {
        let idle: Vec<Allocation> = std::mem::take(&mut self.idle)
            .into_values()
            .flat_map(|bucket| bucket.into_iter().map(|e| e.allocation))
            .collect();
        self.idle_count = 0;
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
static ENABLED: AtomicBool = AtomicBool::new(false);
static SCOPE: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);
static GROWS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static AGED: AtomicU64 = AtomicU64::new(0);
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
    arena_evicted_buffers: u64,
    arena_aged_buffers: u64,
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
        enabled: ENABLED.load(Relaxed),
        arena_bytes: devices.iter().map(|d| d.arena_bytes).sum(),
        arena_high_water: devices.iter().map(|d| d.arena_high_water).sum(),
        arena_hits: HITS.load(Relaxed),
        arena_grows: GROWS.load(Relaxed),
        arena_fallbacks: FALLBACKS.load(Relaxed),
        arena_evicted_buffers: EVICTED.load(Relaxed),
        arena_aged_buffers: AGED.load(Relaxed),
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

    fn arena(limit: usize, idle_steps: u64) -> DecodeArena {
        DecodeArena::new(0, Config { limit, idle_steps })
    }

    #[test]
    fn config_is_off_by_default_and_validates_cap_and_aging() {
        let mib = 1usize << 20;
        let on = || Ok("1".to_string());
        assert_eq!(config(Err(NotPresent), Err(NotPresent), Err(NotPresent)).unwrap(), None);
        assert_eq!(config(Ok("0".into()), Ok("64".into()), Ok("x".into())).unwrap(), None);
        assert_eq!(
            config(on(), Err(NotPresent), Err(NotPresent)).unwrap(),
            Some(Config { limit: 512 * mib / 4, idle_steps: 256 })
        );
        assert_eq!(
            config(on(), Ok("64".into()), Ok("0".into())).unwrap(),
            Some(Config { limit: 64 * mib / 4, idle_steps: 0 })
        );
        for raw in ["0", "-1", "1.5", "", "512MiB"] {
            assert!(config(on(), Ok(raw.into()), Err(NotPresent)).is_err(), "{raw}");
        }
        for raw in ["-1", "1.5", "", "many"] {
            assert!(config(on(), Err(NotPresent), Ok(raw.into())).is_err(), "{raw}");
        }
        assert!(config(on(), Ok(usize::MAX.to_string()), Err(NotPresent)).is_err());
        assert!(config(Ok("yes".into()), Err(NotPresent), Err(NotPresent)).is_err());
    }

    #[test]
    fn arena_is_refused_without_lifetime_tracking_or_with_async_transients() {
        let c = Some(Config { limit: 1024, idle_steps: 256 });
        assert_eq!(effective(c, false, true), (c, None));
        assert_eq!(effective(None, false, false), (None, None));
        let (off, why) = effective(c, false, false);
        assert!(off.is_none() && why.unwrap().contains("DS4_FREE_ALL_DEVICES=1"));
        let (off, why) = effective(c, true, true);
        assert!(off.is_none() && why.unwrap().contains("DS4_ASYNC_TRANSIENTS"));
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
            // Acceptance bound: at most ~1.78x the request (plus rounding).
            assert!(max_fit(len) as f64 <= len as f64 * 1.79 + 384.0, "{len}");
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
        let mut arena = arena(1 << 20, 0);
        for capacity in [class(40_000), class(20_000), class(30_000)] {
            assert!(arena.admit(capacity, capacity).0);
            arena.give_back(alloc(0, capacity), 3);
        }
        assert_eq!(arena.best_ready(20_000, 2), None, "readers of generation 3 still pending");
        assert!(arena.quarantined_fit(20_000, 2));
        assert!(!arena.quarantined_fit(200_000, 2));
        let a = arena.take(arena.best_ready(20_000, 3).unwrap());
        assert_eq!(a.capacity, class(20_000));
        assert_eq!(arena.owned(), class(40_000) + class(20_000) + class(30_000), "a hit stays owned");
        assert_eq!(arena.idle_len(), 2);
        arena.give_back(a, 4);
        // The returned buffer is quarantined again; the next fit is one class up
        // (the 40k class is more than 1.5x the request's class).
        let next = arena.best_ready(20_000, 3).unwrap();
        assert_eq!(next.0, class(30_000));
        assert!(!fits(class(40_000), 20_000));
        // Within a class the newest ready entry goes first: the surplus of a
        // burst stays at the front of the queue, untouched, and ages out.
        let mut arena = self::arena(1 << 20, 0);
        for generation in [5, 1, 2] {
            arena.give_back(alloc(0, 512), generation);
        }
        assert_eq!(arena.best_ready(500, 2), Some((512, 2)));
        assert_eq!(arena.best_ready(500, 1), Some((512, 1)));
    }

    #[test]
    fn cap_evicts_the_oldest_unfitting_idle_buffers_or_falls_back() {
        let mut arena = arena(4096, 0);
        assert_eq!(arena.limit(), 4096);
        // A live 2048 and two idle classes, returned at steps 0 and 1.
        assert!(arena.admit(2048, 2048).0);
        assert!(arena.admit(1024, 1024).0);
        arena.give_back(alloc(0, 1024), 1);
        arena.tick();
        assert!(arena.admit(768, 768).0);
        arena.give_back(alloc(0, 768), 1);
        assert_eq!(arena.owned(), 3840);
        // 1280 more does not fit (shortfall 1024): the oldest idle buffer that
        // cannot serve a 1280-element request (the 1024, returned first) is
        // evicted, which is enough. The 768 stays.
        let (ok, evicted) = arena.admit(1280, 1280);
        assert!(ok);
        assert_eq!(evicted.iter().map(|a| a.capacity).collect::<Vec<_>>(), [1024]);
        assert_eq!((arena.owned(), arena.idle_len()), (4096, 1));
        // Nothing idle can make room for 2048: refuse without evicting.
        let (ok, evicted) = arena.admit(2048, 2048);
        assert!(!ok && evicted.is_empty());
        assert_eq!(arena.idle_len(), 1);
        // A fitting idle buffer (quarantined) is never evicted for its own class.
        let (ok, evicted) = arena.admit(700, 768);
        assert!(!ok && evicted.is_empty());
        arena.cancel(1280);
        assert_eq!(arena.owned(), 2048 + 768);
        assert_eq!(arena.high_water(), 4096);
        assert!(!DecodeArena::default().admit(1, 256).0, "a pool without an arena never admits");
        assert!(!arena.admit(usize::MAX, usize::MAX).0);
    }

    #[test]
    fn idle_buffers_age_out_after_the_configured_steps() {
        let mut arena = arena(1 << 20, 32);
        for capacity in [256, 512] {
            assert!(arena.admit(capacity, capacity).0);
        }
        arena.give_back(alloc(0, 256), 0);
        for _ in 0..20 {
            assert!(arena.tick().is_empty());
        }
        arena.give_back(alloc(0, 512), 0); // returned at step 20
        let mut aged = Vec::new();
        for _ in 0..30 {
            aged.extend(arena.tick().into_iter().map(|a| a.capacity));
        }
        // Step 48: the 256 (idle since step 0) is older than 32 steps, the
        // 512 (step 20) is not.
        assert_eq!(aged, [256]);
        assert_eq!((arena.owned(), arena.idle_len()), (512, 1));
        let mut off = self::arena(1 << 20, 0);
        assert!(off.admit(256, 256).0);
        off.give_back(alloc(0, 256), 0);
        for _ in 0..1000 {
            assert!(off.tick().is_empty(), "aging disabled");
        }
    }

    #[test]
    fn release_idle_keeps_live_buffers_accounted() {
        let mut arena = arena(1 << 20, 0);
        for capacity in [256, 512, 1024] {
            assert!(arena.admit(capacity, capacity).0);
        }
        arena.give_back(alloc(0, 256), 1);
        arena.give_back(alloc(0, 512), 1);
        let released = arena.release_idle();
        assert_eq!(released.iter().map(|a| a.capacity).sum::<usize>(), 768);
        assert_eq!(arena.owned(), 1024, "the live buffer is still owned");
        assert_eq!(arena.idle_len(), 0);
        arena.forget(1024);
        assert_eq!(arena.owned(), 0);
        assert_eq!(arena.high_water(), 1792);
    }

    #[test]
    fn per_device_stats_are_published_at_creation() {
        // Device 13 is used by no other test.
        let mut arena = DecodeArena::new(13, Config { limit: 4096, idle_steps: 0 });
        let s = stats();
        let d = s.devices.iter().find(|d| d.device == 13).unwrap();
        assert_eq!((d.arena_bytes, d.arena_high_water, d.arena_limit), (0, 0, 16384));
        assert!(arena.admit(1024, 1024).0);
        let d = stats().devices.into_iter().find(|d| d.device == 13).unwrap();
        assert_eq!((d.arena_bytes, d.arena_high_water), (4096, 4096));
        arena.forget(1024);
        let d = stats().devices.into_iter().find(|d| d.device == 13).unwrap();
        assert_eq!((d.arena_bytes, d.arena_high_water), (0, 4096));
    }
}
