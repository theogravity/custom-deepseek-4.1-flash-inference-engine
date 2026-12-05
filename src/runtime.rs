#[path = "parallel_dense.rs"]
mod parallel_dense;
#[path = "scratch_epoch.rs"]
mod scratch_epoch;
#[path = "decode_arena.rs"]
pub(crate) mod decode_arena;
use crate::{moe::{MoeCache, TRANSIENT_MARGIN}, weights::Weights};
use anyhow::{ensure, Context, Result};
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_void, CStr},
    path::Path,
    ptr,
    sync::{Arc, Mutex},
};
extern "C" {
    fn ds4_sample(
        device: i32,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        rows: i32,
        cols: i32,
        temperature: f32,
        seed: u64,
    ) -> i32;
    fn ds4_argmax(
        device: i32,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn ds4_markov_tree(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
        branch_at: i32,
        branch_rows: i32,
    ) -> i32;
    fn ds4_markov(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
    ) -> i32;
    fn ds_upload(
        dev: c_int,
        out: *mut *mut c_void,
        src: *const c_void,
        scales: *const c_void,
        rows: c_int,
        cols: c_int,
        mode: c_int,
    ) -> c_int;
    fn ds_alloc_f32(dev: c_int, out: *mut *mut f32, len: usize) -> c_int;
    fn ds_fill_bytes(dev: c_int, ptr: *mut c_void, bytes: usize, value: c_int) -> c_int;
    fn ds_copy_f32(dev: c_int, dst: *mut f32, src: *const f32, len: usize, to_host: c_int)
        -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn ds_copy_peer_bf16(
        dst_dev: c_int,
        dst: *mut f32,
        src_dev: c_int,
        src: *const f32,
        src_wire: *mut c_void,
        dst_wire: *mut c_void,
        n: usize,
    ) -> c_int;
    fn ds_copy_peer_f32_async(
        dst_dev: i32,
        dst: *mut f32,
        src_dev: i32,
        src: *const f32,
        n: usize,
    ) -> i32;
    fn ds_copy_peer_f32(
        dst_dev: i32,
        dst: *mut f32,
        src_dev: i32,
        src: *const f32,
        len: usize,
    ) -> i32;
    fn ds_dense_growth(
        ctx: *mut c_void,
        rows: i32,
        cols: i32,
        batch: i32,
        groups: i32,
        mode: i32,
        full_rows: i32,
        prefill: i32,
    ) -> usize;
    fn ds_project_groups(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        first: c_int,
        count: c_int,
        mode: c_int,
        round_output: c_int,
        prefill: c_int,
    ) -> c_int;
    fn ds_project(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        mode: c_int,
        round_output: c_int,
        prefill: c_int,
        mx_tiles: c_int,
        full_rows: c_int,
    ) -> c_int;
    #[cfg(test)]
    fn ds_gemm(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        mode: c_int,
    ) -> c_int;
    fn ds_dense_create(device: c_int, out: *mut *mut c_void) -> c_int;
    fn ds_dense_destroy(ctx: *mut c_void);
    fn ds_dense_y_bf16_once(ctx: *mut c_void);
    fn ds_dense_reuse_input_once(ctx: *mut c_void);
    fn ds_dense_reuse_input_clear(ctx: *mut c_void);
    fn ds_dense_x_bf16_once(ctx: *mut c_void);
    fn ds_free_scratch_batch(device: i32, ptrs: *mut *mut c_void, count: usize) -> i32;
    fn ds_scratch_wait(event: *mut c_void) -> i32;
    fn ds_scratch_snapshot(device: i32, event: *mut *mut c_void) -> c_int;
    fn ds_scratch_query(event: *mut c_void, ready: *mut bool) -> c_int;
    fn ds_scratch_destroy(event: *mut c_void);
    fn ds_free(device: c_int, ptr: *mut c_void);
    fn ds_free_batch(device: c_int, ptrs: *const *mut c_void, count: usize, wait: usize);
    fn ds_free_collect(device: c_int, force: c_int);
    fn ds_dense_error() -> *const c_char;
    fn ds_set_device(device: c_int) -> c_int;
    #[cfg(test)]
    fn ds_tracked_stream_create(stream: *mut *mut c_void, flags: u32) -> c_int;
    #[cfg(test)]
    fn ds_tracked_stream_destroy(stream: *mut c_void) -> c_int;
}
// Device entry points used by the scratch allocator. In test builds a thread
// may switch them to an in-memory fake (`fake_cuda`) so allocator paths run
// without a GPU; in the server binary they are the plain native calls.
fn dev_alloc_f32(device: c_int, out: &mut *mut f32, len: usize) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::alloc(out, len);
    }
    unsafe { ds_alloc_f32(device, out, len) }
}
fn dev_free(device: c_int, ptr: *mut c_void) {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::free(ptr);
    }
    unsafe { ds_free(device, ptr) }
}
// `DS4_FREE_BATCH=1`: retire several plain buffers of one device behind one
// all-stream fence (`ds_free_batch`); otherwise one `ds_free` each. `wait`:
// the caller re-measures free memory next, so give the fence a short poll
// window (`DS4_FREE_BATCH_SPIN_US` per buffer) before deferring the frees.
fn dev_free_batch(device: c_int, ptrs: &[*mut c_void], wait: bool) {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::free_batch(ptrs, wait);
    }
    let waited = if wait { ptrs.len() } else { 0 };
    unsafe { ds_free_batch(device, ptrs.as_ptr(), ptrs.len(), waited) }
}
// Issue the deferred plain frees whose all-stream fences have completed.
fn dev_free_collect(device: c_int) {
    #[cfg(test)]
    if fake_cuda::on() {
        return;
    }
    unsafe { ds_free_collect(device, 0) }
}
fn dev_set_device(device: c_int) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return 0;
    }
    unsafe { ds_set_device(device) }
}
fn dev_upload_f32(device: c_int, dst: *mut f32, src: *const f32, len: usize) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return 0;
    }
    unsafe { ds_copy_f32(device, dst, src, len, 0) }
}
#[cfg(test)]
pub(crate) mod fake_cuda {
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;
    use std::ffi::{c_int, c_void};
    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static NEXT: Cell<usize> = const { Cell::new(0x1000) };
        static LIVE: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
        static MALLOCS: Cell<usize> = const { Cell::new(0) };
        static FREES: Cell<usize> = const { Cell::new(0) };
        static SNAPSHOTS: Cell<usize> = const { Cell::new(0) };
        static FENCE_READY: Cell<bool> = const { Cell::new(true) };
        static BATCHES: Cell<usize> = const { Cell::new(0) };
        static WAITED_BATCHES: Cell<usize> = const { Cell::new(0) };
        static FREED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }
    /// Route this thread's allocator calls to the fake until dropped.
    pub(crate) struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ON.with(|c| c.set(false));
        }
    }
    pub(crate) fn enable() -> Guard {
        ON.with(|c| c.set(true));
        Guard
    }
    pub(crate) fn on() -> bool {
        ON.with(Cell::get)
    }
    pub(super) fn alloc(out: &mut *mut f32, len: usize) -> c_int {
        let at = NEXT.with(|n| {
            let at = n.get();
            n.set(at + (len * 4).next_multiple_of(256));
            at
        });
        LIVE.with(|l| l.borrow_mut().insert(at));
        MALLOCS.with(|m| m.set(m.get() + 1));
        *out = at as *mut f32;
        0
    }
    pub(super) fn free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        assert!(LIVE.with(|l| l.borrow_mut().remove(&(ptr as usize))), "fake free of an unknown pointer");
        FREES.with(|f| f.set(f.get() + 1));
        FREED.with(|f| f.borrow_mut().push(ptr as usize));
    }
    /// One retirement fence for the whole batch (`ds_free_batch`).
    pub(super) fn free_batch(ptrs: &[*mut c_void], wait: bool) {
        BATCHES.with(|b| b.set(b.get() + 1));
        if wait {
            WAITED_BATCHES.with(|b| b.set(b.get() + 1));
        }
        for &ptr in ptrs {
            free(ptr);
        }
    }
    pub(crate) fn batches() -> usize {
        BATCHES.with(Cell::get)
    }
    /// Batches whose caller asked for the fence poll window.
    pub(crate) fn waited_batches() -> usize {
        WAITED_BATCHES.with(Cell::get)
    }
    /// Pointers freed so far on this thread, in order (drains the log).
    pub(crate) fn take_freed() -> Vec<usize> {
        FREED.with(|f| std::mem::take(&mut *f.borrow_mut()))
    }
    pub(crate) fn mallocs() -> usize {
        MALLOCS.with(Cell::get)
    }
    pub(crate) fn frees() -> usize {
        FREES.with(Cell::get)
    }
    pub(crate) fn snapshots() -> usize {
        SNAPSHOTS.with(Cell::get)
    }
    pub(crate) fn set_fence_ready(ready: bool) {
        FENCE_READY.with(|c| c.set(ready));
    }
    pub(super) fn snapshot() {
        SNAPSHOTS.with(|s| s.set(s.get() + 1));
    }
    pub(super) fn fence_ready() -> bool {
        FENCE_READY.with(Cell::get)
    }
}
fn checked(code: c_int) -> Result<()> {
    ensure!(
        code == 0,
        "{}",
        unsafe { CStr::from_ptr(ds_dense_error()) }.to_string_lossy()
    );
    Ok(())
}
// ds_alloc_f32 returns 2 only for an actual malloc refusal. In particular,
// pool setup and publication failures cannot repeat an allocation.
fn finish_f32_allocation(
    mut status: i32,
    pooled: bool,
    mut allocate: impl FnMut() -> i32,
    mut recover: impl FnMut(bool) -> Result<bool>,
) -> Result<()> {
    if status == 2 {
        recover(false)?;
        status = allocate();
        if pooled && status == 2 {
            let failure = checked(status).unwrap_err();
            if !recover(true)? {
                return Err(failure);
            }
            status = allocate();
        }
    }
    checked(status)
}

fn finish_transient_allocation(
    cache: &mut MoeCache, device: i32, len: usize, raw: &mut *mut f32, status: i32, resource: &'static str,
) -> Result<()> {
    let pooled = async_transients();
    finish_f32_allocation(status, pooled, || unsafe { ds_alloc_f32(device, raw, len) },
        |retry_failed| cache.recover_transient_allocation(device, len * size_of::<f32>(), resource, pooled, retry_failed))
}
pub fn packed_dense() -> bool {
    std::env::var_os("DS4_PACKED_DENSE").is_some_and(|v| v == "1")
}
pub fn tp_dense() -> bool {
    std::env::var_os("DS4_TP_DENSE").is_some_and(|v| v == "1")
}
/// Opt-in host wall-clock split of each prompt chunk (`DS4_PREFILL_TIMING=1`).
pub(crate) mod phase {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;
    pub(crate) const ATTENTION: usize = 0;
    pub(crate) const MOE: usize = 1;
    pub(crate) const ROUTER_WAIT: usize = 2;
    pub(crate) const ROUTES: usize = 3;
    pub(crate) const TP2_BROADCAST: usize = 4;
    pub(crate) const TP2_RANKS: usize = 5;
    pub(crate) const TP2_COLLECT: usize = 6;
    pub(crate) const ENGRAM: usize = 7;
    pub(crate) const RESIDUAL: usize = 8;
    pub(crate) const SHARED: usize = 9;
    pub(crate) const RANK_ACQUIRE: usize = 10;
    pub(crate) const RANK_LAUNCH: usize = 11;
    pub(crate) const RANK_CAPACITY: usize = 12;
    pub(crate) const UPLOAD_EVICT: usize = 13;
    pub(crate) const UPLOAD_MALLOC: usize = 14;
    pub(crate) const STAGE_WAIT: usize = 15;
    pub(crate) const STAGE_FILL: usize = 16;
    pub(crate) const STAGE_COMMIT: usize = 17;
    pub(crate) const UPLOAD_COUNT: usize = 18;
    pub(crate) const HEAD_PARALLEL_LAYERS: usize = 19;
    pub(crate) const STAGE_PREAD: usize = 20;
    pub(crate) const SHARD_LOCAL: usize = 21;
    pub(crate) const SHARD_PEER: usize = 22;
    pub(crate) const ACQ_HIT: usize = 23;
    pub(crate) const ACQ_MISS: usize = 24;
    pub(crate) const ACQ_DESC: usize = 25;
    pub(crate) const CAP_FREE: usize = 26;
    pub(crate) const CAP_RECLAIM: usize = 27;
    pub(crate) const CAP_EVICT: usize = 28;
    pub(crate) const CAP_RECLAIMED: usize = 29;
    pub(crate) const COLD_HITS: usize = 30;
    pub(crate) const EMBED: usize = 31;
    pub(crate) const ENGRAM_WAIT: usize = 32;
    pub(crate) const ENGRAM_APPLY: usize = 33;
    pub(crate) const MOVE20: usize = 34;
    pub(crate) const HC_ATTN: usize = 35;
    pub(crate) const EXPAND: usize = 36;
    pub(crate) const TAIL: usize = 37;
    const NAMES: [&str; 38] = [
        "attention",
        "moe",
        "router_wait",
        "routes",
        "tp2_broadcast",
        "tp2_ranks",
        "tp2_collect",
        "engram",
        "residual",
        "shared_expert",
        "rank_acquire_sum",
        "rank_launch_sum",
        "rank_capacity_sum",
        "upload_evict_sum",
        "upload_malloc_sum",
        "stage_wait_sum",
        "stage_fill_sum",
        "stage_commit_sum",
        "uploads_x1000",
        "head_parallel_layers_x1000",
        "stage_pread_sum",
        "shard_local_x1000",
        "shard_peer_x1000",
        "acq_hit_sum",
        "acq_miss_sum",
        "acq_desc_sum",
        "cap_free_sum",
        "cap_reclaim_sum",
        "cap_evict_sum",
        "cap_reclaimed_x1000",
        "cold_hits_x1000",
        "embed",
        "engram_wait",
        "engram_apply",
        "move20",
        "hc_attn",
        "expand",
        "tail",
    ];
    static NS: [AtomicU64; 38] = [const { AtomicU64::new(0) }; 38];
    /// Counts appear in the report divided by 1000 (`uploads_x1000_ms` = count).
    pub(crate) fn count(id: usize) {
        if start().is_some() {
            NS[id].fetch_add(1_000_000, Relaxed);
        }
    }
    pub(crate) fn start() -> Option<Instant> {
        static ON: OnceLock<bool> = OnceLock::new();
        ON.get_or_init(|| std::env::var("DS4_PREFILL_TIMING").as_deref() == Ok("1"))
            .then(Instant::now)
    }
    pub(crate) fn add(id: usize, started: Option<Instant>) {
        if let Some(t) = started {
            NS[id].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    unsafe extern "C" {
        fn ds_nvtx_push(name: *const std::ffi::c_char);
        fn ds_nvtx_pop();
    }
    /// `DS4_NVTX=1`: emit NVTX ranges for the prompt phases (Nsight only).
    fn nvtx_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS4_NVTX").as_deref() == Ok("1"))
    }
    pub(crate) struct Range(bool);
    pub(crate) fn range(name: &'static std::ffi::CStr) -> Range {
        if nvtx_on() {
            unsafe { ds_nvtx_push(name.as_ptr()) };
            Range(true)
        } else {
            Range(false)
        }
    }
    impl Drop for Range {
        fn drop(&mut self) {
            if self.0 {
                unsafe { ds_nvtx_pop() };
            }
        }
    }
    /// Host time between the previous prompt chunk's report and this chunk's
    /// start (scheduler, DSpark observe, snapshots), reported as `gap_ms`.
    static LAST_END: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    static GAP_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) fn mark_chunk_start() {
        if let Some(end) = LAST_END.lock().unwrap().take() {
            GAP_NS.store(end.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    pub(crate) fn mark_chunk_end() {
        if start().is_some() {
            *LAST_END.lock().unwrap() = Some(Instant::now());
        }
    }
    /// Discard phase time accumulated since the last report (decode steps
    /// between prompt chunks add to the same counters).
    pub(crate) fn reset() {
        if start().is_some() {
            for ns in &NS {
                ns.store(0, Relaxed);
            }
        }
    }
    pub(crate) fn report(started: Option<Instant>, label: &str) {
        let Some(t) = started else { return };
        let parts: Vec<String> = NAMES
            .iter()
            .zip(&NS)
            .map(|(name, ns)| format!("{name}_ms={:.1}", ns.swap(0, Relaxed) as f64 / 1e6))
            .collect();
        eprintln!(
            "prefill-timing {label} total_ms={:.1} gap_ms={:.1} {}",
            t.elapsed().as_secs_f64() * 1e3,
            GAP_NS.swap(0, Relaxed) as f64 / 1e6,
            parts.join(" ")
        );
    }
}
#[derive(Default)]
pub(crate) struct ScratchFence(*mut c_void);
// Owned by a single pool. CUDA permits cross-thread event queries/destruction.
unsafe impl Send for ScratchFence {}
impl Drop for ScratchFence {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ds_scratch_destroy(self.0) };
        }
    }
}
impl ScratchFence {
    fn record(device: i32) -> Result<Self> {
        let mut fence = Self::default();
        #[cfg(test)]
        if fake_cuda::on() {
            fake_cuda::snapshot();
            return Ok(fence);
        }
        checked(unsafe { ds_scratch_snapshot(device, &mut fence.0) })?;
        Ok(fence)
    }
    pub(crate) fn wait(device: i32) -> Result<()> {
        let fence = Self::record(device)?;
        checked(unsafe { ds_scratch_wait(fence.0) })
    }
    fn ready(&self) -> Result<bool> {
        let mut ready = false;
        #[cfg(test)]
        if fake_cuda::on() {
            return Ok(fake_cuda::fence_ready());
        }
        checked(unsafe { ds_scratch_query(self.0, &mut ready) })?;
        Ok(ready)
    }
}
struct Allocation {
    generation: u64,
    device: i32,
    ptr: *mut f32,
    capacity: usize,
}
// Device pointers may move between threads. Lifetime tracking fences the
// registered local and peer readers before a cached allocation is reissued.
unsafe impl Send for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        dev_free(self.device, self.ptr.cast())
    }
}
// All entries in a Rust scratch pool belong to the same device. Transfer
// ownership to the batched native retirement before their destructors run.
fn release_cached(allocations: &mut Vec<Allocation>) {
    release_cached_mode(allocations, async_transients(), free_batch(), false)
}
// `batch` (`DS4_FREE_BATCH=1`): plain buffers retire behind one shared
// all-stream fence instead of one `ds_free` (and one fence) each. The same
// buffers are freed either way; only the fence count changes.
fn release_cached_mode(allocations: &mut Vec<Allocation>, async_mode: bool, batch: bool, wait: bool) {
    if (async_mode || batch) && allocations.len() > 1 {
        let device = allocations[0].device;
        let mut pointers: Vec<_> = allocations.iter_mut().map(|a| {
            debug_assert_eq!(a.device, device);
            std::mem::replace(&mut a.ptr, ptr::null_mut()).cast()
        }).collect();
        if async_mode {
            unsafe { ds_free_scratch_batch(device, pointers.as_mut_ptr(), pointers.len()) };
        } else {
            dev_free_batch(device, &pointers, wait);
        }
    }
    allocations.clear();
}
#[derive(Default)]
pub(crate) struct Pool {
    pub(crate) peer_index: Option<crate::attention::peer_index::Cache>,
    limit: usize,
    idle: Vec<Allocation>,
    epoch: scratch_epoch::Epoch<ScratchFence>,
    elements: usize,
    /// `DS4_DECODE_ARENA=1`: decode buffers owned outside `idle`, so neither
    /// `reclaim` nor `trim` (the expert cache's and the post-prompt release)
    /// can free them. Shares this pool's mutex and reader epoch.
    arena: decode_arena::DecodeArena,
}
fn transient_pool_limit(value: Result<String, std::env::VarError>) -> Result<usize> {
    let mib = match value {
        Ok(v) => v
            .parse::<usize>()
            .context("invalid DS4_TRANSIENT_POOL_MIB")?,
        Err(std::env::VarError::NotPresent) => 256,
        Err(e) => return Err(e.into()),
    };
    Ok(mib
        .checked_mul(1 << 20)
        .context("transient pool byte limit overflow")?
        / size_of::<f32>())
}
fn scratch_recovery_margin(value: Result<String, std::env::VarError>) -> Result<usize> {
    match value {
        Ok(raw) => raw.parse::<usize>()
            .context("DS4_SCRATCH_RECOVERY_MARGIN_MIB must be a nonnegative integer")?
            .checked_mul(1 << 20)
            .context("DS4_SCRATCH_RECOVERY_MARGIN_MIB overflows bytes"),
        Err(std::env::VarError::NotPresent) => Ok(TRANSIENT_MARGIN),
        Err(e) => Err(e).context("invalid DS4_SCRATCH_RECOVERY_MARGIN_MIB"),
    }
}

const LARGE_SCRATCH_BYTES: usize = 256 << 20;

fn needs_scratch_preflight(enabled: bool, bytes: usize, pooled: bool) -> bool {
    enabled && bytes >= LARGE_SCRATCH_BYTES && !pooled
}

fn scratch_recovery_target(bytes: usize, margin: usize) -> Result<usize> {
    bytes.checked_add(margin).context("scratch size plus DS4_SCRATCH_RECOVERY_MARGIN_MIB overflows bytes")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScratchAttempt {
    Initial,
    Reservation,
    Physical,
}

pub(crate) fn allocate_plain_scratch(optimistic: bool, mut attempt: impl FnMut(ScratchAttempt) -> Result<i32>) -> Result<()> {
    let mut status = attempt(ScratchAttempt::Initial)?;
    // Native code returns 2 only for an actual malloc refusal. Retry neither
    // a failed pressure pass nor a deferred free or publication error.
    if optimistic && status == 2 {
        status = attempt(ScratchAttempt::Reservation)?;
    }
    if status == 2 {
        status = attempt(ScratchAttempt::Physical)?;
    }
    checked(status)
}

// The observer binds only its own thread. A failed sample must never change
// the worker's selected device, CUDA last error or native allocation error text.
fn sample_physical_free(device: i32) -> Option<usize> {
    std::thread::Builder::new().spawn(move || {
        unsafe extern "C" {
            fn cudaSetDevice(device: i32) -> i32;
            fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        }
        let (mut free, mut total) = (0, 0);
        unsafe {
            (cudaSetDevice(device) == 0 && cudaMemGetInfo(&mut free, &mut total) == 0)
                .then_some(free)
        }
    }).ok()?.join().ok()?
}

impl Pool {
    /// Free every idle allocation (keeps the peer index cache).
    pub(crate) fn trim(&mut self) -> usize {
        let freed = self.elements * 4;
        release_cached(&mut self.idle);
        self.elements = 0;
        freed
    }
    /// Free idle buffers until `bytes` are reclaimed. The caller measures free
    /// memory next (`capacity()`, `reserve_storage`): with `DS4_FREE_BATCH=1`
    /// the batch polls its fence briefly so those frees are visible.
    pub(crate) fn reclaim(&mut self, bytes: usize) -> usize {
        self.reclaim_mode(bytes, async_transients(), free_batch(), true)
    }
    /// `reclaim` for callers that drain the devices and collect every
    /// deferred free themselves (allocation pressure): no poll window.
    pub(crate) fn reclaim_no_wait(&mut self, bytes: usize) -> usize {
        self.reclaim_mode(bytes, async_transients(), free_batch(), false)
    }
    /// `reclaim` with the retirement mode explicit (tests). The victims and
    /// their order are the same in every mode; `batch` only retires them
    /// behind one fence after the loop instead of one `ds_free` per pop.
    fn reclaim_mode(&mut self, bytes: usize, async_mode: bool, batch: bool, wait: bool) -> usize {
        let mut reclaimed = 0;
        // `DS4_RECLAIM_LARGE_FIRST=1`: free the largest idle buffers first
        // (prompt leftovers). The small per-layer decode transients stay
        // pooled, so the next layer does not cudaMalloc them again.
        if reclaim_large_first() || reclaim_min_elements() > 0 {
            self.idle.sort_unstable_by_key(|a| a.capacity);
        }
        // `DS4_RECLAIM_MIN_MIB=n`: idle buffers below n MiB (the per-layer
        // decode transients) are never reclaimed; once the prompt leftovers
        // are gone the expert cache evicts its own slots instead of freeing
        // buffers the next layer re-allocates.
        let floor = reclaim_min_elements();
        let mut victims = Vec::new();
        while reclaimed < bytes {
            if floor > 0 && self.idle.last().is_some_and(|a| a.capacity < floor) {
                break;
            }
            let Some(a) = self.idle.pop() else { break };
            self.elements -= a.capacity;
            reclaimed += a.capacity * 4;
            if async_mode || batch {
                victims.push(a);
            }
        }
        release_cached_mode(&mut victims, async_mode, batch, wait);
        if reclaimed < bytes {
            if let Some(cache) = self.peer_index.take() {
                reclaimed += cache.bytes();
                drop(cache);
            }
        }
        reclaimed
    }
    /// The caller holds this pool's lock across the all-device drain and removal.
    /// Prefer a single fitting buffer, otherwise release the largest one available.
    pub(crate) fn reclaim_drained_plain(&mut self, missing: usize, free: impl FnOnce(*mut c_void) -> Result<()>) -> Result<Option<usize>> {
        let needed = missing.div_ceil(size_of::<f32>());
        let Some((index, _)) = self.idle.iter().enumerate().min_by_key(|(_, a)| {
            if a.capacity >= needed { (false, a.capacity) } else { (true, usize::MAX - a.capacity) }
        }) else { return Ok(None) };
        let mut allocation = self.idle.swap_remove(index);
        self.elements -= allocation.capacity;
        let bytes = allocation.capacity * size_of::<f32>();
        // A CUDA error may follow a submitted free. Never return this pointer
        // to the pool or let its destructor issue a second free.
        free(std::mem::replace(&mut allocation.ptr, ptr::null_mut()).cast())?;
        Ok(Some(bytes))
    }

    // A real OOM justifies waiting for a retired allocation and accepting a
    // larger size class. Keep the mutex across the reader fence and removal.
    fn reuse_after_oom(&mut self, len: usize, wait: impl FnOnce() -> Result<()>) -> Result<Option<Allocation>> {
        let candidate = self.idle.iter().enumerate()
            .filter(|(_, a)| a.capacity >= len)
            .min_by_key(|(_, a)| (a.generation > self.epoch.completed(), a.capacity))
            .map(|(index, _)| index);
        let Some(index) = candidate else { return Ok(None) };
        if self.idle[index].generation > self.epoch.completed() {
            wait()?;
            // Every current idle entry predates the snapshot. Returns after
            // releasing this mutex still receive a later epoch.
            for a in &mut self.idle {
                a.generation = self.epoch.completed();
            }
        }
        let allocation = self.idle.swap_remove(index);
        self.elements -= allocation.capacity;
        Ok(Some(allocation))
    }

    // Retire all scratch, including singletons, through the checked batch
    // path. Ownership transfers once, even if CUDA stops mid-batch.
    fn trim_after_oom(&mut self, retire: impl FnOnce(i32, &mut [*mut c_void]) -> Result<()>) -> Result<usize> {
        let Some(first) = self.idle.first() else { return Ok(0) };
        let device = first.device;
        let mut pointers: Vec<_> = self.idle.iter_mut().map(|a| {
            debug_assert_eq!(device, a.device);
            std::mem::replace(&mut a.ptr, ptr::null_mut()).cast()
        }).collect();
        let bytes = std::mem::take(&mut self.elements) * size_of::<f32>();
        self.idle.clear();
        retire(device, &mut pointers)?;
        Ok(bytes)
    }

    /// Reissue an idle arena buffer whose readers have retired. As in
    /// `checkout`, a miss with a quarantined fit may advance the epoch.
    fn arena_checkout(
        &mut self,
        len: usize,
        advance: impl FnOnce(&mut scratch_epoch::Epoch<ScratchFence>) -> Result<()>,
    ) -> Result<Option<Allocation>> {
        let mut index = self.arena.best_ready(len, self.epoch.completed());
        if index.is_none() && self.arena.quarantined_fit(len, self.epoch.completed()) {
            let completed = self.epoch.completed();
            advance(&mut self.epoch)?;
            if completed != self.epoch.completed() {
                index = self.arena.best_ready(len, self.epoch.completed());
            }
        }
        Ok(index.map(|i| self.arena.take(i)))
    }

    /// Last resort of the allocation recovery (no evictable expert slot is
    /// left): free the arena's idle buffers. Plain frees are deferred behind
    /// the same all-stream fence as any scratch free.
    pub(crate) fn release_arena_idle(&mut self) -> usize {
        let released = self.arena.release_idle();
        released.iter().map(|a| a.capacity * size_of::<f32>()).sum()
    }

    pub(crate) fn trim_scratch_checked(&mut self) -> Result<usize> {
        self.trim_after_oom(|dev, pointers| checked(unsafe {
            ds_free_scratch_batch(dev, pointers.as_mut_ptr(), pointers.len())
        }))
    }

    fn checkout(
        &mut self,
        len: usize,
        advance: impl FnOnce(&mut scratch_epoch::Epoch<ScratchFence>) -> Result<()>,
    ) -> Result<Option<Allocation>> {
        let mut index = self.best_ready(len);
        if index.is_none() && self.epoch.has_retirements() && self.idle.iter().any(|a| {
            a.generation > self.epoch.completed() && self.fits(a.capacity, len)
        }) {
            let completed = self.epoch.completed();
            advance(&mut self.epoch)?;
            if completed != self.epoch.completed() {
                index = self.best_ready(len);
            }
        }
        Ok(index.map(|i| {
            let a = self.idle.swap_remove(i);
            self.elements -= a.capacity;
            a
        }))
    }

    fn best_ready(&self, len: usize) -> Option<usize> {
        self.idle.iter().enumerate()
            .filter(|(_, a)| a.generation <= self.epoch.completed() && self.fits(a.capacity, len))
            .min_by_key(|(_, a)| a.capacity)
            .map(|(i, _)| i)
    }
    fn fits(&self, allocation: usize, requested: usize) -> bool {
        allocation >= requested
            && (self.limit <= (64 << 20)
                || allocation <= requested.saturating_add((requested / 4).max(16384))
                || ((pool_classes() || pool_classes_decode()) && allocation == class_capacity(requested)))
    }
}
/// `DS4_POOL_CLASSES` (default 1): transient buffers are allocated with a
/// size-class capacity (geometric steps of 2^(1/4), ≤ 19 % slack above 16k
/// elements) so decode steps with varying row counts reuse idle buffers
/// instead of pairing a cudaMalloc with a device-synchronising cudaFree per
/// layer (the round-22 C6 profile: ~2 of each per layer, 13 % of the window).
/// Default OFF: decode was flat, but fresh 196k prompts were 6 % slower with
/// classes on (20.63 -> 21.95 s, 2026-11-30): rounded-up prompt-sized buffers
/// keep the cache from reclaiming the pool slack.
pub(crate) fn pool_classes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_POOL_CLASSES").as_deref() == Ok("1"))
}
pub(crate) static FULL_DENSE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) fn decode_full_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_FULL_DENSE").as_deref() == Ok("1"))
}
pub(crate) fn decode_peer_move() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_PEER_MOVE").as_deref() == Ok("1"))
}
/// `DS4_FREE_BATCH=1`: the idle-pool reclaim and trim retire their plain
/// buffers behind one all-stream fence per batch (`ds_free_batch`) instead of
/// one per buffer. Same buffers, same cudaFree count; ~15 fewer CUDA API
/// calls (event records/waits, event create/destroy) per freed buffer.
pub(crate) fn free_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_FREE_BATCH").as_deref() == Ok("1"))
}
pub(crate) fn async_transients() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_ASYNC_TRANSIENTS").as_deref() == Ok("1"))
}
fn scratch_lifetime_fencing_enabled(async_alloc: bool, free_all_devices: bool) -> bool {
    async_alloc || free_all_devices
}
fn free_all_devices_tracking(value: &str) -> bool {
    value.starts_with('1')
}
fn scratch_lifetime_fencing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        scratch_lifetime_fencing_enabled(
            async_transients(),
            std::env::var_os("DS4_FREE_ALL_DEVICES")
                .is_some_and(|value| free_all_devices_tracking(&value.to_string_lossy())),
        )
    })
}
pub(crate) fn reserve_on_fail() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RESERVE_ON_FAIL").as_deref() == Ok("1"))
}
/// `DS4_POOL_CLASSES=2`: size classes for decode allocations only (prompt
/// buffers keep exact sizes; classes everywhere cost fresh 196k prompts 6 %).
pub(crate) fn pool_classes_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_POOL_CLASSES").as_deref() == Ok("2"))
}
pub(crate) fn reclaim_min_elements() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_RECLAIM_MIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) << 18
    })
}
pub(crate) fn reclaim_large_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RECLAIM_LARGE_FIRST").as_deref() == Ok("1"))
}
/// `DS4_POOL_EVICT=1`: a full pool evicts its largest idle allocations that are
/// bigger than the one being released, so the released one is kept. Without it,
/// a pool filled by prompt-sized leftovers (any fresh multi-chunk prompt) freed
/// and re-allocated every decode transient: varied decode C4 ~10 % slower after
/// one fresh 24k prompt (2026-11-30).
pub(crate) fn pool_evict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_POOL_EVICT").as_deref() == Ok("1"))
}
/// `DS4_ALLOC_TRACE=1` (diagnostic, slow): histogram of the call sites that
/// miss the transient pool and allocate, logged every 20 s.
fn alloc_trace(elements: usize, tag: &str) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS4_ALLOC_TRACE").as_deref() == Ok("1")) {
        return;
    }
    static SITES: Mutex<Option<(std::time::Instant, HashMap<String, (usize, usize)>)>> = Mutex::new(None);
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut frames = Vec::new();
    let mut take = false;
    for line in bt.lines() {
        let line = line.trim();
        if let Some((_, name)) = line.split_once(": ") {
            if name.starts_with("ds4_flash_rs::") {
                let short = name.trim_start_matches("ds4_flash_rs::");
                let short = short.split("::h").next().unwrap_or(short);
                if short.contains("alloc_trace") || short.starts_with("runtime::Runtime::buffer") {
                    take = true;
                    continue;
                }
                if take {
                    frames.push(short.to_string());
                    if frames.len() == 3 {
                        break;
                    }
                }
            }
        }
    }
    let key = if tag.is_empty() { frames.join(" < ") } else { format!("[{tag}] {}", frames.join(" < ")) };
    let mut guard = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let (start, map) = guard.get_or_insert_with(|| (std::time::Instant::now(), HashMap::new()));
    let e = map.entry(key).or_insert((0, 0));
    e.0 += 1;
    e.1 = e.1.max(elements);
    if start.elapsed().as_secs() >= 20 {
        let mut v: Vec<_> = map.drain().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (k, (n, max)) in v.iter().take(15) {
            eprintln!("alloc trace: {n} allocs (max {max} elements) {k}");
        }
        *start = std::time::Instant::now();
    }
}

pub(crate) fn class_capacity(len: usize) -> usize {
    if len <= 16384 {
        return len;
    }
    // Smallest 2^(k/4) step at or above len, rounded to 256 elements.
    let mut cap = 16384usize;
    let mut k = 0u32;
    while cap < len {
        k += 1;
        cap = ((16384f64 * 2f64.powf(k as f64 / 4.)).ceil() as usize).div_ceil(256) * 256;
    }
    cap
}
fn buffer_fill() -> Option<c_int> {
    static FILL: std::sync::OnceLock<Option<c_int>> = std::sync::OnceLock::new();
    *FILL.get_or_init(|| match std::env::var("DS4_BUFFER_FILL").as_deref() {
        Ok("zero") => Some(0),
        Ok("nan") => Some(0xff),
        _ => None,
    })
}
pub struct Dev {
    allocation: Option<Allocation>,
    pool: Arc<Mutex<Pool>>,
    len: usize,
    /// Owned by the pool's decode arena: returns there when dropped.
    arena: bool,
}
/// Synchronous read of a device range without a `Runtime` (snapshots of state
/// kept on the device); restores the caller's current device.
pub(crate) fn read_dev(input: &Dev, start: usize, len: usize) -> Result<Vec<f32>> {
    ensure!(
        start.checked_add(len).is_some_and(|end| end <= input.len()),
        "invalid device read range"
    );
    let mut out = vec![0.; len];
    if len == 0 {
        return Ok(out);
    }
    let mut current = 0;
    unsafe { cudaGetDevice(&mut current) };
    let copied =
        checked(unsafe { ds_copy_f32(input.device(), out.as_mut_ptr(), input.as_ptr().add(start), len, 1) });
    checked(unsafe { ds_set_device(current) })?;
    copied?;
    Ok(out)
}

impl Dev {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn as_ptr(&self) -> *const f32 {
        self.allocation.as_ref().unwrap().ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.allocation.as_ref().unwrap().ptr
    }
    pub(crate) fn device(&self) -> i32 {
        self.allocation.as_ref().unwrap().device
    }
    /// Release session storage at eviction, bypassing the transient buffer pool.
    pub(crate) fn release(mut self) {
        if self.arena {
            if let Some(a) = &self.allocation {
                self.pool.lock().unwrap_or_else(|e| e.into_inner()).arena.forget(a.capacity);
            }
        }
        drop(self.allocation.take());
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        let Some(mut a) = self.allocation.take() else {
            return;
        };
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if self.arena {
            // Always quarantined behind the reader epoch, whatever
            // `DS4_FREE_ALL_DEVICES` says (see `decode_arena`).
            let generation = pool.epoch.retire();
            pool.arena.give_back(a, generation);
            return;
        }
        if (pool_classes() || pool_evict()) && a.capacity <= pool.limit {
            // A full pool keeps the most recent working set: drop the largest
            // idle allocations (prompt-sized leftovers) until this one fits,
            // instead of freeing every decode transient on every layer.
            let mut victims = Vec::new();
            while a.capacity > pool.limit - pool.elements {
                let Some((i, _)) = pool
                    .idle
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| pool_classes() || x.capacity > a.capacity)
                    .max_by_key(|(_, x)| x.capacity)
                else {
                    break;
                };
                let victim = pool.idle.swap_remove(i);
                pool.elements -= victim.capacity;
                if async_transients() {
                    victims.push(victim);
                }
            }
            release_cached(&mut victims);
        }
        if a.capacity <= pool.limit - pool.elements {
            pool.elements += a.capacity;
            if scratch_lifetime_fencing() {
                a.generation = pool.epoch.retire();
            }
            pool.idle.push(a);
        }
    }
}
fn scratch_pools(devices: [i32; 2], limit: usize, arena: Option<decode_arena::Config>) -> HashMap<i32, Arc<Mutex<Pool>>> {
    let arena = arena.unwrap_or(decode_arena::Config { limit: 0, idle_steps: 0 });
    devices
        .into_iter()
        .map(|d| {
            (
                d,
                Arc::new(Mutex::new(Pool {
                    limit,
                    arena: decode_arena::DecodeArena::new(d, arena),
                    ..Pool::default()
                })),
            )
        })
        .collect()
}
struct Matrix {
    peer: Option<parallel_dense::PeerWeight>,
    /// `DS4_DECODE_FULL_DENSE=1`: an owner-side copy of all rows of a
    /// tensor-parallel weight, used by decode so a projection needs no
    /// cross-GPU handoff.
    full: *mut c_void,
    device: i32,
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    mode: c_int,
    round_output: bool,
}
impl Drop for Matrix {
    fn drop(&mut self) {
        if !self.full.is_null() {
            unsafe { ds_free(self.device, self.full) }
        }
        unsafe { ds_free(self.device, self.ptr) }
    }
}
pub struct Runtime {
    pub weights: Arc<Weights>,
    pub device: i32,
    pub moe_cache: MoeCache,
    pub(crate) attention_scratch: crate::attention::Workspace,
    pub verification: bool,
    pub(crate) target_prefill: bool,
    /// One-shot (`DS4_Y_BF16`): the next MoE forward returns its output as
    /// BF16 (half-length `Dev`) for the fused residual expand that consumes it.
    pub(crate) moe_y_b16: bool,
    pub(crate) tp_index: bool,
    peer_prefill_boundary: bool,
    /// `DS4_HOME=<0|1>`: every layer runs on this device (the session home);
    /// unset = the layer-staged policy (layers 0–19 on the first device,
    /// 20–39 on the second).
    home: Option<i32>,
    /// The current session's home (set by the model before any per-session
    /// GPU work); overrides the layer-staged policy when set.
    session_home: Option<i32>,
    pub(crate) gpu_pair_pool: bool,
    /// Set while a tensor-parallel decode attention layer runs: the
    /// head-parallel helpers then accept decode-sized verification batches.
    pub(crate) decode_tp_active: bool,
    prefill_tiles: i32,
    verification_tiles: i32,
    head_row_tiles: bool,
    packed: bool,
    parallel: Option<parallel_dense::ParallelDense>,
    pub(crate) devices: [i32; 2],
    pools: HashMap<i32, Arc<Mutex<Pool>>>,
    scratch_margin: usize,
    scratch_trace: bool,
    scratch_preflight: bool,
    /// `DS4_DECODE_ARENA=1` (and not disabled by async transients).
    arena_enabled: bool,
    /// Set by the model while the decode part of a scheduler step runs.
    arena_scope: bool,
    /// Set around allocations that must stay pooled (peer-written
    /// destinations, other-device buffers, cached vectors).
    arena_bypass: bool,
    vectors: HashMap<String, Dev>,
    matrices: HashMap<String, Matrix>,
    // Head-parallel prefill: upper output rows of grouped matrices on the peer.
    upper_rows: HashMap<String, parallel_dense::PeerWeight>,
    /// Decode tensor parallelism: the lower half of a grouped matrix's rows as
    /// a standalone matrix on the owner (pointer kept for the process).
    lower_rows: HashMap<String, usize>,
    contexts: HashMap<i32, *mut c_void>,
}
// All CUDA handles and mutable caches belong to the single locked inference worker.
// Native entry points bind the current OS thread to the requested CUDA device.
unsafe impl Send for Runtime {}
impl Runtime {
    pub fn open(path: &Path, devices: [i32; 2]) -> Result<Self> {
        ensure!(
            devices[0] != devices[1],
            "two distinct CUDA devices required"
        );
        ensure!(
            !crate::attention::flash_prefill() || cfg!(feature = "flashinfer-prefill"),
            "DS4_FLASHINFER_PREFILL requires the flashinfer-prefill build feature"
        );
        crate::moe::recipe_prefill_enabled()?;
        crate::moe::tp2_prefill_enabled()?;
        let scratch_margin = scratch_recovery_margin(std::env::var("DS4_SCRATCH_RECOVERY_MARGIN_MIB"))?;
        let scratch_trace = crate::moe::switch("DS4_SCRATCH_RECOVERY_TRACE", false)?;
        let scratch_preflight = crate::moe::switch("DS4_SCRATCH_PREFLIGHT", false)?;
        let mut weights = Weights::open(path)?;
        match std::env::var("DS4_DRAFTER").as_deref() {
            Ok("code") => weights.overlay_mtp(&path.join("drafter-code-k7"))?,
            Ok("released" | "none") | Err(_) => (),
            Ok(name) => anyhow::bail!("unknown DS4_DRAFTER {name}"),
        }
        weights.lock_engram()?;
        let configured_tiles = |name: &str| -> Result<i32> {
            match std::env::var(name).as_deref() {
                Ok("4") => Ok(4),
                Ok("2") => Ok(2),
                Ok("1") | Err(std::env::VarError::NotPresent) => Ok(1),
                _ => anyhow::bail!("{name} must be 1, 2 or 4"),
            }
        };
        let tp_index = match std::env::var("DS4_TP2_INDEX").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => anyhow::bail!("DS4_TP2_INDEX must be 0 or 1"),
        };
        let limit = transient_pool_limit(std::env::var("DS4_TRANSIENT_POOL_MIB"))?;
        let requested = decode_arena::config(
            std::env::var("DS4_DECODE_ARENA"),
            std::env::var("DS4_DECODE_ARENA_MIB"),
            std::env::var("DS4_DECODE_ARENA_IDLE_STEPS"),
        )?;
        let (arena, refused) = decode_arena::effective(requested, async_transients(), scratch_lifetime_fencing());
        if let Some(reason) = refused {
            eprintln!("decode arena: DS4_DECODE_ARENA=1 refused, running without the arena: {reason}");
        }
        if let Some(c) = arena {
            eprintln!("decode arena: on, limit_bytes={} per device, idle_steps={}", c.limit * size_of::<f32>(), c.idle_steps);
        }
        decode_arena::publish_enabled(arena.is_some());
        let pools = scratch_pools(devices, limit, arena);
        let mut moe_cache = MoeCache::default();
        moe_cache.execution_devices = devices.to_vec();
        if limit > (64 << 20) || tp_index {
            for (&dev, pool) in &pools {
                moe_cache.reclaimable.insert(dev, Arc::downgrade(pool));
            }
        }
        let mut rt = Self {
            tp_index,
            weights: Arc::new(weights),
            device: devices[0],
            devices,
            moe_cache,
            attention_scratch: Default::default(),
            verification: false,
            target_prefill: false,
            moe_y_b16: false,
            home: match std::env::var("DS4_HOME").as_deref() {
                Ok("0") => Some(devices[0]),
                Ok("1") => Some(devices[1]),
                Ok("") | Err(std::env::VarError::NotPresent) => None,
                _ => anyhow::bail!("DS4_HOME must be 0 or 1"),
            },
            session_home: None,
            peer_prefill_boundary: match std::env::var("DS4_TP2_PEER_BOUNDARY").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("DS4_TP2_PEER_BOUNDARY must be 0 or 1"),
            },
            gpu_pair_pool: crate::attention::prefill_gpu_pool_pairs(),
            decode_tp_active: false,
            prefill_tiles: configured_tiles("DS4_PREFILL_MX_TILES")?,
            verification_tiles: configured_tiles("DS4_VERIFY_MX_TILES")?,
            head_row_tiles: match std::env::var("DS4_HEAD_ROW_TILES").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("DS4_HEAD_ROW_TILES must be 0 or 1"),
            },
            packed: packed_dense(),
            parallel: None,
            pools,
            scratch_margin,
            scratch_trace,
            scratch_preflight,
            arena_enabled: arena.is_some(),
            arena_scope: false,
            arena_bypass: false,
            vectors: HashMap::new(),
            matrices: HashMap::new(),
            upper_rows: HashMap::new(),
            lower_rows: HashMap::new(),
            contexts: HashMap::new(),
        };
        if let Ok(path) = std::env::var("DS4_COLD_PLAN") {
            if !path.is_empty() {
                crate::moe::load_cold_plan(&rt.weights, &path)?;
                crate::moe::load_hot_set(&mut rt)?;
                crate::moe::init_cpu_experts()?;
            }
        }
        for dev in devices {
            let mut ctx = ptr::null_mut();
            checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
            rt.contexts.insert(dev, ctx);
        }
        if tp_dense() {
            rt.parallel = Some(parallel_dense::ParallelDense::new(devices)?);
        }
        Ok(rt)
    }
    pub(crate) fn index_pool(&self, device: i32) -> Arc<Mutex<Pool>> {
        self.pools[&device].clone()
    }
    /// `DS4_DEBUG_SYNC=1`: synchronize both inference GPUs and report the
    /// first asynchronous fault against `stage`. Diagnostic only; very slow.
    /// Unconditional variant of `debug_sync` for targeted diagnostics.
    pub(crate) fn debug_sync_force(&self, stage: &str) -> Result<()> {
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
        }
        for dev in self.devices {
            checked(unsafe { ds_set_device(dev) })?;
            let code = unsafe { cudaDeviceSynchronize() };
            if code != 0 {
                eprintln!("debug-sync fault after {stage} on device {dev}: CUDA error {code}");
                unsafe { cudaGetLastError() };
                anyhow::bail!("CUDA error {code} after {stage} on device {dev}");
            }
        }
        checked(unsafe { ds_set_device(self.device) })?;
        Ok(())
    }

    /// `DS4_ACT_TRACE=1` (diagnostic): print a checksum of a device tensor.
    pub(crate) fn trace_act(&self, label: &str, t: &Dev) -> Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS4_ACT_TRACE").as_deref() == Ok("1")) {
            return Ok(());
        }
        let host = self.to_host(t)?;
        let (mut sum, mut abs, mut hash) = (0f64, 0f64, 0xcbf29ce484222325u64);
        for &v in &host {
            sum += v as f64;
            abs += (v as f64).abs();
            hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        eprintln!(
            "act-trace {label}: n={} sum={sum:.6e} abs={abs:.6e} hash={hash:016x}",
            host.len()
        );
        Ok(())
    }

    pub(crate) fn debug_sync(&self, stage: &str) -> Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS4_DEBUG_SYNC").as_deref() == Ok("1")) {
            return Ok(());
        }
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
        }
        for dev in self.devices {
            checked(unsafe { ds_set_device(dev) })?;
            let code = unsafe { cudaDeviceSynchronize() };
            if code != 0 {
                eprintln!("debug-sync fault after {stage} on device {dev}: CUDA error {code}");
                unsafe { cudaGetLastError() };
                anyhow::bail!("CUDA error {code} after {stage} on device {dev}");
            }
        }
        if !stage.contains("layer") {
            eprintln!("debug-sync ok: {stage}");
        }
        checked(unsafe { ds_set_device(self.device) })
    }
    /// Dense weights are cached per device (`name@device`), so a layer's
    /// matrices can live on both GPUs when a session's home asks for them.
    fn mkey(&self, name: &str) -> String {
        format!("{name}@{}", self.device)
    }
    pub fn peer_device(&self) -> i32 {
        self.devices[usize::from(self.device == self.devices[0])]
    }
    pub fn layer(&mut self, layer: usize) -> Result<()> {
        self.device = self
            .session_home
            .or(self.home)
            .unwrap_or(self.stage_owner(layer));
        checked(unsafe { ds_set_device(self.device) })
    }
    /// Bind the following per-session work to the session's home device.
    /// With a home the current device moves there at once (sampling, drafts
    /// and snapshots run before any `layer()` call); `None` only clears it.
    pub(crate) fn set_home(&mut self, home: Option<i32>) {
        self.session_home = home;
        if let Some(device) = home {
            self.device = device;
            // A valid device index cannot fail to bind; `layer()` rechecks.
            unsafe { ds_set_device(device) };
        }
    }
    /// `DS4_HOME_TRACE=1`: log home bindings and window placements (diagnostic).
    pub(crate) fn home_trace() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS4_HOME_TRACE").as_deref() == Ok("1"))
    }
    /// `DS4_HOMES=2`: sessions alternate between the two GPUs as their home
    /// (attention state and owner-only work for all 40 layers); 1 = the
    /// layer-staged policy for everyone.
    pub(crate) fn homes() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| match std::env::var("DS4_HOMES").as_deref() {
            Ok("2") => 2,
            _ => 1,
        })
    }
    /// Home device for the `index`-th admitted session, or `None` under the
    /// layer-staged policy.
    pub(crate) fn home_for(&self, index: usize) -> Option<i32> {
        (Self::homes() == 2).then(|| self.devices[index % 2])
    }
    /// The device that holds the layer's owner share of the pinned hot set
    /// (even experts): the first device for layers 0–19, the second for 20–39.
    pub(crate) fn stage_owner(&self, layer: usize) -> i32 {
        self.devices[usize::from(layer >= 20)]
    }
    /// True when the current device runs a layer whose pinned owner share
    /// lives on the other device (a session home on the other stage): the
    /// primary then takes the odd experts and the peer the even ones.
    pub(crate) fn swapped_roles(&self, layer: usize) -> bool {
        self.device != self.stage_owner(layer)
    }
    /// Return every pool's idle transient buffers to the device, so the expert
    /// cache can use that memory again (a prompt grows the pools by evicting
    /// expert slots; decode then ran ~10 % slower with the memory held idle).
    pub(crate) fn trim_pools(&mut self) -> usize {
        let mut freed = 0;
        for pool in self.pools.values() {
            freed += pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
        }
        freed
    }
    fn trace_plain_scratch(&self, len: usize, bytes: usize, attempt: ScratchAttempt, phase: &str, status: &str) {
        let device = self.device;
        let physical_free = sample_physical_free(device)
            .map_or_else(|| "unknown".into(), |free| free.to_string());
        let (idle_buffers, idle_bytes) = {
            let pool = self.pools[&device].lock().unwrap_or_else(|e| e.into_inner());
            (pool.idle.len(), pool.elements * size_of::<f32>())
        };
        let (resident_slots, resident_bytes, evictable_slots, evictable_bytes) =
            self.moe_cache.scratch_expert_usage(device);
        let margin_bytes = self.scratch_margin;
        let requested_bytes = len * size_of::<f32>();
        eprintln!("scratch-trace device={device} requested_bytes={requested_bytes} buffer_bytes={bytes} margin_bytes={margin_bytes} attempt={attempt:?} phase={phase} status={status} physical_free={physical_free} idle_scratch_buffers={idle_buffers} idle_scratch_bytes={idle_bytes} resident_slots={resident_slots} resident_expert_bytes={resident_bytes} evictable_slots={evictable_slots} evictable_expert_bytes={evictable_bytes}");
    }

    fn new_plain_scratch(&mut self, len: usize, capacity: usize, bytes: usize, raw: &mut *mut f32, optimistic: bool, preflight: bool) -> Result<()> {
        allocate_plain_scratch(optimistic && !preflight, |attempt| {
            let trace = self.scratch_trace && (attempt != ScratchAttempt::Initial || bytes >= LARGE_SCRATCH_BYTES);
            if preflight {
                let target = scratch_recovery_target(bytes, self.scratch_margin)?;
                self.moe_cache.preflight_plain_scratch(self.device, &self.pools[&self.device],
                    bytes, target, attempt, self.scratch_trace)?;
            }
            if !preflight && attempt != ScratchAttempt::Initial {
                if trace {
                    self.trace_plain_scratch(len, bytes, attempt, "before-recovery", "oom");
                }
                let target = scratch_recovery_target(bytes, self.scratch_margin)?;
                let recovered = match attempt {
                    ScratchAttempt::Reservation => self.moe_cache.reserve_plain_scratch(self.device, bytes, target),
                    ScratchAttempt::Physical => self.moe_cache.recover_plain_scratch(self.device, target),
                    ScratchAttempt::Initial => unreachable!(),
                };
                if trace {
                    let status = if recovered.is_ok() { "ok" } else { "failed" };
                    self.trace_plain_scratch(len, bytes, attempt, "after-recovery", status);
                }
                recovered?;
            } else if trace {
                self.trace_plain_scratch(len, bytes, attempt, "before-allocation", "pending");
            }
            let status = dev_alloc_f32(self.device, raw, capacity);
            if trace || (self.scratch_trace && status == 2) {
                self.trace_plain_scratch(len, bytes, attempt, "after-allocation", &status.to_string());
            }
            Ok(status)
        })
    }

    /// Enter or leave the decode part of a scheduler step (drafting and the
    /// target verification pass). With `DS4_DECODE_ARENA=1` the transients
    /// allocated meanwhile come from the device's decode arena.
    pub(crate) fn set_decode_arena_scope(&mut self, on: bool) {
        self.arena_scope = on && self.arena_enabled;
        // The decode expert-fill counter runs in both A/B arms.
        decode_arena::set_scope(on);
        if self.arena_scope {
            // One step on the arena clock; buffers idle past
            // `DS4_DECODE_ARENA_IDLE_STEPS` are freed (fenced `ds_free`).
            for (&device, pool) in &self.pools {
                let aged = pool.lock().unwrap_or_else(|e| e.into_inner()).arena.tick();
                if !aged.is_empty() {
                    drop(aged);
                    dev_free_collect(device);
                }
            }
        }
    }

    /// A transient that must stay in the pooled path even inside the decode
    /// scope: its memory is written or read by the peer GPU's copy engine or a
    /// side stream outside this device's main-stream order (MoE peer-collect
    /// destinations).
    pub(crate) fn pooled_buffer(&mut self, len: usize) -> Result<Dev> {
        let saved = std::mem::replace(&mut self.arena_bypass, true);
        let result = self.buffer(len);
        self.arena_bypass = saved;
        result
    }

    // Allocate a new plain scratch buffer of `capacity` elements: reserve first
    // unless `DS4_RESERVE_ON_FAIL` tries the allocation first, with the large
    // scratch preflight and OOM recovery of `new_plain_scratch`.
    fn buffer_new_plain(&mut self, len: usize, capacity: usize) -> Result<*mut f32> {
        let mut raw = ptr::null_mut();
        let bytes = capacity.checked_mul(size_of::<f32>()).context("scratch buffer size overflow")?;
        let optimistic = reserve_on_fail();
        let preflight = needs_scratch_preflight(self.scratch_preflight, bytes, false);
        if !optimistic && !preflight {
            self.moe_cache.reserve_transient(self.device, bytes)?;
        }
        self.new_plain_scratch(len, capacity, bytes, &mut raw, optimistic, preflight)?;
        Ok(raw)
    }

    fn buffer_hand_out(&self, allocation: Allocation, len: usize, pool: Arc<Mutex<Pool>>, arena: bool) -> Result<Dev> {
        // `DS4_BUFFER_FILL=zero|nan` (diagnostic): overwrite every handed-out
        // transient so results cannot depend on stale pool contents.
        if let Some(value) = buffer_fill() {
            let filled = checked(unsafe {
                ds_fill_bytes(self.device, allocation.ptr as *mut c_void, len * 4, value)
            });
            if let Err(error) = filled {
                if arena {
                    // The allocation is freed on return: it leaves the arena.
                    pool.lock().unwrap_or_else(|e| e.into_inner()).arena.forget(allocation.capacity);
                }
                return Err(error);
            }
        }
        Ok(Dev {
            allocation: Some(allocation),
            len,
            pool,
            arena,
        })
    }

    pub fn buffer(&mut self, len: usize) -> Result<Dev> {
        ensure!(
            len > 0 && len <= isize::MAX as usize / 4,
            "invalid device buffer size"
        );
        let pool = self.pools[&self.device].clone();
        let mut arena_miss = false;
        if self.arena_scope && !self.arena_bypass && !self.target_prefill {
            let cached = {
                let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
                p.arena_checkout(len, |epoch| {
                    epoch.advance(|| ScratchFence::record(self.device), ScratchFence::ready)
                })?
            };
            if let Some(a) = cached {
                decode_arena::hit();
                return self.buffer_hand_out(a, len, pool, true);
            }
            let capacity = decode_arena::class(len);
            let admitted = {
                let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
                // Evicted idle buffers are freed here, each behind ds_free's
                // all-stream fence.
                let (admitted, evicted) = p.arena.admit(len, capacity);
                if !evicted.is_empty() {
                    drop(evicted);
                    // Return the bytes whose fences already completed before
                    // the allocation below reserves or measures free VRAM.
                    dev_free_collect(self.device);
                }
                admitted
            };
            if admitted {
                alloc_trace(capacity, "arena-grow");
                match self.buffer_new_plain(len, capacity) {
                    Ok(raw) => {
                        decode_arena::grow();
                        let a = Allocation { generation: 0, device: self.device, ptr: raw, capacity };
                        return self.buffer_hand_out(a, len, pool, true);
                    }
                    Err(error) => {
                        pool.lock().unwrap_or_else(|e| e.into_inner()).arena.cancel(capacity);
                        return Err(error);
                    }
                }
            }
            // Over the cap: today's pooled path serves it (counted).
            decode_arena::fallback();
            arena_miss = true;
        }
        let cached = {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.checkout(len, |epoch| {
                epoch.advance(|| ScratchFence::record(self.device), ScratchFence::ready)
            })?
        };
        let allocation = if let Some(a) = cached {
            a
        } else {
            let capacity = if pool_classes() || (pool_classes_decode() && !self.target_prefill) {
                class_capacity(len)
            } else {
                len
            };
            alloc_trace(capacity, if arena_miss { "arena-fallback" } else { "" });
            let mut raw = ptr::null_mut();
            let bytes = capacity.checked_mul(size_of::<f32>()).context("scratch buffer size overflow")?;
            let optimistic = reserve_on_fail();
            let pooled = async_transients();
            let preflight = needs_scratch_preflight(self.scratch_preflight, bytes, pooled);
            if !optimistic && !preflight {
                self.moe_cache.reserve_transient(self.device, bytes)?;
            }
            let mut recovered = None;
            if pooled {
                let status = unsafe { ds_alloc_f32(self.device, &mut raw, capacity) };
                if status == 2 {
                    let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = pool.elements * size_of::<f32>();
                    recovered = pool.reuse_after_oom(len, || ScratchFence::wait(self.device))?;
                    if let Some(a) = &recovered {
                        static REUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let n = REUSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            eprintln!("scratch OOM reuse_count={n} device={} requested_bytes={bytes} idle_bytes={idle} reused_bytes={}",
                                self.device, a.capacity * size_of::<f32>());
                        }
                    } else {
                        let initial = unsafe { CStr::from_ptr(ds_dense_error()) }.to_string_lossy().into_owned();
                        let released = pool.trim_scratch_checked()?;
                        drop(pool);
                        eprintln!("scratch recovery: {initial}; idle_bytes={idle} released_bytes={released}");
                    }
                }
                if recovered.is_none() {
                    finish_transient_allocation(&mut self.moe_cache, self.device, capacity, &mut raw, status, "pooled-scratch")?;
                }
            } else {
                self.new_plain_scratch(len, capacity, bytes, &mut raw, optimistic, preflight)?;
            }
            recovered.unwrap_or_else(|| Allocation { generation: 0, device: self.device, ptr: raw, capacity })
        };
        self.buffer_hand_out(allocation, len, pool, false)
    }
    #[allow(clippy::wrong_self_convention)]
    pub fn to_device(&mut self, input: &[f32]) -> Result<Dev> {
        let mut out = self.buffer(input.len())?;
        checked(dev_upload_f32(self.device, out.as_mut_ptr(), input.as_ptr(), input.len()))?;
        Ok(out)
    }
    /// `move_activation` for BF16-exact data (the residual streams): crosses
    /// the link as BF16 (`DS4_MOVE_BF16=1`), otherwise the plain move.
    pub(crate) fn move_activation_bf16(&mut self, input: Dev) -> Result<Dev> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("DS4_MOVE_BF16").as_deref() == Ok("1"));
        // BF16-stored streams (`DS4_H_BF16`) are already half size: plain move.
        let rows_bf16 = std::env::var("DS4_H_BF16").as_deref() == Ok("1") && self.target_prefill;
        if !(on && self.target_prefill && self.peer_prefill_boundary)
            || input.device() == self.device
            || rows_bf16
        {
            return self.move_activation(input);
        }
        let n = input.len();
        let src_dev = input.device();
        let mut src_wire = self.buffer_on(src_dev, n.div_ceil(2))?;
        let mut dst_wire = self.buffer(n.div_ceil(2))?;
        let mut out = self.buffer(n)?;
        checked(unsafe {
            ds_copy_peer_bf16(
                self.device,
                out.as_mut_ptr(),
                src_dev,
                input.as_ptr(),
                src_wire.as_mut_ptr().cast(),
                dst_wire.as_mut_ptr().cast(),
                n,
            )
        })?;
        Ok(out)
    }
    pub(crate) fn move_activation(&mut self, input: Dev) -> Result<Dev> {
        if input.device() == self.device {
            return Ok(input);
        }
        if self.target_prefill && self.peer_prefill_boundary {
            let mut out = self.buffer(input.len())?;
            checked(unsafe {
                ds_copy_peer_f32(
                    self.device,
                    out.as_mut_ptr(),
                    input.device(),
                    input.as_ptr(),
                    input.len(),
                )
            })?;
            Ok(out)
        } else if decode_peer_move() && !self.target_prefill {
            // `DS4_DECODE_PEER_MOVE=1`: the decode handoff was a synchronous
            // D2H + H2D round trip through the host.
            let mut out = self.buffer(input.len())?;
            checked(unsafe {
                ds_copy_peer_f32_async(
                    self.device,
                    out.as_mut_ptr(),
                    input.device(),
                    input.as_ptr(),
                    input.len(),
                )
            })?;
            Ok(out)
        } else {
            let host = self.to_host(&input)?;
            self.to_device(&host)
        }
    }

    pub fn to_host(&self, input: &Dev) -> Result<Vec<f32>> {
        self.to_host_range(input, 0, input.len())
    }
    pub(crate) fn to_host_range(&self, input: &Dev, start: usize, len: usize) -> Result<Vec<f32>> {
        ensure!(
            start.checked_add(len).is_some_and(|end| end <= input.len()),
            "invalid device read range"
        );
        let mut out = vec![0.; len];
        if len == 0 {
            return Ok(out);
        }
        let copied = checked(unsafe {
            ds_copy_f32(
                input.device(),
                out.as_mut_ptr(),
                input.as_ptr().add(start),
                len,
                1,
            )
        });
        if self.device != input.device() {
            checked(unsafe { ds_set_device(self.device) })?;
        }
        copied?;
        Ok(out)
    }
    pub fn slice(&mut self, x: &Dev, start: usize, len: usize) -> Result<Dev> {
        ensure!(
            x.device() == self.device && start.checked_add(len).is_some_and(|end| end <= x.len()),
            "invalid device slice"
        );
        let mut out = self.buffer(len)?;
        checked(unsafe {
            ds_copy_f32(self.device, out.as_mut_ptr(), x.as_ptr().add(start), len, 2)
        })?;
        Ok(out)
    }
    pub(crate) fn copy_into(&self, dst: &mut Dev, offset: usize, src: &Dev) -> Result<()> {
        ensure!(
            dst.device() == self.device
                && src.device() == self.device
                && offset
                    .checked_add(src.len())
                    .is_some_and(|end| end <= dst.len()),
            "invalid batched device copy"
        );
        checked(unsafe {
            ds_copy_f32(
                self.device,
                dst.as_mut_ptr().add(offset),
                src.as_ptr(),
                src.len(),
                2,
            )
        })
    }

    pub(crate) fn raw_bf16(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<*const c_void> {
        let key = self.mkey(name);
        if !self.matrices.contains_key(&key) {
            let w = self.weights.tensor(name)?;
            ensure!(
                w.dtype == "BF16" && w.shape == [rows, cols],
                "invalid BF16 table {name}"
            );
            self.moe_cache.reserve(self.device, w.data.len())?;
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    self.device,
                    &mut raw,
                    w.data.as_ptr().cast(),
                    ptr::null(),
                    rows.try_into()?,
                    cols.try_into()?,
                    1,
                )
            })?;
            self.matrices.insert(
                key.clone(),
                Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device: self.device,
                    ptr: raw,
                    rows,
                    cols,
                    mode: 1,
                    round_output: false,
                },
            );
        }
        let m = &self.matrices[&key];
        ensure!(
            m.mode == 1 && m.device == self.device && m.rows == rows && m.cols == cols,
            "wrong Markov table placement"
        );
        Ok(m.ptr.cast_const())
    }
    pub(crate) fn token_ids(&self, ids: &Dev) -> Result<Vec<u32>> {
        crate::draft::confidence::ids_from_host(&self.to_host(ids)?)
    }
    pub fn sample(
        &mut self,
        logits: &Dev,
        rows: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        const VOCAB: usize = 129280;
        ensure!(
            rows > 0
                && rows <= 512
                && logits.device() == self.device
                && logits.len() == rows * VOCAB,
            "invalid greedy logits shape"
        );
        let mut tmp = self.buffer(rows * VOCAB.div_ceil(256) * 2)?;
        let mut ids = self.buffer(rows)?;
        let e = unsafe {
            if temperature == 0. {
                ds4_argmax(
                    self.device,
                    logits.as_ptr(),
                    tmp.as_mut_ptr(),
                    ids.as_mut_ptr(),
                    rows as i32,
                    VOCAB as i32,
                )
            } else {
                ds4_sample(
                    self.device,
                    logits.as_ptr(),
                    tmp.as_mut_ptr(),
                    ids.as_mut_ptr(),
                    rows as i32,
                    VOCAB as i32,
                    temperature,
                    seed,
                )
            }
        };
        ensure!(e == 0, "CUDA greedy selection failed ({e})");
        self.token_ids(&ids)
    }
    pub fn markov(&mut self, logits: &Dev, seed: u32, rows: usize) -> Result<Dev> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32
                && (1..=16).contains(&rows)
                && logits.len() == rows * VOCAB
                && logits.device() == self.device,
            "invalid Markov input"
        );
        let mut tmp = self.buffer(Self::MARKOV_SCRATCH)?;
        let mut ids = self.buffer(rows)?;
        unsafe { self.markov_into(logits.as_ptr(), tmp.as_mut_ptr(), ids.as_mut_ptr(), seed, rows)? };
        Ok(ids)
    }
    /// Floats of Markov scratch one chain needs (rewritten at every position).
    pub(crate) const MARKOV_SCRATCH: usize = 129280usize.div_ceil(64) * 2;
    /// Enqueue the greedy Markov chain of `rows` positions from `logits`
    /// (`rows` x vocabulary floats) into `ids` (`rows` floats), using
    /// `scratch` (`MARKOV_SCRATCH` floats). Nothing is read back.
    ///
    /// # Safety
    /// All three pointers must address live device memory of at least those
    /// sizes on the current device, valid until the launches complete
    /// (stream-ordered frees of pooled buffers satisfy this).
    pub(crate) unsafe fn markov_into(
        &mut self,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: u32,
        rows: usize,
    ) -> Result<()> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && (1..=16).contains(&rows),
            "invalid Markov input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let e = unsafe {
            ds4_markov(
                self.device,
                emb,
                head,
                logits,
                scratch,
                ids,
                seed as i32,
                rows as i32,
                VOCAB as i32,
            )
        };
        ensure!(e == 0, "CUDA Markov selection failed ({e})");
        Ok(())
    }
    /// `markov` plus the runner-up token at the first step (`DS4_TREE_PROBE`);
    /// the chain is identical to `markov`'s.
    pub(crate) fn markov_probe(&mut self, logits: &Dev, seed: u32, rows: usize) -> Result<(Dev, u32)> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && (1..=16).contains(&rows) && logits.len() == rows * VOCAB,
            "invalid Markov input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let mut tmp = self.buffer(VOCAB.div_ceil(64) * 4)?;
        let mut ids = self.buffer(rows + 2)?;
        let e = unsafe {
            ds4_markov_tree(
                self.device,
                emb,
                head,
                logits.as_ptr(),
                tmp.as_mut_ptr(),
                ids.as_mut_ptr(),
                seed as i32,
                rows as i32,
                VOCAB as i32,
                0,
                1,
            )
        };
        ensure!(e == 0, "CUDA Markov tree selection failed ({e})");
        let host = self.to_host(&ids)?;
        let chain = self.slice(&ids, 0, rows)?;
        Ok((chain, host[rows] as u32))
    }
    pub fn vector_ptr(&mut self, name: &str, len: usize) -> Result<*const f32> {
        // Head-parallel prefill reads some vectors on both devices.
        let key = format!("{name}@{}", self.device);
        if !self.vectors.contains_key(&key) {
            let host = self.weights.vector(name)?;
            ensure!(host.len() == len, "invalid vector shape at {name}");
            // Cached for the process: never part of the decode arena.
            let bypass = std::mem::replace(&mut self.arena_bypass, true);
            let data = self.to_device(&host);
            self.arena_bypass = bypass;
            let data = data?;
            self.vectors.insert(key.clone(), data);
        }
        let v = &self.vectors[&key];
        ensure!(
            v.len() == len && v.device() == self.device,
            "wrong vector placement or shape at {name}"
        );
        Ok(v.as_ptr())
    }
    pub fn linear(&mut self, name: &str, x: &[f32], batch: usize) -> Result<Vec<f32>> {
        self.group_linear(name, x, batch, 1)
    }
    pub fn group_linear(
        &mut self,
        name: &str,
        x: &[f32],
        batch: usize,
        groups: usize,
    ) -> Result<Vec<f32>> {
        let input = self.to_device(x)?;
        let output = self.linear_dev(name, &input, batch, groups)?;
        self.to_host(&output)
    }
    /// `linear_dev` whose input is the unchanged input of the previous dense
    /// projection on this device (`DS4_REUSE_QUANT=1`): the prefill MXFP8
    /// path reuses that call's quantized copy instead of quantizing again.
    pub(crate) fn linear_dev_reuse(&mut self, name: &str, x: &Dev, batch: usize, groups: usize) -> Result<Dev> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS4_REUSE_QUANT").as_deref() == Ok("1")) {
            return self.linear_dev(name, x, batch, groups);
        }
        let ctx = self.contexts[&self.device];
        unsafe { ds_dense_reuse_input_once(ctx) };
        let result = self.linear_dev(name, x, batch, groups);
        unsafe { ds_dense_reuse_input_clear(ctx) };
        result
    }
    pub(crate) fn reuse_quant() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS4_REUSE_QUANT").as_deref() == Ok("1"))
    }
    pub fn linear_dev(&mut self, name: &str, x: &Dev, batch: usize, groups: usize) -> Result<Dev> {
        ensure!(groups > 0, "invalid group count");
        let key = self.mkey(name);
        if !self.matrices.contains_key(&key) {
            let w = self.weights.tensor(name)?;
            ensure!(w.shape.len() == 2, "expected matrix {name}");
            let (rows, cols) = (w.shape[0], w.shape[1]);
            let mut scales = ptr::null();
            let mode = match w.dtype {
                "F32" => {
                    if self.packed {
                        5
                    } else {
                        0
                    }
                }
                "BF16" if name == "head.weight" => {
                    ensure!(cols % 32 == 0, "unaligned vocabulary head");
                    if self.packed
                        && !std::env::var_os("DS4_MMA_HEAD").is_some_and(|v| v == "0")
                        && rows.is_multiple_of(64)
                    {
                        7
                    } else {
                        3
                    }
                }
                "BF16" => {
                    if self.packed {
                        6
                    } else {
                        1
                    }
                }
                "F8_E4M3" => {
                    let s = self.weights.tensor(&name.replace(".weight", ".scale"))?;
                    ensure!(
                        s.dtype == "F8_E8M0" && s.shape == [rows.div_ceil(32), cols.div_ceil(32)],
                        "invalid MXFP8 scales {name}"
                    );
                    scales = s.data.as_ptr().cast();
                    if self.packed
                        && rows.is_multiple_of(64)
                        && cols.is_multiple_of(32)
                        && (rows / groups).is_multiple_of(64)
                    {
                        4
                    } else {
                        2
                    }
                }
                other => anyhow::bail!("unsupported matrix {name} {other}"),
            };
            let split =
                self.parallel.is_some() && parallel_dense::eligible(rows, cols, groups, mode);
            let shard_rows = if split { rows / 2 } else { rows };
            // The packed MXFP8 tensor, scales and expanded BF16 destination coexist during upload.
            let elements = shard_rows
                .checked_mul(cols)
                .context("dense shape overflow")?;
            let mut transient = elements
                .checked_mul([4, 2, 3, 3, 2, 4, 2, 4][mode as usize])
                .context("dense size overflow")?;
            if mode == 2 || mode == 4 {
                transient = transient
                    .checked_add(shard_rows.div_ceil(32) * cols.div_ceil(32))
                    .context("scale size overflow")?;
            }
            if mode == 3 || mode == 7 {
                transient = transient
                    .checked_add(elements / 32)
                    .context("head scale size overflow")?;
            }
            let peer = if split {
                let peer_device = self.peer_device();
                Some(parallel_dense::PeerWeight::upload(
                    &mut self.moe_cache,
                    self.device,
                    peer_device,
                    w.data,
                    scales,
                    shard_rows,
                    cols,
                    mode,
                    transient,
                )?)
            } else {
                None
            };
            let mut full = ptr::null_mut();
            if split && decode_full_dense() {
                let full_transient = transient * 2;
                self.moe_cache.reserve(self.device, full_transient)?;
                checked(unsafe {
                    ds_upload(
                        self.device,
                        &mut full,
                        w.data.as_ptr().cast(),
                        scales.cast(),
                        rows.try_into()?,
                        cols.try_into()?,
                        mode,
                    )
                })
                .with_context(|| format!("upload full {name}"))?;
                FULL_DENSE_BYTES.fetch_add(rows * cols, std::sync::atomic::Ordering::Relaxed);
            }
            self.moe_cache.reserve(self.device, transient)?;
            let mut buf = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    self.device,
                    &mut buf,
                    w.data.as_ptr().cast(),
                    scales.cast(),
                    shard_rows.try_into()?,
                    cols.try_into()?,
                    mode,
                )
            })
            .with_context(|| format!("upload {name}"))?;
            self.matrices.insert(
                key.clone(),
                Matrix {
                    peer,
                    full,
                    device: self.device,
                    ptr: buf,
                    rows,
                    cols,
                    mode,
                    round_output: mode != 0
                        && mode != 5
                        && mode != 3
                        && !name.ends_with(".ffn.gate.weight")
                        && !(name.contains(".attn.compressor.")
                            && (name.ends_with(".wkv.weight") || name.ends_with(".wgate.weight"))),
                },
            );
        }
        let w = &self.matrices[&key];
        ensure!(
            groups > 0
                && w.rows.is_multiple_of(groups)
                && (w.mode != 4 || (w.rows / groups).is_multiple_of(64))
                && x.device() == self.device
                && w.device == self.device
                && batch > 0
                && x.len() == batch * groups * w.cols,
            "input or placement mismatch at {name}"
        );
        ensure!(
            !matches!(w.mode, 3 | 7) || groups == 1,
            "vocabulary head expects one group"
        );
        let n = batch.checked_mul(w.rows).context("dense output overflow")?;
        let mut out = self.buffer(n)?;
        let w = &self.matrices[&key];
        let mx_tiles = if w.mode == 7 {
            if self.head_row_tiles && self.verification {
                match batch {
                    0..=8 => 1,
                    9..=16 => 2,
                    _ => 4,
                }
            } else {
                1
            }
        } else if self.target_prefill {
            self.prefill_tiles
        } else if self.verification {
            self.verification_tiles
        } else {
            1
        };
        let full_decode = w.peer.is_some() && !w.full.is_null() && !self.target_prefill;
        if w.peer.is_some() && !full_decode {
            ensure!(groups == 1, "grouped call on tensor-parallel weight {name}");
            let peer_device = self.peer_device();
            self.parallel
                .as_mut()
                .context("missing parallel projection")?
                .project(
                    &mut self.moe_cache,
                    w,
                    self.contexts[&self.device],
                    self.contexts[&peer_device],
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    batch,
                    !self.verification,
                    mx_tiles,
                )
                .with_context(|| format!("parallel project {name}"))?;
            return Ok(out);
        }
        let extra = unsafe {
            ds_dense_growth(
                self.contexts[&self.device],
                w.rows.try_into()?,
                w.cols.try_into()?,
                batch.try_into()?,
                groups.try_into()?,
                w.mode,
                w.rows.try_into()?,
                (!self.verification).into(),
            )
        };
        if extra > 0 {
            self.moe_cache.reserve(self.device, extra)?;
        }
        checked(unsafe {
            ds_project(
                self.contexts[&self.device],
                if full_decode { w.full } else { w.ptr },
                x.as_ptr(),
                out.as_mut_ptr(),
                w.rows.try_into()?,
                w.cols.try_into()?,
                batch.try_into()?,
                groups.try_into()?,
                w.mode,
                w.round_output.into(),
                (!self.verification).into(),
                mx_tiles,
                w.rows.try_into()?,
            )
        })
        .with_context(|| format!("project {name}"))?;
        Ok(out)
    }
}
/// `DS4_HEAD_PARALLEL_PREFILL=1`: split prompt attention heads across both GPUs.
pub(crate) fn head_parallel_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_HEAD_PARALLEL_PREFILL").as_deref() == Ok("1"))
}

impl Runtime {
    pub(crate) fn buffer_on(&mut self, device: i32, len: usize) -> Result<Dev> {
        let saved = self.device;
        // A buffer on the other device is written or read across the link;
        // it keeps the pooled path (see `decode_arena`).
        let bypass = self.arena_bypass;
        self.arena_bypass = bypass || device != saved;
        self.device = device;
        let result = self.buffer(len);
        self.device = saved;
        self.arena_bypass = bypass;
        checked(dev_set_device(saved))?;
        result
    }

    /// Run `f` with `device` as the runtime's current device.
    pub(crate) fn on_device<T>(
        &mut self,
        device: i32,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let saved = self.device;
        // Work on the other device keeps the pooled path, as in `buffer_on`.
        let bypass = self.arena_bypass;
        self.arena_bypass = bypass || device != saved;
        self.device = device;
        if let Err(error) = checked(dev_set_device(device)) {
            self.arena_bypass = bypass;
            return Err(error);
        }
        let result = f(self);
        self.device = saved;
        self.arena_bypass = bypass;
        checked(dev_set_device(saved))?;
        result
    }

    /// Whether a prompt layer can run head-parallel end to end: the split
    /// and gathered projections are tensor-parallel MXFP8 matrices and the
    /// wide prompt GEMM path (`DS4_PREFILL_LT=1`) provides per-group plans.
    /// Tensor-parallel decode attention needs `wq_b` / `wo_b` split and the
    /// grouped `wo_a` already resident (the first eager step loads them).
    pub(crate) fn tp_decode_ready(&self, prefix: &str) -> bool {
        let get = |name: &str| self.matrices.get(&format!("{prefix}.{name}.weight@{}", self.device));
        let split = |name: &str| get(name).is_some_and(|w| w.peer.is_some() && w.mode == 4 && w.device == self.device);
        let grouped = get("wo_a").is_some_and(|w| {
            w.peer.is_none() && w.mode == 4 && w.device == self.device && w.rows.is_multiple_of(8 * 64)
        });
        split("wq_b") && split("wo_b") && grouped
    }

    pub(crate) fn head_parallel_ready(&self, prefix: &str) -> bool {
        static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wide = *WIDE.get_or_init(|| std::env::var("DS4_PREFILL_LT").as_deref() == Ok("1"));
        let split = |name: &str| {
            self.matrices
                .get(&format!("{prefix}.{name}.weight@{}", self.device))
                .is_some_and(|w| w.peer.is_some() && w.mode == 4 && w.device == self.device)
        };
        let grouped = self
            .matrices
            .get(&format!("{prefix}.wo_a.weight@{}", self.device))
            .is_some_and(|w| {
                w.peer.is_none()
                    && w.mode == 4
                    && w.device == self.device
                    && w.rows.is_multiple_of(8 * 64)
            });
        wide && !self.verification && split("wq_b") && split("wo_b") && grouped
    }

    fn prompt_tiles(&self) -> i32 {
        if self.target_prefill {
            self.prefill_tiles
        } else {
            1
        }
    }

    /// Head-parallel prefill: run an output-row tensor-parallel matrix and keep
    /// each half on the device that computed it. `None` when not applicable.
    /// `b16`: the two output halves are BF16 (half the f32 slots each).
    pub(crate) fn linear_dev_split(
        &mut self,
        name: &str,
        x: &Dev,
        batch: usize,
        b16: bool,
    ) -> Result<Option<(Dev, Dev)>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_none()
            || w.mode != 4
            || ((batch <= 128 || self.verification) && !self.decode_tp_active)
            || x.device() != self.device
        {
            return Ok(None);
        }
        ensure!(x.len() == batch * w.cols, "input mismatch at {name}");
        let half = w.rows / 2;
        let peer_device = self.peer_device();
        let elems = if b16 { (batch * half).div_ceil(2) } else { batch * half };
        let mut home = self.buffer(elems)?;
        let mut peer = self.buffer_on(peer_device, elems)?;
        if b16 {
            unsafe {
                ds_dense_y_bf16_once(self.contexts[&self.device]);
                ds_dense_y_bf16_once(self.contexts[&peer_device]);
            }
        }
        let mx_tiles = self.prompt_tiles();
        let w = &self.matrices[&key];
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .project_split(
                &mut self.moe_cache,
                w,
                self.contexts[&self.device],
                self.contexts[&peer_device],
                x.as_ptr(),
                home.as_mut_ptr(),
                peer.as_mut_ptr(),
                batch,
                mx_tiles,
            )
            .with_context(|| format!("split project {name}"))?;
        Ok(Some((home, peer)))
    }

    /// Head-parallel prefill: an output-row tensor-parallel matrix whose input
    /// columns are split between the devices. `None` when not applicable.
    pub(crate) fn linear_dev_halves(
        &mut self,
        name: &str,
        x_home: &Dev,
        x_peer: &Dev,
        batch: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_none()
            || w.mode != 4
            || ((batch <= 128 || self.verification) && !self.decode_tp_active)
        {
            return Ok(None);
        }
        ensure!(
            x_home.len() == batch * w.cols / 2
                && x_peer.len() == x_home.len()
                && x_home.device() == self.device,
            "input halves mismatch at {name}"
        );
        let peer_device = self.peer_device();
        let mut out = self.buffer(batch * w.rows)?;
        let mx_tiles = self.prompt_tiles();
        let w = &self.matrices[&key];
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .project_halves(
                &mut self.moe_cache,
                w,
                self.contexts[&self.device],
                self.contexts[&peer_device],
                x_home.as_ptr(),
                x_peer.as_ptr(),
                out.as_mut_ptr(),
                batch,
                mx_tiles,
            )
            .with_context(|| format!("halves project {name}"))?;
        Ok(Some(out))
    }

    /// Head-parallel prefill: groups [first, first+count) of a grouped matrix
    /// on the current device. `None` when the wide prompt path does not apply.
    pub(crate) fn linear_dev_group_range(
        &mut self,
        name: &str,
        x: &Dev,
        batch: usize,
        groups: usize,
        first: usize,
        count: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_some()
            || w.mode != 4
            || (self.verification && !self.decode_tp_active)
            || w.device != self.device
        {
            return Ok(None);
        }
        let group_rows = w.rows / groups;
        // A BF16 input (half the f32 slots) is read as BF16 by the quantizer.
        let full = batch * count * w.cols;
        let x_b16 = x.len() * 2 == full;
        ensure!(
            (x.len() == full || x_b16) && x.device() == self.device,
            "group range input mismatch at {name}"
        );
        let (rows, cols, mode, round, ptr) = (w.rows, w.cols, w.mode, w.round_output, w.ptr);
        let mut out = self.buffer(batch * group_rows * count)?;
        if x_b16 {
            unsafe { ds_dense_x_bf16_once(self.contexts[&self.device]) };
        }
        let status = unsafe {
            ds_project_groups(
                self.contexts[&self.device],
                ptr,
                x.as_ptr(),
                out.as_mut_ptr(),
                rows.try_into()?,
                cols.try_into()?,
                batch.try_into()?,
                groups.try_into()?,
                first.try_into()?,
                count.try_into()?,
                mode,
                round.into(),
                1,
            )
        };
        if status == -2 {
            return Ok(None);
        }
        checked(status).with_context(|| format!("group range {name}"))?;
        Ok(Some(out))
    }

    /// Tensor-parallel decode: a grouped matrix (`wo_a`) with groups
    /// [0, groups/2) applied to `x_home` here and the rest to `x_peer` on the
    /// peer, each half a standalone matrix run through the decode projection.
    pub(crate) fn tp_grouped_halves(
        &mut self,
        name: &str,
        x_home: &Dev,
        x_peer: &Dev,
        batch: usize,
        groups: usize,
    ) -> Result<(Dev, Dev)> {
        let key = self.mkey(name);
        let (rows, cols, mode, round) = {
            let w = self.matrices.get(&key).context("grouped matrix not resident")?;
            ensure!(w.peer.is_none() && w.mode == 4 && groups.is_multiple_of(2), "unsupported grouped matrix {name}");
            (w.rows, w.cols, w.mode, w.round_output)
        };
        let (owner, peer) = (self.device, self.peer_device());
        let half = rows / 2;
        let full = batch * (groups / 2) * cols;
        ensure!(x_home.len() == full && x_peer.len() == full, "grouped halves input mismatch at {name}");
        let t = self.weights.tensor(name)?;
        let sc = self.weights.tensor(&name.replace(".weight", ".scale"))?;
        if !self.lower_rows.contains_key(&key) {
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            self.moe_cache.reserve(owner, transient)?;
            let mut buf = ptr::null_mut();
            checked(unsafe {
                ds_upload(owner, &mut buf, t.data.as_ptr().cast(), sc.data.as_ptr().cast(), half.try_into()?, cols.try_into()?, mode)
            })
            .with_context(|| format!("upload lower rows of {name}"))?;
            self.lower_rows.insert(key.clone(), buf as usize);
        }
        if !self.upper_rows.contains_key(&key) {
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            let upper = parallel_dense::PeerWeight::upload(
                &mut self.moe_cache, owner, peer, t.data, sc.data.as_ptr().cast(), half, cols, mode, transient,
            )
            .with_context(|| format!("upload upper rows of {name}"))?;
            self.upper_rows.insert(key.clone(), upper);
        }
        let g = (groups / 2) as i32;
        let mut out_home = self.buffer(batch * half)?;
        let mut out_peer = self.buffer_on(peer, batch * half)?;
        for (dev, ptr, x, out) in [
            (owner, self.lower_rows[&key] as *const c_void, x_home.as_ptr(), out_home.as_mut_ptr()),
            (peer, self.upper_rows[&key].ptr(), x_peer.as_ptr(), out_peer.as_mut_ptr()),
        ] {
            let ctx = self.contexts[&dev];
            let extra = unsafe { ds_dense_growth(ctx, half as i32, cols as i32, batch as i32, g, mode, half as i32, 0) };
            if extra > 0 {
                self.moe_cache.reserve(dev, extra)?;
            }
            let status = unsafe {
                ds_project(ctx, ptr, x, out, half as i32, cols as i32, batch as i32, g, mode, round.into(), 0, 1, half as i32)
            };
            checked(unsafe { ds_set_device(owner) })?;
            checked(status).with_context(|| format!("tp grouped half {name} on {dev}"))?;
        }
        Ok((out_home, out_peer))
    }

    /// Head-parallel prefill: the upper half of a grouped matrix's output rows,
    /// computed on the peer from `x_peer` (the upper half of the groups).
    pub(crate) fn linear_dev_upper_groups_on_peer(
        &mut self,
        name: &str,
        x_peer: &Dev,
        batch: usize,
        groups: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_some()
            || w.mode != 4
            || (self.verification && !self.decode_tp_active)
            || !groups.is_multiple_of(2)
        {
            return Ok(None);
        }
        let (rows, cols, mode, round) = (w.rows, w.cols, w.mode, w.round_output);
        let (owner, peer_device) = (self.device, self.peer_device());
        let half = rows / 2;
        let full = batch * (groups / 2) * cols;
        let x_b16 = x_peer.len() * 2 == full;
        ensure!(
            (x_peer.len() == full || x_b16) && x_peer.device() == peer_device,
            "upper groups input mismatch at {name}"
        );
        if !self.upper_rows.contains_key(&key) {
            let t = self.weights.tensor(name)?;
            let s = self.weights.tensor(&name.replace(".weight", ".scale"))?;
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            let upper = parallel_dense::PeerWeight::upload(
                &mut self.moe_cache,
                owner,
                peer_device,
                t.data,
                s.data.as_ptr().cast(),
                half,
                cols,
                mode,
                transient,
            )
            .with_context(|| format!("upload upper rows of {name}"))?;
            self.upper_rows.insert(key.clone(), upper);
        }
        let mut out = self.buffer_on(peer_device, batch * half)?;
        let ptr = self.upper_rows[&key].ptr();
        let ctx = self.contexts[&peer_device];
        if x_b16 {
            unsafe { ds_dense_x_bf16_once(ctx) };
        }
        let status = unsafe {
            ds_project_groups(
                ctx,
                ptr,
                x_peer.as_ptr(),
                out.as_mut_ptr(),
                half.try_into()?,
                cols.try_into()?,
                batch.try_into()?,
                (groups / 2).try_into()?,
                0,
                (groups / 2).try_into()?,
                mode,
                round.into(),
                1,
            )
        };
        checked(unsafe { ds_set_device(owner) })?;
        if status == -2 {
            return Ok(None);
        }
        checked(status).with_context(|| format!("upper groups {name}"))?;
        Ok(Some(out))
    }
}

#[cfg(test)]
impl Runtime {
    /// A runtime over `weights` with two fake devices (0 and 1) and no dense
    /// contexts, for allocator tests under `fake_cuda`.
    fn for_cpu_test(weights: Weights, arena: Option<decode_arena::Config>) -> Self {
        let devices = [0, 1];
        Self {
            weights: Arc::new(weights),
            device: devices[0],
            moe_cache: MoeCache::default(),
            attention_scratch: Default::default(),
            verification: false,
            target_prefill: false,
            moe_y_b16: false,
            tp_index: false,
            peer_prefill_boundary: false,
            home: None,
            session_home: None,
            gpu_pair_pool: false,
            decode_tp_active: false,
            prefill_tiles: 1,
            verification_tiles: 1,
            head_row_tiles: false,
            packed: false,
            parallel: None,
            devices,
            pools: scratch_pools(devices, 1 << 30, arena),
            scratch_margin: 0,
            scratch_trace: false,
            scratch_preflight: false,
            arena_enabled: arena.is_some(),
            arena_scope: false,
            arena_bypass: false,
            vectors: HashMap::new(),
            matrices: HashMap::new(),
            upper_rows: HashMap::new(),
            lower_rows: HashMap::new(),
            contexts: HashMap::new(),
        }
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        for ctx in self.contexts.values() {
            unsafe { ds_dense_destroy(*ctx) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_preflight_gate_uses_rounded_capacity_and_skips_async_or_disabled() {
        assert!(!needs_scratch_preflight(true, LARGE_SCRATCH_BYTES - 1, false));
        assert!(needs_scratch_preflight(true, LARGE_SCRATCH_BYTES, false));
        assert!(!needs_scratch_preflight(false, LARGE_SCRATCH_BYTES, false));
        assert!(!needs_scratch_preflight(true, LARGE_SCRATCH_BYTES * 2, true));
        let len = LARGE_SCRATCH_BYTES / size_of::<f32>() - 1;
        assert!(needs_scratch_preflight(true, class_capacity(len) * size_of::<f32>(), false));
    }

    #[test]
    fn cached_scratch_lifetime_fence_follows_native_cross_device_tracking() {
        assert!(!scratch_lifetime_fencing_enabled(false, false));
        assert!(scratch_lifetime_fencing_enabled(false, true));
        assert!(scratch_lifetime_fencing_enabled(true, false));
        assert!(scratch_lifetime_fencing_enabled(true, true));
        assert!(free_all_devices_tracking("1"));
        assert!(free_all_devices_tracking("1 "));
        assert!(!free_all_devices_tracking(" 1"));
        assert!(!free_all_devices_tracking("0"));
    }

    #[test]
    fn scratch_preflight_reclaims_a_fitting_idle_buffer_and_does_not_retry_a_failed_free() {
        let mut pool = Pool::default();
        for capacity in [20, 40, 10] {
            pool.idle.push(Allocation { device: 0, generation: 0, ptr: ptr::null_mut(), capacity });
            pool.elements += capacity;
        }
        assert_eq!(pool.reclaim_drained_plain(41, |_| Ok(())).unwrap(), Some(80));
        assert_eq!(pool.elements, 50);
        assert!(pool.reclaim_drained_plain(200, |_| anyhow::bail!("failed free")).is_err());
        assert_eq!((pool.elements, pool.idle.len(), pool.idle[0].capacity), (10, 1, 10));
        assert_eq!(pool.reclaim_drained_plain(200, |_| Ok(())).unwrap(), Some(40));
        assert_eq!(pool.reclaim_drained_plain(200, |_| panic!("no pointer to free")).unwrap(), None);
    }

    #[test]
    fn batched_reclaim_frees_the_same_buffers_behind_one_fence() {
        let _fake = fake_cuda::enable();
        // Same idle pool contents, reclaimed per buffer and as one batch.
        let fill = || {
            let mut pool = Pool { limit: usize::MAX, ..Pool::default() };
            let mut pointers = Vec::new();
            for capacity in [4096usize, 1 << 18, 640, 1 << 20, 77, 1 << 16] {
                let mut raw = ptr::null_mut();
                assert_eq!(dev_alloc_f32(0, &mut raw, capacity), 0);
                pool.idle.push(Allocation { device: 0, generation: 0, ptr: raw, capacity });
                pool.elements += capacity;
                pointers.push(raw as usize);
            }
            (pool, pointers)
        };
        let want = ((1 << 20) + (1 << 16) + 77) * 4;
        let (mut plain, plain_ptrs) = fill();
        let (mut batched, batched_ptrs) = fill();
        let batches = fake_cuda::batches();
        fake_cuda::take_freed();
        let got_plain = plain.reclaim_mode(want, false, false, true);
        let freed_plain = fake_cuda::take_freed();
        assert_eq!(fake_cuda::batches(), batches, "per-buffer mode never batches");
        let waited = fake_cuda::waited_batches();
        let got_batched = batched.reclaim_mode(want, false, true, true);
        let freed_batched = fake_cuda::take_freed();
        assert_eq!(fake_cuda::batches(), batches + 1, "one fence for the whole reclaim");
        assert_eq!(fake_cuda::waited_batches(), waited + 1, "a measured reclaim polls its fence");
        assert_eq!(got_plain, got_batched);
        assert_eq!((plain.elements, plain.idle.len()), (batched.elements, batched.idle.len()));
        // Same victims (by pool position) in the same order.
        let index = |ptrs: &[usize], freed: &[usize]| -> Vec<usize> {
            freed.iter().map(|p| ptrs.iter().position(|q| q == p).unwrap()).collect()
        };
        assert_eq!(index(&plain_ptrs, &freed_plain), vec![5, 4, 3]);
        assert_eq!(index(&plain_ptrs, &freed_plain), index(&batched_ptrs, &freed_batched));
        // Pressure passes (no re-measure) batch without the poll window.
        let (mut pressure, _) = fill();
        let waited = fake_cuda::waited_batches();
        assert_eq!(pressure.reclaim_mode(want, false, true, false), got_batched);
        assert_eq!(fake_cuda::waited_batches(), waited);
        assert_eq!(fake_cuda::batches(), batches + 2);
        fake_cuda::take_freed();
        pressure.trim();
        fake_cuda::take_freed();
        // A single victim takes the per-buffer path.
        assert_eq!(batched.reclaim_mode(1, false, true, true), 640 * 4);
        assert_eq!(fake_cuda::batches(), batches + 2);
        assert_eq!(index(&batched_ptrs, &fake_cuda::take_freed()), vec![2]);
        let trimmed = batched.elements * 4;
        assert_eq!(batched.trim(), trimmed);
        assert_eq!(fake_cuda::take_freed().len(), 2);
        plain.trim();
        fake_cuda::take_freed();
    }

    #[test]
    fn decode_arena_survives_reclaim_and_trim_and_waits_for_readers() -> Result<()> {
        use decode_arena::class;
        let null = ptr::null_mut();
        let arena_limit = 1 << 24;
        let pool = Arc::new(Mutex::new(Pool {
            limit: usize::MAX,
            arena: decode_arena::DecodeArena::new(0, decode_arena::Config { limit: arena_limit, idle_steps: 0 }),
            ..Pool::default()
        }));
        // Two decode buffers admitted as `buffer` grows the arena, then
        // dropped; one ordinary pooled transient for contrast.
        for capacity in [class(5_000), class(70_000)] {
            assert!(pool.lock().unwrap().arena.admit(capacity, capacity).0);
            drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: null, capacity }),
                pool: pool.clone(), len: capacity, arena: true });
        }
        drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: null, capacity: 1000 }),
            pool: pool.clone(), len: 1000, arena: false });
        let mut p = pool.lock().unwrap();
        assert_eq!((p.arena.idle_len(), p.idle.len()), (2, 1));
        // The expert cache's reclaim and the post-prompt trim see only the pool.
        assert_eq!(p.reclaim(usize::MAX), 4000);
        assert_eq!(p.trim(), 0);
        assert_eq!(p.arena.idle_len(), 2);
        // Returned arena buffers are quarantined until a reader snapshot of
        // every stream completes: no hit without one.
        assert!(p.arena_checkout(5_000, |_| Ok(()))?.is_none());
        let mut hit = None;
        for _ in 0..16 {
            hit = p.arena_checkout(5_000, |epoch| {
                epoch.advance(|| Ok(ScratchFence::default()), |_| Ok(true))
            })?;
            if hit.is_some() {
                break;
            }
        }
        let hit = hit.context("arena buffer never left quarantine")?;
        assert_eq!(hit.capacity, class(5_000), "best fit, not the 70k buffer");
        // Last-resort release frees idle arena buffers only.
        assert_eq!(p.release_arena_idle(), class(70_000) * size_of::<f32>());
        assert_eq!(p.arena.idle_len(), 0);
        drop(p);
        // A live arena buffer released as session storage leaves the arena.
        let live = Dev { allocation: Some(hit), pool: pool.clone(), len: 5_000, arena: true };
        live.release();
        assert_eq!(pool.lock().unwrap().arena.idle_len(), 0);
        assert!(pool.lock().unwrap().arena.admit(arena_limit, arena_limit).0, "all arena bytes were returned");
        Ok(())
    }

    #[test]
    fn plain_scratch_margin_checks_units_and_target() {
        use std::env::VarError;
        let mib = 1 << 20;
        assert_eq!(scratch_recovery_margin(Err(VarError::NotPresent)).unwrap(), 64 * mib);
        assert_eq!(scratch_recovery_margin(Ok("0".into())).unwrap(), 0);
        let margin = scratch_recovery_margin(Ok("1024".into())).unwrap();
        assert_eq!(scratch_recovery_target(1536 * mib, margin).unwrap(), 2560 * mib);
        for raw in ["", "-1", "1.5", "2GiB", "x"] {
            assert!(scratch_recovery_margin(Ok(raw.into())).is_err());
        }
        assert!(scratch_recovery_margin(Ok((usize::MAX / mib + 1).to_string())).is_err());
        assert!(scratch_recovery_target(usize::MAX - margin + 1, margin).is_err());
    }

    #[test]
    fn plain_scratch_recovery_retries_only_malloc_oom() {
        use ScratchAttempt::*;
        for (optimistic, codes, expected) in [
            (true, &[0][..], &[Initial][..]),
            (true, &[-1], &[Initial]),
            (true, &[2, 0], &[Initial, Reservation]),
            (true, &[2, -1], &[Initial, Reservation]),
            (true, &[2, 2, 0], &[Initial, Reservation, Physical]),
            (true, &[2, 2, 2], &[Initial, Reservation, Physical]),
            (false, &[2, 0], &[Initial, Physical]),
            (false, &[0], &[Initial]),
        ] {
            let mut attempts = Vec::new();
            let result = allocate_plain_scratch(optimistic, |attempt| {
                let code = codes[attempts.len()];
                attempts.push(attempt);
                Ok(code)
            });
            assert_eq!(attempts, expected);
            assert_eq!(result.is_ok(), codes.last() == Some(&0));
        }
        let result = allocate_plain_scratch(true, |attempt| match attempt {
            Initial => Ok(2),
            Reservation => anyhow::bail!("retirement failed"),
            Physical => panic!("retried a failed reservation"),
        });
        assert_eq!(result.unwrap_err().to_string(), "retirement failed");
    }

    #[test]
    fn validates_transient_limit_in_bytes() {
        use std::env::VarError;
        assert_eq!(
            transient_pool_limit(Err(VarError::NotPresent)).unwrap(),
            64 << 20
        );
        assert_eq!(transient_pool_limit(Ok("0".into())).unwrap(), 0);
        assert!(transient_pool_limit(Ok("invalid".into())).is_err());
        assert!(transient_pool_limit(Ok((usize::MAX / (1 << 20) + 1).to_string())).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            assert!(
                transient_pool_limit(Err(VarError::NotUnicode(std::ffi::OsString::from_vec(
                    vec![0xff]
                ))))
                .is_err()
            );
        }
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and both inference GPUs"]
    fn peer_boundary_copies_residual_bits_before_source_pool_reuse() -> Result<()> {
        let mut rt = Runtime::open(Path::new(&std::env::var("DS4_TEST_PACK")?), [0, 1])?;
        rt.peer_prefill_boundary = true;
        rt.target_prefill = true;
        let bits = [0x80000000, 0x7fc00123, 0xff800000, 0x3f800001, 0];
        let values: Vec<_> = bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .cycle()
            .take(262145)
            .collect();
        for (home, other) in [(0, 20), (20, 0)] {
            rt.layer(home)?;
            let input = rt.to_device(&values)?;
            rt.layer(other)?;
            let out = rt.move_activation(input)?;
            rt.layer(home)?;
            let _reuse = rt.to_device(&vec![0.; values.len()])?;
            let actual = rt.to_host(&out)?;
            assert!(actual
                .iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        Ok(())
    }

    #[test]
    fn scratch_oom_reuses_retired_and_oversize_only_after_successful_fence() -> Result<()> {
        let mut pool = Pool { limit: usize::MAX, ..Default::default() };
        let generation = pool.epoch.retire();
        pool.idle.push(Allocation { generation, device: 0, ptr: ptr::null_mut(), capacity: 100_000 });
        pool.elements = 100_000;
        assert!(pool.checkout(40_000, |_| panic!("oversize fits normal checkout"))?.is_none());
        assert!(pool.reuse_after_oom(40_000, || anyhow::bail!("reader failed")).is_err());
        assert_eq!(pool.elements, 100_000);
        let mut waits = 0;
        let reused = pool.reuse_after_oom(40_000, || { waits += 1; Ok(()) })?.unwrap();
        assert_eq!((waits, reused.capacity, pool.elements), (1, 100_000, 0));
        pool.idle.push(reused);
        pool.elements = 100_000;
        assert!(pool.reuse_after_oom(100_001, || panic!("unusable size"))?.is_none());
        assert_eq!(pool.trim_after_oom(|_, pointers| { assert_eq!(pointers.len(), 1); Ok(()) })?, 400_000);
        assert!(pool.idle.is_empty());
        Ok(())
    }

    #[test]
    fn scratch_oom_wait_covers_siblings_but_excludes_new_returns() -> Result<()> {
        let mut pool = Pool::default();
        let add = |pool: &mut Pool, capacity| {
            let generation = pool.epoch.retire();
            pool.idle.push(Allocation { generation, device: 0, ptr: ptr::null_mut(), capacity });
            pool.elements += capacity;
        };
        add(&mut pool, 4);
        add(&mut pool, 8);
        assert!(pool.reuse_after_oom(4, || anyhow::bail!("failed wait")).is_err());
        assert!(pool.idle.iter().all(|a| a.generation > pool.epoch.completed()));
        let mut waits = 0;
        assert!(pool.reuse_after_oom(4, || { waits += 1; Ok(()) })?.is_some());
        add(&mut pool, 16);
        assert!(pool.reuse_after_oom(8, || panic!("covered sibling waited twice"))?.is_some());
        assert!(pool.reuse_after_oom(16, || { waits += 1; Ok(()) })?.is_some());
        assert_eq!(waits, 2);
        Ok(())
    }

    #[test]
    fn scratch_oom_preserves_singleton_retirement_error_and_transfers_ownership_once() {
        let mut pool = Pool::default();
        pool.idle.push(Allocation { generation: 0, device: 1, ptr: ptr::null_mut(), capacity: 8 });
        pool.elements = 8;
        let result = pool.trim_after_oom(|device, pointers| {
            assert_eq!((device, pointers.len()), (1, 1));
            anyhow::bail!("injected singleton retirement failure")
        }).map(|_| panic!("allocation retried after failed retirement"));
        assert_eq!(result.unwrap_err().to_string(), "injected singleton retirement failure");
        assert_eq!(pool.elements, 0);
        assert_eq!(pool.trim_after_oom(|_, _| panic!("double retirement")).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires DS4_ASYNC_TRANSIENTS=1 and two CUDA devices"]
    fn cuda_scratch_oom_waits_for_peer_before_reusing_retired_buffer() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(stream: *mut c_void, callback: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
        }
        extern "C" fn finish(data: *mut c_void) {
            let finished = unsafe { Arc::from_raw(data.cast::<AtomicBool>()) };
            std::thread::sleep(std::time::Duration::from_millis(25));
            finished.store(true, Ordering::SeqCst);
        }
        ensure!(async_transients(), "requires async scratch");
        let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");
        let capacity = 4 << 20;
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let mut pool = Pool { limit: capacity, ..Default::default() };
        let generation = pool.epoch.retire();
        pool.idle.push(Allocation { generation, device: owner, ptr: raw, capacity });
        pool.elements = capacity;
        checked(unsafe { ds_set_device(peer) })?;
        let finished = Arc::new(AtomicBool::new(false));
        let ticket = Arc::into_raw(finished.clone());
        let rc = unsafe { cudaLaunchHostFunc(ptr::null_mut(), finish, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue delayed peer reader ({rc})");
        }
        let reused = pool.reuse_after_oom(capacity, || ScratchFence::wait(owner))?.unwrap();
        assert!(finished.load(Ordering::SeqCst));
        assert_eq!(reused.ptr, raw);
        assert_eq!(pool.elements, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_FREE_ALL_DEVICES=1 and two CUDA devices"]
    fn cuda_plain_scratch_pool_does_not_reuse_while_peer_side_stream_reads() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
            let gate = unsafe { Arc::from_raw(data.cast::<Gate>()) };
            gate.0.store(true, Ordering::SeqCst);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !gate.1.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if !gate.1.load(Ordering::SeqCst) {
                gate.2.store(true, Ordering::SeqCst);
            }
        }
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            std::env::var("DS4_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        let capacity = 1 << 20;
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let source_allocation = Allocation { generation: 0, device: owner, ptr: raw, capacity };
        checked(unsafe { ds_fill_bytes(owner, source_allocation.ptr.cast(), size_of::<f32>(), 0x2a) })?;
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };
        let pool = Arc::new(Mutex::new(Pool { limit: capacity, ..Pool::default() }));
        let source = Dev {
            allocation: Some(source_allocation),
            pool: pool.clone(),
            len: capacity,
            arena: false,
        };

        // Declared after the acquired resources so an error first opens this
        // gate, then lets the stream, peer destination and cached source drain.
        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");

        let copy_status = unsafe {
            cudaMemcpyPeerAsync(
                peer_copy.raw,
                peer,
                source.allocation.as_ref().expect("source is live").ptr.cast(),
                owner,
                size_of::<f32>(),
                stream.raw,
            )
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");
        // The callback blocks this stream, so the already queued DMA read is
        // pending when dropping the source records its retirement snapshot.
        drop(source);

        let attempt = (|| -> Result<Option<Allocation>> {
            let mut early = None;
            for _ in 0..32 {
                let checkout = pool.lock().unwrap_or_else(|e| e.into_inner()).checkout(capacity, |epoch| {
                    epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
                })?;
                if checkout.is_some() {
                    early = checkout;
                    break;
                }
            }
            Ok(early)
        })();
        // Always release the callback before propagating a checkout/copy error;
        // an owner-side retirement stream may be waiting for this peer stream.
        gate.1.store(true, Ordering::SeqCst);
        let early = attempt?;

        let premature_reuse = early.is_some();
        let mut reused = early;
        for _ in 0..5000 {
            if reused.is_some() {
                break;
            }
            reused = pool.lock().unwrap_or_else(|e| e.into_inner()).checkout(capacity, |epoch| {
                epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
            })?;
            if reused.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let same_address = reused.as_ref().is_some_and(|a| a.ptr == raw);
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        if let Some(allocation) = reused {
            drop(Dev { allocation: Some(allocation), pool: pool.clone(), len: capacity, arena: false });
        }
        pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
        ensure!(!premature_reuse, "pool reissued scratch while peer side-stream read was pending");
        ensure!(same_address, "pool did not reuse the retired allocation after the side-stream fence");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed the scratch contents: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_FREE_ALL_DEVICES=1 and two CUDA devices"]
    // `DS4_FREE_BATCH`: a batched reclaim must not free any buffer while a
    // registered side stream of the peer GPU still reads one of them (the one
    // shared fence covers every buffer of the batch). Run (GPU agent, both
    // inference GPUs idle):
    // DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    //   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    //   cuda_batched_reclaim_waits_for_peer_side_stream -- --ignored
    fn cuda_batched_reclaim_waits_for_peer_side_stream() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
            fn ds_free_deferred_pending(device: i32) -> usize;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
            let gate = unsafe { Arc::from_raw(data.cast::<Gate>()) };
            gate.0.store(true, Ordering::SeqCst);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !gate.1.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if !gate.1.load(Ordering::SeqCst) {
                gate.2.store(true, Ordering::SeqCst);
            }
        }
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            std::env::var("DS4_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        // Four idle buffers on the owner; the peer side stream reads the first.
        let capacity = 1 << 18;
        let mut pool = Pool { limit: usize::MAX, ..Pool::default() };
        let mut first = ptr::null_mut();
        for i in 0..4 {
            let mut raw = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
            if i == 0 {
                first = raw;
                checked(unsafe { ds_fill_bytes(owner, raw.cast(), size_of::<f32>(), 0x2a) })?;
            }
            pool.idle.push(Allocation { generation: 0, device: owner, ptr: raw, capacity });
            pool.elements += capacity;
        }
        // The read buffer is the oldest idle entry (popped last): the other
        // three ride on the same fence and must wait for it too.
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };

        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");
        let copy_status = unsafe {
            cudaMemcpyPeerAsync(peer_copy.raw, peer, first.cast(), owner, size_of::<f32>(), stream.raw)
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");

        let baseline = unsafe { ds_free_deferred_pending(owner) };
        let held = (|| -> Result<Vec<usize>> {
            let reclaimed = pool.reclaim_mode(usize::MAX, false, true, true);
            ensure!(reclaimed == 4 * capacity * size_of::<f32>(), "reclaimed {reclaimed} bytes");
            let mut pending = Vec::new();
            for _ in 0..50 {
                unsafe { ds_free_collect(owner, 0) };
                pending.push(unsafe { ds_free_deferred_pending(owner) });
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Ok(pending)
        })();
        gate.1.store(true, Ordering::SeqCst);
        let held = held?;
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut drained = false;
        for _ in 0..5000 {
            unsafe { ds_free_collect(owner, 0) };
            if unsafe { ds_free_deferred_pending(owner) } <= baseline {
                drained = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        ensure!(
            held.iter().all(|&n| n == baseline + 4),
            "a batched buffer was freed while the peer side stream still read it: pending {held:?}, baseline {baseline}"
        );
        ensure!(drained, "the batch was not freed after the reader finished");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_FREE_ALL_DEVICES=1 and two CUDA devices"]
    // The pooled-scratch regression above with the buffer owned by the decode
    // arena: a returned arena buffer must not be reissued while a peer side
    // stream still reads it. Run (GPU agent, both inference GPUs idle):
    // DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    //   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    //   cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads -- --ignored
    fn cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
            let gate = unsafe { Arc::from_raw(data.cast::<Gate>()) };
            gate.0.store(true, Ordering::SeqCst);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !gate.1.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if !gate.1.load(Ordering::SeqCst) {
                gate.2.store(true, Ordering::SeqCst);
            }
        }
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            std::env::var("DS4_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        let capacity = decode_arena::class(1 << 20);
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let source_allocation = Allocation { generation: 0, device: owner, ptr: raw, capacity };
        checked(unsafe { ds_fill_bytes(owner, source_allocation.ptr.cast(), size_of::<f32>(), 0x2a) })?;
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };
        let pool = Arc::new(Mutex::new(Pool {
            limit: capacity,
            arena: decode_arena::DecodeArena::new(owner, decode_arena::Config { limit: capacity, idle_steps: 0 }),
            ..Pool::default()
        }));
        ensure!(pool.lock().unwrap_or_else(|e| e.into_inner()).arena.admit(capacity, capacity).0, "arena admission");
        let source = Dev {
            allocation: Some(source_allocation),
            pool: pool.clone(),
            len: capacity,
            arena: true,
        };

        // Declared after the acquired resources so an error first opens this
        // gate, then lets the stream, peer destination and cached source drain.
        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");

        let copy_status = unsafe {
            cudaMemcpyPeerAsync(
                peer_copy.raw,
                peer,
                source.allocation.as_ref().expect("source is live").ptr.cast(),
                owner,
                size_of::<f32>(),
                stream.raw,
            )
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");
        // The callback blocks this stream, so the already queued DMA read is
        // pending when dropping the source records its retirement snapshot.
        drop(source);

        let attempt = (|| -> Result<Option<Allocation>> {
            let mut early = None;
            for _ in 0..32 {
                let checkout = pool.lock().unwrap_or_else(|e| e.into_inner()).arena_checkout(capacity, |epoch| {
                    epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
                })?;
                if checkout.is_some() {
                    early = checkout;
                    break;
                }
            }
            Ok(early)
        })();
        // Always release the callback before propagating a checkout/copy error;
        // an owner-side retirement stream may be waiting for this peer stream.
        gate.1.store(true, Ordering::SeqCst);
        let early = attempt?;

        let premature_reuse = early.is_some();
        let mut reused = early;
        for _ in 0..5000 {
            if reused.is_some() {
                break;
            }
            reused = pool.lock().unwrap_or_else(|e| e.into_inner()).arena_checkout(capacity, |epoch| {
                epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
            })?;
            if reused.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let same_address = reused.as_ref().is_some_and(|a| a.ptr == raw);
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        if let Some(allocation) = reused {
            drop(Dev { allocation: Some(allocation), pool: pool.clone(), len: capacity, arena: true });
        }
        pool.lock().unwrap_or_else(|e| e.into_inner()).release_arena_idle();
        ensure!(!premature_reuse, "arena reissued scratch while peer side-stream read was pending");
        ensure!(same_address, "arena did not reuse the retired allocation after the side-stream fence");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed the scratch contents: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    fn tiny_weights() -> Result<(tempfile::TempDir, Weights)> {
        let dir = tempfile::tempdir()?;
        let header = br#"{"v.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 16]);
        std::fs::write(dir.path().join("m.safetensors"), bytes)?;
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"v.weight":"m.safetensors"}}"#,
        )?;
        let weights = Weights::open(dir.path())?;
        Ok((dir, weights))
    }

    #[test]
    fn decode_arena_scope_and_bypasses_route_buffers() -> Result<()> {
        // Declared first: every runtime and buffer below is dropped while the
        // fake device is still active.
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let config = decode_arena::Config { limit: 1 << 20, idle_steps: 0 };
        let mut rt = Runtime::for_cpu_test(weights, Some(config));
        assert!(!rt.buffer(1000)?.arena, "outside the decode scope");
        rt.set_decode_arena_scope(true);
        assert!(rt.buffer(1000)?.arena);
        assert!(!rt.pooled_buffer(1000)?.arena, "peer-collect destinations stay pooled");
        let other = rt.buffer_on(1, 1000)?;
        assert!(!other.arena && other.device() == 1, "other-device buffers stay pooled");
        assert!(rt.buffer_on(0, 1000)?.arena, "buffer_on the current device is a decode buffer");
        assert!(!rt.on_device(1, |rt| rt.buffer(1000))?.arena);
        assert!(rt.on_device(0, |rt| rt.buffer(1000))?.arena);
        rt.vector_ptr("v.weight", 4)?;
        assert!(!rt.vectors["v.weight@0"].arena, "cached vectors stay pooled");
        assert!(rt.buffer(1000)?.arena, "every bypass is restored");
        // Reuse through `buffer` waits for the (fake) all-stream fence.
        fake_cuda::set_fence_ready(false);
        for _ in 0..20 {
            drop(rt.buffer(1000)?);
        }
        assert!(fake_cuda::snapshots() > 0, "returns are fenced");
        fake_cuda::set_fence_ready(true);
        let mallocs = fake_cuda::mallocs();
        let hit = rt.buffer(1000)?;
        assert!(hit.arena);
        assert_eq!(fake_cuda::mallocs(), mallocs, "reissued once the fence completed, no new allocation");
        drop(hit);
        rt.target_prefill = true;
        assert!(!rt.buffer(1000)?.arena, "prompt chunks keep the pooled path");
        rt.target_prefill = false;
        rt.set_decode_arena_scope(false);
        assert!(!rt.buffer(1000)?.arena);
        let (_dir2, weights) = tiny_weights()?;
        let mut off = Runtime::for_cpu_test(weights, None);
        off.set_decode_arena_scope(true);
        assert!(!off.buffer(1000)?.arena, "a runtime without the arena never uses it");
        drop((rt, off, other));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees(), "every buffer was freed exactly once");
        Ok(())
    }

    #[test]
    fn decode_arena_cap_falls_back_to_the_pool_or_evicts_unfitting_idle() -> Result<()> {
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let mut rt = Runtime::for_cpu_test(weights, Some(decode_arena::Config { limit: 8192, idle_steps: 0 }));
        rt.set_decode_arena_scope(true);
        let first = rt.buffer(5000)?; // class 5120
        assert!(first.arena);
        let over = rt.buffer(5000)?;
        assert!(!over.arena, "over the cap with nothing idle: the pooled path serves it");
        drop(first); // idle in the arena, quarantined
        let small = rt.buffer(2000)?; // class 2048: 5120 + 2048 fits under 8192
        assert!(small.arena);
        let frees = fake_cuda::frees();
        // class 3072 needs room: the idle 5120 cannot serve 3000 (> 1.5x its
        // class), so it is freed and the new class admitted.
        let mid = rt.buffer(3000)?;
        assert!(mid.arena);
        assert_eq!(fake_cuda::frees(), frees + 1);
        {
            let p = rt.pools[&0].lock().unwrap();
            assert_eq!((p.arena.owned(), p.arena.idle_len()), (2048 + 3072, 0));
        }
        drop((over, small, mid, rt));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees());
        Ok(())
    }

    #[test]
    fn decode_arena_reuse_needs_a_completed_fence_covering_the_return() -> Result<()> {
        use decode_arena::class;
        use std::cell::Cell;
        let pool = Arc::new(Mutex::new(Pool {
            limit: usize::MAX,
            arena: decode_arena::DecodeArena::new(0, decode_arena::Config { limit: 1 << 24, idle_steps: 0 }),
            ..Pool::default()
        }));
        let give = |capacity: usize| {
            assert!(pool.lock().unwrap().arena.admit(capacity, capacity).0);
            drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: ptr::null_mut(), capacity }),
                pool: pool.clone(), len: capacity, arena: true });
        };
        // Sixteen returns of class A trigger a snapshot at the next miss.
        for _ in 0..16 {
            give(class(4096));
        }
        let (ready, snapshots) = (Cell::new(false), Cell::new(0));
        let checkout = |len: usize| {
            pool.lock().unwrap().arena_checkout(len, |epoch| {
                epoch.advance(|| {
                    snapshots.set(snapshots.get() + 1);
                    Ok(ScratchFence::default())
                }, |_| Ok(ready.get()))
            })
        };
        assert!(checkout(4096)?.is_none(), "snapshot outstanding but not ready");
        assert_eq!(snapshots.get(), 1);
        // Returned after that snapshot was recorded: needs a second fence.
        give(class(100_000));
        assert!(checkout(4096)?.is_none());
        assert_eq!(snapshots.get(), 1, "one outstanding snapshot at a time");
        ready.set(true);
        assert_eq!(checkout(4096)?.map(|a| a.capacity), Some(class(4096)), "first fence completed");
        assert_eq!(snapshots.get(), 1);
        let mut late = None;
        let mut misses = 0;
        while late.is_none() && misses < 16 {
            late = checkout(100_000)?;
            misses += usize::from(late.is_none());
        }
        assert!(misses > 0, "the later return was not covered by the first fence");
        assert_eq!(late.map(|a| a.capacity), Some(class(100_000)));
        assert_eq!(snapshots.get(), 2, "it needed a second fence");
        Ok(())
    }

    #[test]
    fn repeated_scratch_checkout_shares_a_single_reader_snapshot() -> Result<()> {
        let mut pool = Pool::default();
        let mut fences = 0;
        for _ in 0..10 {
            for _ in 0..32 {
                let generation = pool.epoch.retire();
                pool.idle.push(Allocation { ptr: ptr::null_mut(), device: 0, capacity: 8, generation });
                pool.elements += 8;
            }
            let first = pool.checkout(8, |epoch| {
                epoch.advance(|| { fences += 1; Ok(ScratchFence::default()) }, |_| Ok(false))
            })?;
            assert!(first.is_none());
            assert_eq!(pool.elements, 256);
            assert!(pool.checkout(8, |epoch| epoch.advance(|| panic!(), |_| Ok(true)))?.is_some());
            for _ in 1..32 {
                assert!(pool.checkout(8, |_| panic!("completed scratch triggered a fence"))?.is_some());
            }
            assert_eq!(pool.elements, 0);
        }
        assert_eq!(fences, 10);
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_DEVICE"]
    fn rank_headroom_reclaims_idle_device_allocations() -> Result<()> {
        let dev = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let pool = Arc::new(Mutex::new(Pool {
            limit: 1024 << 18,
            ..Pool::default()
        }));
        for _ in 0..2 {
            let mut ptr = ptr::null_mut();
            let n = 2 << 20;
            checked(unsafe { ds_alloc_f32(dev, &mut ptr, n) })?;
            drop(Dev {
                allocation: Some(Allocation {
                    generation: 0,
                    device: dev,
                    ptr,
                    capacity: n,
                }),
                pool: pool.clone(),
                len: n,
                arena: false,
            });
        }
        assert_eq!(pool.lock().unwrap().elements, 4 << 20);
        // Exercise the pressure path with an injected free-byte reading, keeping
        // the rest of the workstation available to its other GPU clients.
        let available = crate::moe::reclaim_rank_headroom(
            dev,
            Some(&Arc::downgrade(&pool)),
            510 << 20,
            8 << 20,
        )?;
        assert!(available > 10 << 20);
        assert_eq!(pool.lock().unwrap().elements, 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires DS4_TEST_DEVICE on an inference GPU"]
    fn failed_request_allocation_leaves_next_cuda_launch_clean() -> Result<()> {
        unsafe extern "C" {
            fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
            fn cudaPeekAtLastError() -> i32;
        }
        let dev = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        checked(unsafe { ds_set_device(dev) })?;
        let (mut free, mut total) = (0, 0);
        assert_eq!(unsafe { cudaMemGetInfo(&mut free, &mut total) }, 0);
        let mut p = ptr::null_mut();
        assert_ne!(unsafe { ds_alloc_f32(dev, &mut p, total / 4 + 1) }, 0);
        assert!(p.is_null());
        assert_eq!(unsafe { cudaPeekAtLastError() }, 0);
        checked(unsafe { ds_alloc_f32(dev, &mut p, 1) })?;
        unsafe { ds_free(dev, p.cast()) };
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
    fn scratch_growth_covers_grouped_inputs_and_large_batch_head() -> Result<()> {
        let dev = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        let growth = |rows, cols, n, groups, mode| unsafe {
            ds_dense_growth(ctx, rows, cols, n, groups, mode, rows, 0)
        };
        let head = growth(129280, 5120, 512, 1, 7);
        let grouped = growth(1024, 512, 32, 8, 2);
        let stable = growth(24, 20480, 17, 1, 5);
        let fp32 = growth(512, 512, 32, 1, 0);
        unsafe { ds_dense_destroy(ctx) };
        assert_eq!(head, 512 * (5120 * 2 + 129280 * 4));
        assert_eq!(grouped, 32 * 8 * 512 * 2);
        assert_eq!(stable, 17 * 20 * 24 * 4);
        assert_eq!(fp32, 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires DS4_PREFILL_BLAS=1 and DS4_TEST_DEVICE"]
    fn wide_blas_controls_match_grouped_dyadic_reference() -> Result<()> {
        ensure!(
            std::env::var("DS4_PREFILL_BLAS")? == "1",
            "enable wide BLAS"
        );
        let device = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let (rows, cols, tokens, groups) = (48, 160, 193, 2);
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut raw) })?;
        struct Guard(*mut c_void);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Guard(raw);
        let mut weights = vec![0f32; rows * cols];
        for r in 0..rows {
            weights[r * cols + r * 19 % cols] = if r % 2 == 0 { 2. } else { -0.25 };
        }
        let half: Vec<_> = weights.iter().copied().map(half::bf16::from_f32).collect();
        let inputs: Vec<f32> = (0..tokens * groups * cols)
            .map(|i| ((i * 13 % 73) as f32 - 36.) / 8.)
            .collect();
        for (mode, source) in [
            (5, weights.as_ptr().cast::<c_void>()),
            (6, half.as_ptr().cast()),
        ] {
            let mut data = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    device,
                    &mut data,
                    source,
                    ptr::null(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device,
                ptr: data,
                rows,
                cols,
                mode,
                round_output: false,
            };
            let mut expected = vec![0.; rows * tokens];
            checked(unsafe {
                ds_gemm(
                    ctx.0,
                    w.ptr,
                    inputs.as_ptr(),
                    expected.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    tokens as i32,
                    groups as i32,
                    mode,
                )
            })?;
            let alloc = |n| -> Result<Allocation> {
                let mut raw = ptr::null_mut();
                checked(unsafe { ds_alloc_f32(device, &mut raw, n) })?;
                Ok(Allocation {
                    generation: 0,
                    device,
                    ptr: raw,
                    capacity: n,
                })
            };
            let x = alloc(inputs.len())?;
            let y = alloc(expected.len())?;
            checked(unsafe { ds_copy_f32(device, x.ptr, inputs.as_ptr(), inputs.len(), 0) })?;
            checked(unsafe {
                ds_project(
                    ctx.0,
                    w.ptr,
                    x.ptr,
                    y.ptr,
                    rows as i32,
                    cols as i32,
                    tokens as i32,
                    groups as i32,
                    mode,
                    0,
                    1,
                    4,
                    rows as i32,
                )
            })?;
            let mut actual = vec![0.; expected.len()];
            checked(unsafe { ds_copy_f32(device, actual.as_mut_ptr(), y.ptr, actual.len(), 1) })?;
            for i in 0..actual.len() {
                let r = i % rows;
                let k = r * 19 % cols;
                let value = weights[r * cols + k]
                    * inputs[((i / rows) * groups + r / (rows / groups)) * cols + k];
                assert_eq!(expected[i], value);
                assert_eq!(actual[i], value);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_PREFILL_LT=1 and DS4_TEST_DEVICE on an RTX PRO 6000"]
    fn wide_mxfp8_checks_groups_scales_and_workspace_reuse() -> Result<()> {
        ensure!(
            std::env::var("DS4_PREFILL_LT")? == "1",
            "enable the wide backend"
        );
        let device = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        struct ContextGuard(*mut c_void);
        impl Drop for ContextGuard {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut ctx) })?;
        let ctx = ContextGuard(ctx);
        for (tokens, groups, group_rows, cols) in
            [(129, 2, 128, 160), (257, 1, 512, 256), (129, 2, 128, 160)]
        {
            let rows = groups * group_rows;
            let mut weight = vec![0u8; rows * cols];
            let mut scales = vec![0u8; rows / 32 * (cols / 32)];
            for r in 0..rows {
                let k = (37 * r + 3) % cols;
                weight[r * cols + k] = if r % 2 == 0 { 0x38 } else { 0xb8 };
                for slab in 0..cols / 32 {
                    scales[(r / 32) * (cols / 32) + slab] = 125 + ((r / 32 + slab) % 6) as u8;
                }
            }
            let mut data = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    device,
                    &mut data,
                    weight.as_ptr().cast(),
                    scales.as_ptr().cast(),
                    rows as i32,
                    cols as i32,
                    4,
                )
            })?;
            let weight = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device,
                ptr: data,
                rows,
                cols,
                mode: 4,
                round_output: false,
            };
            let x: Vec<f32> = (0..tokens * groups * cols)
                .map(|i| {
                    let k = i % cols;
                    (1 + (i / cols + k % 7) % 8) as f32 * 2f32.powi((k / 32 % 4) as i32 - 2)
                })
                .collect();
            let mut y = vec![0.; tokens * rows];
            let buffer = |n| -> Result<Matrix> {
                let mut p = ptr::null_mut();
                checked(unsafe { ds_alloc_f32(device, &mut p, n) })?;
                Ok(Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device,
                    ptr: p.cast(),
                    rows: n,
                    cols: 1,
                    mode: 0,
                    round_output: false,
                })
            };
            let dx = buffer(x.len())?;
            let dy = buffer(y.len())?;
            checked(unsafe { ds_copy_f32(device, dx.ptr.cast(), x.as_ptr(), x.len(), 0) })?;
            checked(unsafe {
                ds_project(
                    ctx.0,
                    weight.ptr,
                    dx.ptr.cast(),
                    dy.ptr.cast(),
                    rows as i32,
                    cols as i32,
                    tokens as i32,
                    groups as i32,
                    4,
                    1,
                    1,
                    4,
                    rows as i32,
                )
            })?;
            checked(unsafe { ds_copy_f32(device, y.as_mut_ptr(), dy.ptr.cast(), y.len(), 1) })?;
            for (idx, actual) in y.iter().enumerate() {
                let (t, r) = (idx / rows, idx % rows);
                let k = (37 * r + 3) % cols;
                let scale = 2f32.powi(i32::from(scales[(r / 32) * (cols / 32) + k / 32]) - 127);
                let expected = x[(t * groups + r / group_rows) * cols + k]
                    * scale
                    * if r % 2 == 0 { 1. } else { -1. };
                assert_eq!(*actual, expected, "token {t}, row {r}");
            }
            assert_eq!(
                unsafe {
                    ds_dense_growth(
                        ctx.0,
                        rows as i32,
                        cols as i32,
                        tokens as i32,
                        groups as i32,
                        4,
                        rows as i32,
                        1,
                    )
                },
                0
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
    fn packed_head_uses_independent_bf16_to_e4m3_group_scales() -> Result<()> {
        let device: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut ctx) })?;
        struct Handle(*mut c_void);
        impl Drop for Handle {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Handle(ctx);
        let weights: Vec<_> = (0..3)
            .flat_map(|r| {
                (0..64).map(move |i| {
                    let n = if i < 32 { 1.0625 } else { 1024.0 }; // The first group ties to 1.0 in E4M3.
                    half::bf16::from_f32([n, -n, 0.][r])
                })
            })
            .collect();
        let mut data = ptr::null_mut();
        checked(unsafe {
            ds_upload(
                device,
                &mut data,
                weights.as_ptr().cast(),
                ptr::null(),
                3,
                64,
                3,
            )
        })?;
        let w = Matrix {
            full: std::ptr::null_mut(),
            peer: None,
            device,
            ptr: data,
            rows: 3,
            cols: 64,
            mode: 3,
            round_output: false,
        };
        let x: Vec<_> = (0..64)
            .map(|i| if i < 32 { 1. } else { 1. / 64. })
            .collect();
        let mut y = [0.; 3];
        checked(unsafe { ds_gemm(ctx.0, w.ptr, x.as_ptr(), y.as_mut_ptr(), 3, 64, 1, 1, 3) })?;
        assert_eq!(y, [544., -544., 0.]);
        let mut batch = vec![];
        for n in 1..=5 {
            batch.extend(x.iter().map(|v| v * n as f32));
        }
        let mut multi = [0.; 15];
        checked(unsafe {
            ds_gemm(
                ctx.0,
                w.ptr,
                batch.as_ptr(),
                multi.as_mut_ptr(),
                3,
                64,
                5,
                1,
                3,
            )
        })?;
        for (n, v) in multi.as_chunks::<3>().0.iter().enumerate() {
            let positive = half::bf16::from_f32(544. * (n + 1) as f32).to_f32();
            assert_eq!(*v, [positive, -positive, 0.]);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
    fn markov_chain_and_greedy_reductions() -> Result<()> {
        let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let cols = 517usize;
        let upload =
            |bytes: *const c_void, rows: usize, cols: usize, mode: i32| -> Result<Matrix> {
                let mut p = ptr::null_mut();
                checked(unsafe {
                    ds_upload(
                        dev,
                        &mut p,
                        bytes,
                        ptr::null(),
                        rows.try_into()?,
                        cols.try_into()?,
                        mode,
                    )
                })?;
                Ok(Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device: dev,
                    ptr: p,
                    rows,
                    cols,
                    mode,
                    round_output: false,
                })
            };
        let as_f32 = |v: &[f32]| upload(v.as_ptr().cast(), 1, v.len(), 0);
        let mut x = vec![-1f32; cols * 3];
        x[15] = 1.;
        x[512] = 1.;
        x[cols + 300] = 2.;
        x[cols * 2 + 2] = f32::NAN;
        let mut scores = as_f32(&x)?;
        let tmp = as_f32(&vec![0.; 3 * 32])?;
        let ids = as_f32(&[0.; 3])?;
        let mut host = [0.; 3];
        let read = |dst: &mut [f32]| {
            checked(unsafe { ds_copy_f32(dev, dst.as_mut_ptr(), ids.ptr.cast(), dst.len(), 1) })
        };
        assert_eq!(
            unsafe {
                ds4_argmax(
                    dev,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [15., 300., -1.]);
        x.fill(0.);
        scores = as_f32(&x)?;
        let mut emb = vec![half::bf16::ZERO; cols * 256];
        let mut head = emb.clone();
        for (i, (from, to)) in [(4, 33), (33, 512), (512, 9)].into_iter().enumerate() {
            emb[from * 256 + i] = half::bf16::ONE;
            head[to * 256 + i] = half::bf16::from_f32(2.);
        }
        let e = upload(emb.as_ptr().cast(), cols, 256, 1)?;
        let h = upload(head.as_ptr().cast(), cols, 256, 1)?;
        assert_eq!(
            unsafe {
                ds4_markov(
                    dev,
                    e.ptr,
                    h.ptr,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    4,
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [33., 512., 9.]);
        x[1] = f32::INFINITY;
        scores = as_f32(&x)?;
        assert_eq!(
            unsafe {
                ds4_markov(
                    dev,
                    e.ptr,
                    h.ptr,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    4,
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [-1.; 3]);
        let n = 4096;
        let mut logits = [0., 3f32.ln()].repeat(n);
        logits[0] = f32::NAN;
        let scores = as_f32(&logits)?;
        let scratch = as_f32(&vec![0.; n * 2])?;
        let samples = as_f32(&vec![0.; n])?;
        assert_eq!(
            unsafe {
                ds4_sample(
                    dev,
                    scores.ptr.cast(),
                    scratch.ptr.cast(),
                    samples.ptr.cast(),
                    n as i32,
                    2,
                    1.,
                    123456,
                )
            },
            0
        );
        let mut draws = vec![0.; n];
        checked(unsafe { ds_copy_f32(dev, draws.as_mut_ptr(), samples.ptr.cast(), n, 1) })?;
        assert_eq!(draws[0], -1.);
        let frequency = draws.iter().filter(|&&x| x == 1.).count() as f64 / (n - 1) as f64;
        assert!(
            (0.72..0.78).contains(&frequency),
            "unexpected categorical probability {frequency}"
        );
        assert_eq!(
            unsafe {
                ds4_sample(
                    dev,
                    scores.ptr.cast(),
                    scratch.ptr.cast(),
                    samples.ptr.cast(),
                    n as i32,
                    2,
                    f32::MAX,
                    123456,
                )
            },
            0
        );
        checked(unsafe { ds_copy_f32(dev, draws.as_mut_ptr(), samples.ptr.cast(), n, 1) })?;
        assert!(draws[1..].iter().all(|v| *v == 0. || *v == 1.));
        let hot = draws[1..].iter().filter(|&&v| v == 1.).count();
        assert!((1800..2300).contains(&hot));
        Ok(())
    }
    #[test]
    #[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
    fn packed_dense_matches_mxfp8_and_is_batch_invariant() -> Result<()> {
        let dev = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let (rows, cols, batch, groups) = (128usize, 128usize, 9usize, 2usize);
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37 + i / 13) % 125) as u8) | (((i % 3 == 0) as u8) << 7))
            .collect();
        let sc: Vec<u8> = (0..rows / 32 * cols / 32)
            .map(|j| 119 + (j % 7) as u8)
            .collect();
        let x: Vec<f32> = (0..cols * groups * batch)
            .map(|i| half::bf16::from_f32(((i * 17 % 257) as f32 - 127.) / 97.).to_f32())
            .collect();
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        let run = |mode: i32| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    dev,
                    &mut raw,
                    w.as_ptr().cast(),
                    sc.as_ptr().cast(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device: dev,
                ptr: raw,
                rows,
                cols,
                mode,
                round_output: false,
            };
            let mut all = vec![0.; rows * batch];
            let mut single = all.clone();
            checked(unsafe {
                ds_gemm(
                    ctx,
                    w.ptr,
                    x.as_ptr(),
                    all.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    batch as i32,
                    groups as i32,
                    mode,
                )
            })?;
            for (input, out) in x
                .chunks_exact(cols * groups)
                .zip(single.chunks_exact_mut(rows))
            {
                checked(unsafe {
                    ds_gemm(
                        ctx,
                        w.ptr,
                        input.as_ptr(),
                        out.as_mut_ptr(),
                        rows as i32,
                        cols as i32,
                        1,
                        groups as i32,
                        mode,
                    )
                })?;
            }
            Ok((all, single))
        };
        // Per-row head scales include independent signs and exponents for every
        // vocabulary row and each group of 32 channels. Exercise a partial 8-row tile.
        let head_weights: Vec<_> = (0..rows * cols)
            .map(|i| {
                half::bf16::from_f32(
                    (((i * 11) % 91) as f32 - 45.)
                        * 2f32.powi(((i / cols + i % cols / 32) % 13) as i32 - 6),
                )
            })
            .collect();
        let head_run = |mode: i32| -> Result<Vec<f32>> {
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    dev,
                    &mut raw,
                    head_weights.as_ptr().cast(),
                    ptr::null(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device: dev,
                ptr: raw,
                rows,
                cols,
                mode,
                round_output: true,
            };
            let mut out = vec![0.; rows * batch];
            checked(unsafe {
                ds_gemm(
                    ctx,
                    w.ptr,
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    batch as i32,
                    1,
                    mode,
                )
            })?;
            Ok(out)
        };
        for (a, b) in head_run(3)?.into_iter().zip(head_run(7)?) {
            assert!(
                (a - b).abs() <= (0.01 * a.abs()).max(0.01),
                "wrong per-row head scale {a}, {b}"
            );
        }
        let (base, _) = run(2)?;
        let (packed, single) = run(4)?;
        unsafe { ds_dense_destroy(ctx) };
        assert_eq!(
            packed, single,
            "projection depended on other tokens in the block"
        );
        for (a, b) in base.into_iter().zip(packed) {
            assert!(
                (a - b).abs() < 0.001 * (1. + a.abs()),
                "wrong packed tile: reference {a}, got {b}"
            );
        }
        Ok(())
    }
}
