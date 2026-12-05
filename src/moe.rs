//! DeepSeek V4.1 Flash text MoE. Weights stay mmap-backed on the host until an
//! expert is actually selected. Each GPU independently selects reusable slots.
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::{
    collections::{BTreeSet, HashMap},
    ffi::{c_char, c_void, CStr},
    ptr,
};

use crate::{
    runtime::{Dev, Pool, Runtime},
    weights::Weights,
};

mod scratch_preflight;

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const EXPERTS: usize = 384;
const TOP_K: usize = 6;
const DRAFT_EXPERTS: usize = 128;
const DRAFT_TOP_K: usize = 3;
const SLOT_BYTES: usize = 3 * (HIDDEN * INTER * 3 / 8 + 2 * (HIDDEN + INTER));
#[cfg(feature = "recipe-prefill")]
mod tp2;
#[cfg(feature = "recipe-prefill")]
pub(crate) const RANK_SLOT_BYTES: usize =
    3 * (HIDDEN * (INTER / 2) * 3 / 8 + 2 * (HIDDEN + INTER / 2));
const MAX_GROUP_ROWS: usize = 256;
const MAX_GROUP_EXPERTS: usize = 64;

#[repr(C)]
struct Job {
    expert: usize,
    begin: i32,
    count: i32,
}

/// Device pointers of one device's prompt descriptors (`ds_prompt_desc_build`).
#[repr(C)]
#[derive(Clone, Copy)]
struct PromptDescOut {
    rows: *const c_void,
    jobs: *const c_void,
    cold: *const c_void,
    offsets: *const c_void,
    ids: *const c_void,
    slot: *const c_void,
    zero: *const c_void,
}
impl Default for PromptDescOut {
    fn default() -> Self {
        Self {
            rows: ptr::null(),
            jobs: ptr::null(),
            cold: ptr::null(),
            offsets: ptr::null(),
            ids: ptr::null(),
            slot: ptr::null(),
            zero: ptr::null(),
        }
    }
}
/// A routed row whose expert has no VRAM slot (cold plan or missing).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ColdRow {
    expert: i32,
    token: i32,
    output: i32,
    weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RoutedRow {
    expert: usize,
    token: i32,
    output: i32,
    weight: f32,
}

unsafe extern "C" {
    fn ds_moe_error(error: i32) -> *const c_char;
    fn ds_moe_cache_bytes(device: i32, bytes: *mut usize) -> i32;
    fn ds_moe_free_bytes(device: i32, bytes: *mut usize) -> i32;
    fn ds_moe_transient_bytes(device: i32, bytes: *mut usize) -> i32;
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaPeekAtLastError() -> i32;
    fn cudaGetLastError() -> i32;
    fn ds_trace_cuda_malloc(slot: *mut *mut c_void, bytes: usize, tag: *const std::ffi::c_char) -> i32;
    fn ds_moe_upload_parts(slot: *mut c_void, parts: *const *const c_void, coalesce: i32) -> i32;
    fn ds_moe_free_full_uploads(device: i32, uploads: *mut c_void);
    fn ds_cold_alloc(bytes: usize, ptr: *mut *mut c_void) -> i32;
    fn ds_cpuexp_init(path: *const c_char, cpus: *const i32, ncpus: i32, max_t: i32, prec: i32) -> i32;
    fn ds_cpuexp_register(slot: i32, n_exp: i32, table: *const *const c_void) -> i32;
    fn ds_cpuexp_discard(device: i32, slot: i32);
    fn ds_cpuexp_prepare_host(device: i32) -> i32;
    fn ds_cpuexp_submit(
        slot: i32,
        t: i32,
        jobs: *const i32,
        n_jobs: i32,
        tok: *const i32,
        w: *const f32,
        r: i32,
        x: *const f32,
        device: i32,
    ) -> i32;
    fn ds_cpuexp_combine(slot: i32, rows: *const i32, n: i32, top_k: i32, weighted: *mut f32) -> i32;
    fn ds_cpuexp_stats(out: *mut u64, n: i32) -> i32;
    fn ds_cpuexp_prepare_dev(device: i32, peer: i32, bytes: *mut usize) -> i32;
    fn ds_cpuexp_publish_dev(
        slot: i32,
        packed: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        table_p: *const c_void,
        table_q: *const c_void,
        parity: i32,
        div: i32,
        x: *const f32,
        device: i32,
        peer_device: i32,
    ) -> i32;
    fn ds_cpuexp_misses(device: i32, out: *mut u32, max: i32) -> i32;
    fn ds_cpuexp_combine_dev(slot: i32, max_rows: i32, top_k: i32, weighted: *mut f32, device: i32) -> i32;
    fn ds_moe_peer_collect_dev_n(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        dest: *const i32,
        count: *const i32,
        max_rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_promote_copy(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut *mut c_void,
        done: *mut *mut c_void,
    ) -> i32;
    fn ds_promote_stream_destroy(device: i32, stream: *mut c_void);
    fn ds_promote_done(done: *mut c_void) -> i32;
    fn ds_lookahead_start(packed: *const f32, n: usize, host: *mut f32, ready: *mut *mut c_void) -> i32;
    fn ds_event_mark(ev: *mut *mut c_void) -> i32;
    fn ds_event_wait_host(ev: *mut c_void) -> i32;
    fn ds_event_free(ev: *mut c_void);
    fn ds_stream_wait_event(ev: *mut c_void) -> i32;
    fn ds_promote_copy_after(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut *mut c_void,
        done: *mut *mut c_void,
        before: *mut c_void,
    ) -> i32;
    fn ds_host_pinned(bytes: usize, out: *mut *mut c_void) -> i32;
    fn ds_moe_copy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_moe_peer_reduce(
        link: *mut c_void,
        peer_rows: *const f32,
        peer_sum: *mut f32,
        tokens: i32,
        offsets: *const i32,
        ids: *const i32,
        rows: i32,
    ) -> i32;
    fn ds_moe_peer_collect_reduced(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        slot: *const i32,
        zero: *const i32,
        n_zero: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_cold_stream_create(device: i32, out: *mut *mut c_void) -> i32;
    fn ds_cold_stream_destroy(stream: *mut c_void);
    fn ds_f32_to_half(src: *const f32, dst: *mut c_void, n: usize) -> i32;
    fn ds_moe_peer_prepare(
        link: *mut c_void,
        kind: PeerStorage,
        half: *const c_void,
        count: usize,
        rows: usize,
        bytes: *mut usize,
    ) -> i32;
    fn ds_moe_peer_stage_early(link: *mut c_void, input: *const c_void, bytes: usize) -> i32;
    fn ds_moe_peer_stage_bytes(
        link: *mut c_void,
        input: *const c_void,
        bytes: usize,
        rows: usize,
        peer_x: *mut *mut c_void,
        peer_output: *mut *mut f32,
    ) -> i32;
    fn ds_recipe_group_cold(
        stream: *mut c_void,
        jobs: *const Job,
        n_jobs: i32,
        routes: *const RoutedRow,
        rows: i32,
        x: *const c_void,
        x_half: i32,
        weighted: *mut f32,
        max_ctas: i32,
        staged: i32,
    ) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_scratch_prepare(stream: *mut c_void, bytes: usize) -> i32;
    fn ds_cold_ring_init(stream: *mut c_void, slots: i32) -> i32;
    fn ds_cold_stage(
        stream: *mut c_void,
        pinned: *const *const c_void,
        n: i32,
        slots_out: *mut *mut c_void,
    ) -> i32;
    fn ds_moe_stage_full_begin(state: *mut *mut c_void, slab: *mut *mut u8) -> i32;
    fn ds_moe_stage_full_fill(slab: *mut u8, parts: *const *const c_void, piece: i32, pieces: i32);
    fn ds_moe_stage_full_commit(state: *mut c_void, slot: *mut c_void) -> i32;
    fn ds_slot_table_alloc(device: i32, entries: i32, table: *mut *mut c_void) -> i32;
    fn ds_slot_table_free(device: i32, table: *mut c_void);
    fn ds_slot_table_set(table: *mut c_void, index: i32, value: u64) -> i32;
    fn ds_slot_table_set_many(table: *mut c_void, index: *const i32, value: *const u64, n: i32) -> i32;
    // Tests replace the fatal path with a panic (`table_divergence_fatal`).
    #[cfg_attr(test, allow(dead_code))]
    fn ds_fatal_exit(what: *const c_char);
    fn ds_slot_table_read(device: i32, table: *const c_void, entries: i32, host: *mut u64) -> i32;
    fn ds_homes_begin(link: *mut *mut c_void, a: i32, b: i32) -> i32;
    fn ds_homes_pull(
        link: *mut c_void,
        slot: i32,
        dst_dev: i32,
        dst: *mut c_void,
        src_dev: i32,
        src: *const c_void,
        bytes: usize,
    ) -> i32;
    fn ds_homes_release(link: *mut c_void, slot: i32, src_dev: i32) -> i32;
    fn ds_homes_zero(device: i32, p: *mut f32, n: usize) -> i32;
    fn ds_homes_copy(device: i32, dst: *mut f32, src: *const f32, n: usize) -> i32;
    fn ds_homes_add(device: i32, dst: *mut f32, src: *const f32, n: usize) -> i32;
    fn ds_moe_build_decode(
        packed: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        slots: *const c_void,
        parity: i32,
        div: i32,
        staged: i32,
        job_size: i32,
        jobs: *mut c_void,
        rows: *mut c_void,
        counts: *mut i32,
        max_jobs: i32,
        max_rows: i32,
        skip_missing: i32,
        dest: *mut i32,
    ) -> i32;
    fn ds_desc_counts_begin(device: i32, counts_dev: *const i32) -> i32;
    fn ds_desc_counts_wait(device: i32, out: *mut i32) -> i32;
    fn ds_moe_peer_collect_dev(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        dest_dev: *const i32,
        rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_peer_routes(
        link: *mut c_void,
        packed: *const f32,
        count: usize,
        peer_packed: *mut *mut f32,
    ) -> i32;
    fn ds_moe_run_resident(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        device_jobs: *const c_void,
        max_jobs: i32,
        device_rows: *const c_void,
        max_rows: i32,
        x: *const f32,
        weighted: *mut f32,
        mcg: i32,
        splits: i32,
        fused: i32,
    ) -> i32;
    fn ds_moe_route_topk(
        logits: *const f32,
        bias: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        out: *mut f32,
    ) -> i32;
    fn ds_moe_router_start(
        host: *mut *mut f32,
        capacity: *mut usize,
        ready: *mut *mut c_void,
        logits: *const f32,
        count: usize,
    ) -> i32;
    fn ds_moe_router_wait(ready: *mut c_void) -> i32;
    fn ds_moe_router_free(device: i32, host: *mut f32, ready: *mut c_void);

    fn ds_moe_free(device: i32, slot: *mut c_void);
    fn ds_slot_try_alloc(device: i32, slot: *mut *mut c_void, bytes: usize, malloc_oom: *mut bool) -> i32;
    fn ds_slot_alloc(device: i32, slot: *mut *mut c_void, bytes: usize) -> i32;
    fn ds_slot_free(device: i32, slot: *mut c_void);
    fn ds_slot_pool_release(device: i32, devices: *const i32, n: i32, free: *mut usize) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn ds_alloc_f32(device: i32, out: *mut *mut f32, len: usize) -> i32;
    fn ds_free(device: i32, ptr: *mut c_void);
    fn ds_moe_peer_begin(link: *mut *mut c_void, primary: i32, peer: i32) -> i32;
    fn ds_prompt_desc_prepare(device: i32, batch: i32, bytes: *mut usize) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_recipe_scratch_bytes(jobs: i32, rows: i32, rank: bool) -> usize;
    fn ds_prompt_desc_build(
        device: i32,
        packed: *const f32,
        batch: i32,
        slots_layer: *const c_void,
        parity: i32,
        div: i32,
        staged: i32,
        max_rows: i32,
        max_jobs: i32,
        sink: i32,
        out: *mut PromptDescOut,
    ) -> i32;
    fn ds_prompt_desc_counts(device: i32, counts: *mut i32) -> i32;
    fn ds_prompt_desc_cold(device: i32, n: i32, host: *mut c_void) -> i32;
    fn ds_moe_peer_reduce_dev(
        link: *mut c_void,
        peer_rows: *const f32,
        peer_sum: *mut f32,
        tokens: i32,
        offsets_dev: *const c_void,
        ids_dev: *const c_void,
    ) -> i32;
    fn ds_moe_peer_collect_reduced_dev(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        slot_dev: *const c_void,
        zero_dev: *const c_void,
        n_zero: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_recipe_group_dev(
        scratch: *mut *mut c_void,
        capacity: *mut usize,
        jobs_dev: *const c_void,
        nj: i32,
        rows_dev: *const c_void,
        rows: i32,
        x: *const c_void,
        x_half: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_peer_mark_compact(link: *mut c_void) -> i32;
    fn ds_moe_peer_end(link: *mut c_void) -> i32;
    fn ds_moe_peer_free(link: *mut c_void);
    #[cfg(test)]
    fn ds_moe_peer_capacity(link: *mut c_void) -> usize;
    fn ds_moe_peer_stage(
        link: *mut c_void,
        x: *const f32,
        nx: usize,
        rows: usize,
        peer_x: *mut *mut f32,
        peer_output: *mut *mut f32,
    ) -> i32;
    fn ds_moe_peer_collect(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        destinations: *const i32,
        rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_shared_swiglu(gate: *mut f32, up: *const f32, count: usize) -> i32;
    fn ds_moe_finish(routed: *const f32, shared_out: *mut f32, count: usize, top_k: i32) -> i32;
    fn ds_moe_defer_finish_once(dev: i32);
    fn ds_moe_defer_disarm(dev: i32);
    fn ds_moe_deferred_cancel(dev: i32);
    fn ds_moe_deferred_flush(dev: i32) -> i32;
    fn ds_moe_peer_collect_finish(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        codes: *const u8,
        weighted: *const f32,
        shared_out: *mut f32,
        top_k: i32,
        y_bf16: *mut c_void,
    ) -> i32;
    fn ds_moe_run_dev(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        jobs: *const Job,
        n_jobs: i32,
        routes: *const RoutedRow,
        rows: i32,
        x: *const f32,
        weighted: *mut f32,
        mcg: i32,
        splits: i32,
        inline_metadata: i32,
        fused: i32,
        use_graph: i32,
        x_half: i32,
    ) -> i32;
    fn ds_moe_graph_release(scratch: *mut c_void);
    #[cfg(test)]
    fn ds_moe_run(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        jobs: *const Job,
        n_jobs: i32,
        experts: *const usize,
        x: *const f32,
        y: *mut f32,
        rows: i32,
    ) -> i32;
}

#[derive(Debug)]
struct MoeCudaError(i32, String);
impl std::fmt::Display for MoeCudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA MoE error {}: {}", self.0, self.1)
    }
}
impl std::error::Error for MoeCudaError {}

#[derive(Debug)]
struct SlotExhausted { resource: &'static str, device: i32, bytes: usize }

impl std::fmt::Display for SlotExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA out of memory allocating {} on device {} ({} bytes)", self.resource, self.device, self.bytes)
    }
}
impl std::error::Error for SlotExhausted {}

// The native slot allocator clears only a matching malloc OOM in the target
// context. Do not consume a pending caller-context error here.
fn slot_result(code: i32, malloc_oom: bool, resource: &'static str, device: i32, bytes: usize) -> Result<()> {
    if code == 0 { return Ok(()) }
    if malloc_oom {
        return Err(SlotExhausted { resource, device, bytes }.into());
    }
    let message = unsafe { CStr::from_ptr(ds_moe_error(code)) }.to_string_lossy();
    Err(anyhow::Error::new(MoeCudaError(code, message.into_owned())))
        .with_context(|| format!("allocating {resource} on device {device} ({bytes} bytes)"))
}

const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;
/// Free VRAM kept outside the expert cache for allocations that do not
/// reclaim expert slots themselves (CUDA libraries, native scratch).
/// `DS4_MOE_HEADROOM_MIB` overrides the 512 MiB default.
/// `DS4_RANK_RECLAIM=1` restores pool reclaim in the prompt rank-shard path.
#[cfg(feature = "recipe-prefill")]
fn rank_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RANK_RECLAIM").as_deref() == Ok("1"))
}

fn full_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_FULL_RECLAIM").as_deref() != Ok("0"))
}

pub(crate) fn expert_headroom() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("DS4_MOE_HEADROOM_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(512 << 20, |mib| mib << 20)
    })
}

fn cuda(code: i32) -> Result<()> {
    if code != 0 {
        // cudaErrorMemoryAllocation is 2 in the CUDA runtime ABI. An exhausted
        // request may retire its state and retry on this same worker thread.
        // Leave unrelated asynchronous errors available to their own caller.
        if code == CUDA_ERROR_MEMORY_ALLOCATION && unsafe { cudaPeekAtLastError() } == code {
            unsafe { cudaGetLastError() };
        }
        let message = unsafe { CStr::from_ptr(ds_moe_error(code)) }.to_string_lossy();
        return Err(MoeCudaError(code, message.into_owned()).into());
    }
    Ok(())
}

fn retry_allocation(
    mut allocate: impl FnMut() -> i32,
    recover: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let code = allocate();
    if code != CUDA_ERROR_MEMORY_ALLOCATION {
        return cuda(code);
    }
    // Consume this OOM before synchronizing or launching anything else.
    let _ = cuda(code);
    recover()?;
    cuda(allocate())
}

// Plain allocations reserve a safety margin. A pooled allocation that fits
// can reuse committed CUDA pool bytes immediately, even inside that margin.
pub(crate) const TRANSIENT_MARGIN: usize = 64 << 20;

fn reservation_shortfall(bytes: usize, target: usize, available: usize, pooled: bool) -> usize {
    if pooled && available >= bytes {
        return 0;
    }
    target.saturating_sub(available)
}

#[derive(Clone, Copy)]
enum Pressure {
    Plain { reclaim: usize },
    Pool { retry_failed: bool },
}

impl Pressure {
    fn target(self, bytes: usize, first_free: usize) -> usize {
        let margin = 64 << 20;
        match self {
            Self::Plain { .. } => bytes,
            Self::Pool { retry_failed: false } => bytes.saturating_add(margin),
            Self::Pool { retry_failed: true } => bytes.max(first_free).saturating_add(margin),
        }
    }
}

/// The steps of one allocation-pressure pass, in the order `run_pressure`
/// takes them (a trait so the order is testable without a GPU).
trait PressureSteps {
    /// Physical free bytes after draining every execution device.
    fn measure(&mut self) -> Result<usize>;
    /// Free the idle pooled scratch (once per pass).
    fn trim_scratch(&mut self) -> Result<usize>;
    /// Free the idle peer index (once per pass).
    fn trim_index(&mut self) -> Result<usize>;
    /// `DS4_DECODE_ARENA=1`: free the arena's idle buffers (once per pass),
    /// only after no expert slot is left to evict.
    fn release_arena(&mut self) -> Result<usize>;
    /// Evict up to a batch of expert slots toward `needed` bytes, decrementing
    /// `remaining`; sets it to 0 when no candidate is left.
    fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()>;
}

fn run_pressure(
    steps: &mut impl PressureSteps,
    mut remaining: usize,
    target: impl Fn(usize) -> usize,
    first_free: &mut Option<usize>,
    final_free: &mut usize,
) -> Result<()> {
    let (mut scratch_done, mut index_done, mut arena_done) = (false, false, false);
    loop {
        let free = steps.measure()?;
        *final_free = free;
        let target = target(*first_free.get_or_insert(free));
        if free >= target {
            return Ok(());
        }
        if !scratch_done {
            scratch_done = true;
            if steps.trim_scratch()? != 0 {
                continue; // Re-measure before relinquishing the idle index.
            }
        }
        if !index_done {
            index_done = true;
            if steps.trim_index()? != 0 {
                continue;
            }
        }
        if remaining == 0 {
            if !arena_done {
                arena_done = true;
                if steps.release_arena()? != 0 {
                    continue;
                }
            }
            return Ok(());
        }
        steps.evict(&mut remaining, target - free)?;
    }
}

struct DevicePressure<'a> {
    cache: &'a mut DeviceCache,
    idle_scratch: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    idle_pool: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    arena_idle: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    group_start: u64,
}

impl PressureSteps for DevicePressure<'_> {
    fn measure(&mut self) -> Result<usize> {
        drained_physical_free(self.cache.device, &self.cache.execution_devices)
    }
    fn trim_scratch(&mut self) -> Result<usize> {
        reclaim_once(&mut self.idle_scratch, |pool| {
            pool.lock().unwrap_or_else(|p| p.into_inner()).trim_scratch_checked()
        })
    }
    fn trim_index(&mut self) -> Result<usize> {
        let released = reclaim_once(&mut self.idle_pool, |pool| {
            let mut idle = pool.lock().unwrap_or_else(|p| p.into_inner());
            idle.peer_index.as_mut().map_or(Ok(0), |index| index.trim_idle())
        })?;
        if released != 0 {
            eprintln!("scratch recovery device={} peer_index_released_bytes={released}", self.cache.device);
        }
        Ok(released)
    }
    fn release_arena(&mut self) -> Result<usize> {
        let released = reclaim_once(&mut self.arena_idle, |pool| {
            Ok(pool.lock().unwrap_or_else(|p| p.into_inner()).release_arena_idle())
        })?;
        if released != 0 {
            eprintln!("scratch recovery device={} decode_arena_released_bytes={released}", self.cache.device);
        }
        Ok(released)
    }
    fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()> {
        let cache = &mut *self.cache;
        let mut released = 0;
        for _ in 0..8.min(*remaining) {
            let Some(victim) = cache.eviction_candidate(self.group_start) else {
                *remaining = 0;
                break;
            };
            let (slot, count) = cache.remove_victim(victim)?;
            unsafe { ds_slot_free(cache.device, slot as *mut c_void) };
            *remaining -= 1;
            released += count;
            if released >= needed {
                break;
            }
        }
        Ok(())
    }
}

fn drained_physical_free(device: i32, execution_devices: &[i32]) -> Result<usize> {
    let mut free = 0;
    let rc = unsafe {
        ds_slot_pool_release(device, execution_devices.as_ptr(), execution_devices.len().try_into()?, &mut free)
    };
    if rc < 0 { cuda(-rc)?; }
    ensure!(rc == 1, "unexpected CUDA pressure drain status {rc}");
    Ok(free)
}

// A concurrent return must not keep a pressure pass cycling through the
// Rust pools ahead of its bounded expert-slot eviction budget.
fn reclaim_once<T>(source: &mut Option<T>, reclaim: impl FnOnce(T) -> Result<usize>) -> Result<usize> {
    source.take().map_or(Ok(0), reclaim)
}

type IdlePool = std::sync::Weak<std::sync::Mutex<Pool>>;
pub(crate) fn reclaim_rank_headroom(
    device: i32,
    pool: Option<&IdlePool>,
    free: usize,
    slot: usize,
) -> Result<usize> {
    let missing = (expert_headroom() + slot).saturating_sub(free);
    if missing > 0 {
        if let Some(pool) = pool.and_then(|p| p.upgrade()) {
            if pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reclaim(missing)
                > 0
            {
                let mut measured = 0;
                cuda(unsafe { ds_moe_cache_bytes(device, &mut measured) })?;
                return Ok(measured);
            }
        }
    }
    Ok(free)
}

#[derive(Default)]
pub struct MoeCache {
    pub(crate) execution_devices: Vec<i32>,
    pub(crate) reclaimable: HashMap<i32, IdlePool>,
    devices: HashMap<i32, DeviceCache>,
    metrics: Metrics,
}

#[derive(Default)]
struct Metrics {
    routes: usize,
    unique: usize,
    uploads: usize,
    capacity_queries: usize,
}

impl MoeCache {
    /// Called once per scheduler step: whether any resident request decodes.
    pub(crate) fn set_decoders_active(&mut self, active: bool) {
        for cache in self.devices.values_mut() {
            cache.decoders_active = active;
        }
    }

    /// Whether the current scheduler step also decodes requests.
    pub(crate) fn decoders_active(&self) -> bool {
        self.devices.values().any(|c| c.decoders_active)
    }

    /// `DS4_RANK_DROP=1`: with no prompt in progress, free every prompt rank
    /// shard at once. Prompts fill free VRAM with rank slots up to the expert
    /// headroom and nothing reclaimed them after the prompt, so decode ran at
    /// that edge: each transient allocation paid `cudaMemGetInfo` plus
    /// synchronous slot frees (C4 decode ~13 % slower after one fresh 60k prompt).
    #[cfg(feature = "recipe-prefill")]
    pub(crate) fn drop_rank_slots(&mut self) -> usize {
        let mut freed = 0;
        for cache in self.devices.values_mut() {
            if cache.rank_bytes == 0 {
                continue;
            }
            let victims: Vec<_> = cache
                .eviction_order
                .iter()
                .filter(|(_, _, key)| {
                    matches!(key.2, SlotFormat::Rank(_)) && !cache.pinned.contains(key)
                })
                .copied()
                .collect();
            for victim in victims {
                cache.eviction_order.remove(&victim);
                let key = victim.2;
                let bytes = key.2.bytes();
                if let Some((slot, ..)) = cache.slots.remove(&key) {
                    cache.resident_bytes -= bytes;
                    cache.rank_bytes = cache.rank_bytes.saturating_sub(bytes);
                    unsafe { ds_slot_free(cache.device, slot as *mut c_void) };
                    freed += bytes;
                }
            }
        }
        freed
    }

    /// Called before each prompt chunk with the prompt tokens still to ingest.
    pub(crate) fn set_prompt_remaining(&mut self, tokens: usize) {
        for cache in self.devices.values_mut() {
            cache.prompt_remaining = tokens;
        }
    }

    /// Whether the prompt being prefilled runs its expert layers on the
    /// full-format (decode) slots instead of the TP2 rank shards: prompts with
    /// fewer new tokens than `DS4_FULL_TAIL_ROWS` (default 8192, one chunk).
    /// Short tails after decode then skip re-staging thousands of rank shards.
    pub(crate) fn set_prompt_full_path(&mut self, new_tokens: usize) {
        let full = new_tokens < full_tail_rows();
        for cache in self.devices.values_mut() {
            cache.prompt_full_path = full;
        }
    }

    /// Verify every device's slot-table mirror (diagnostic).
    pub(crate) fn verify_slot_tables(&self) -> Result<()> {
        for cache in self.devices.values() {
            cache.verify_slot_table()?;
        }
        Ok(())
    }

    fn device(&mut self, device: i32) -> Result<&mut DeviceCache> {
        Ok(match self.devices.entry(device) {
            std::collections::hash_map::Entry::Occupied(v) => v.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut cache = DeviceCache::new(device)?;
                if !self.execution_devices.is_empty() {
                    cache.execution_devices.clone_from(&self.execution_devices);
                }
                cache.idle_pool = self.reclaimable.get(&device).cloned();
                v.insert(cache)
            }
        })
    }
    pub(crate) fn recover_plain(&mut self, device: i32, bytes: usize, resource: &'static str) -> Result<()> {
        self.device(device)?.recover_allocation(resource, bytes, u64::MAX)
    }
    pub(crate) fn recover_transient_allocation(
        &mut self, device: i32, bytes: usize, resource: &'static str, pooled: bool, retry_failed: bool,
    ) -> Result<bool> {
        let cache = self.device(device)?;
        if pooled {
            cache.release_pressure(resource, bytes, Pressure::Pool { retry_failed }, u64::MAX)
        } else {
            // Ordinary malloc needs physical bytes. The preflight has already
            // reclaimed idle buffers; drain all execution devices before eviction.
            cache.release_pressure(resource, bytes.saturating_add(TRANSIENT_MARGIN), Pressure::Plain { reclaim: 0 }, u64::MAX)
        }
    }
    /// Make room before an uncached dense projection uploads its resident
    /// weight and conversion buffers. Freeing a slot waits for pending uses.
    pub fn reserve(&mut self, device: i32, bytes: usize) -> Result<()> {
        self.reserve_storage(device, bytes, false, None)
    }

    /// ds_alloc_f32 uses the default CUDA pool when async transients are enabled.
    pub(crate) fn reserve_transient(&mut self, device: i32, bytes: usize) -> Result<()> {
        self.reserve_storage(device, bytes, crate::runtime::async_transients(), None)
    }

    pub(crate) fn reserve_plain_scratch(&mut self, device: i32, bytes: usize, target: usize) -> Result<()> {
        self.reserve_storage(device, bytes, false, Some(target))
    }

    pub(crate) fn recover_plain_scratch(&mut self, device: i32, target: usize) -> Result<()> {
        self.device(device)?
            .release_pressure("pooled-scratch", target, Pressure::Plain { reclaim: 0 }, u64::MAX)
            .map(|_| ())
    }

    pub(crate) fn scratch_expert_usage(&self, device: i32) -> (usize, usize, usize, usize) {
        let Some(cache) = self.devices.get(&device) else { return (0, 0, 0, 0) };
        let mut evictable_slots = 0;
        let mut evictable_bytes = 0;
        for &(_, _, key) in &cache.eviction_order {
            if cache.can_evict_key(key) {
                evictable_slots += 1;
                evictable_bytes += key.2.bytes();
            }
        }
        let resident_slots = cache.slots.len() + cache.promoting.len();
        (resident_slots, cache.resident_bytes, evictable_slots, evictable_bytes)
    }

    fn reserve_storage(&mut self, device: i32, bytes: usize, pooled: bool, scratch_oom_target: Option<usize>) -> Result<()> {
        let target = scratch_oom_target.unwrap_or_else(|| bytes.saturating_add(TRANSIENT_MARGIN));
        let pool = self.reclaimable.get(&device).and_then(|p| p.upgrade());
        let cache = self.devices.get_mut(&device);
        if pool.is_none() && cache.as_ref().is_none_or(|c| c.slots.is_empty()) {
            return Ok(());
        }
        let mut free = 0;
        cuda(unsafe {
            if pooled { ds_moe_transient_bytes(device, &mut free) }
            else { ds_moe_free_bytes(device, &mut free) }
        })?;
        let missing = reservation_shortfall(bytes, target, free, pooled);
        if missing > 0 && !pooled && crate::runtime::async_transients() {
            // Slot frees can remain in the CUDA pool. Only measured physical
            // bytes can satisfy a caller that subsequently uses cudaMalloc.
            return self.device(device)?.release_pressure(
                "plain-reservation", target, Pressure::Plain { reclaim: missing }, u64::MAX,
            ).map(|_| ());
        }
        let mut released = 0;
        if missing > 0 {
            if let Some(pool) = pool {
                released = pool
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .reclaim(missing);
            }
        }
        let Some(cache) = cache else {
            return Ok(());
        };
        let mut evicted = 0usize;
        while released < missing && cache.has_evictable() {
            let Some((slot, size)) = cache.evict_reservation_slot(scratch_oom_target.is_some())? else {
                break;
            };
            released += size;
            evicted += 1;
            unsafe { ds_slot_free(device, slot as *mut c_void) };
        }
        if evicted > 0 && reserve_log() {
            eprintln!(
                "reserve device={device} bytes={bytes} free={free} missing={missing} released={released} evicted={evicted} slots_left={}",
                cache.slots.len()
            );
        }
        Ok(())
    }


}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Layer {
    Backbone(usize),
    Draft(usize),
}

impl Layer {
    fn full(self, expert: usize) -> Key {
        Key(self, expert, SlotFormat::Full)
    }
    fn base(self) -> String {
        match self {
            Self::Backbone(n) => format!("layers.{n}.ffn"),
            Self::Draft(n) => format!("mtp.{n}.ffn"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SlotFormat {
    Full,
    #[cfg(feature = "recipe-prefill")]
    Rank(u8),
}
impl SlotFormat {
    fn bytes(self) -> usize {
        match self {
            Self::Full => SLOT_BYTES,
            #[cfg(feature = "recipe-prefill")]
            Self::Rank(_) => RANK_SLOT_BYTES,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key(Layer, usize, SlotFormat);

/// Hasher for the expert cache's `Key` maps. The keys are internal (layer,
/// expert, format), so std's DoS-resistant SipHash buys nothing, and every
/// routed expert costs several lookups per decode layer (`touch`: the slot,
/// its pinned check and both sibling formats). A multiply-rotate hash (the
/// rustc `FxHasher` step) is several times cheaper. Only the iteration order
/// of these maps changes (std's was randomized per process); no decision
/// depends on it: eviction follows `eviction_order`, a `BTreeSet`.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);
impl KeyHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl std::hash::Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(u64::from(n));
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
    #[inline]
    fn write_isize(&mut self, n: isize) {
        self.add(n as u64);
    }
}
type KeyBuild = std::hash::BuildHasherDefault<KeyHasher>;
type KeyMap<V> = HashMap<Key, V, KeyBuild>;
type KeySet = std::collections::HashSet<Key, KeyBuild>;
const EXPERT_KEYS: usize = 40 * EXPERTS + 3 * DRAFT_EXPERTS;

fn frequency_index(Key(layer, expert, _): Key) -> usize {
    match layer {
        Layer::Backbone(n) => n * EXPERTS + expert,
        Layer::Draft(n) => 40 * EXPERTS + n * DRAFT_EXPERTS + expert,
    }
}
pub(crate) fn recipe_prefill_enabled() -> Result<bool> {
    let enabled = switch("DS4_RECIPE_PREFILL", false)?;
    ensure!(
        !enabled || cfg!(feature = "recipe-prefill"),
        "DS4_RECIPE_PREFILL requires the recipe-prefill build feature"
    );
    Ok(enabled)
}

pub(crate) fn tp2_prefill_enabled() -> Result<bool> {
    let enabled = switch("DS4_TP2_PREFILL", false)?;
    ensure!(
        !enabled || cfg!(feature = "recipe-prefill"),
        "DS4_TP2_PREFILL requires the recipe-prefill build feature"
    );
    Ok(enabled)
}

pub(crate) fn encoder_preload_layers(
    value: Result<String, std::env::VarError>,
    tp2: bool,
) -> Result<usize> {
    let layers = match value {
        Ok(v) => v
            .parse::<usize>()
            .context("invalid DS4_TP2_PRELOAD_LAYERS")?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(e) => return Err(e.into()),
    };
    ensure!(layers <= 20, "DS4_TP2_PRELOAD_LAYERS must be in 0..=20");
    ensure!(
        layers == 0 || tp2,
        "DS4_TP2_PRELOAD_LAYERS requires DS4_TP2_PREFILL=1"
    );
    Ok(layers)
}

#[cfg(feature = "recipe-prefill")]
pub(crate) use tp2::preload_encoder;

pub(crate) fn switch(name: &str, default: bool) -> Result<bool> {
    match std::env::var(name).as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => bail!("{name} must be 0 or 1"),
    }
}

#[derive(Default)]
struct RouterRead {
    host: *mut f32,
    capacity: usize,
    ready: *mut c_void,
}

impl RouterRead {
    fn start(&mut self, logits: &Dev) -> Result<()> {
        self.start_ptr(logits.as_ptr(), logits.len())
    }

    fn start_ptr(&mut self, logits: *const f32, len: usize) -> Result<()> {
        cuda(unsafe {
            ds_moe_router_start(
                &mut self.host,
                &mut self.capacity,
                &mut self.ready,
                logits,
                len,
            )
        })
    }

    fn scores(&self, len: usize) -> Result<&[f32]> {
        ensure!(
            len <= self.capacity && !self.host.is_null(),
            "uninitialized router read"
        );
        cuda(unsafe { ds_moe_router_wait(self.ready) })?;
        Ok(unsafe { std::slice::from_raw_parts(self.host, len) })
    }
}

// Keeps the peer's default stream ordered with the primary activation pool.
// Finish the join on every error path, before the borrowed GPU tensors drop.
struct PeerWork(*mut c_void);
impl PeerWork {
    fn begin(cache: &mut DeviceCache, peer: i32) -> Result<Self> {
        cuda(unsafe { ds_moe_peer_begin(&mut cache.peer_link, cache.device, peer) })
            .context("enabling CUDA peer access for expert parallelism")?;
        Ok(Self(cache.peer_link))
    }

    fn finish(mut self) -> Result<()> {
        let link = std::mem::replace(&mut self.0, ptr::null_mut());
        cuda(unsafe { ds_moe_peer_end(link) })
    }
}
impl Drop for PeerWork {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ds_moe_peer_end(self.0) };
        }
    }
}

struct PublishedCpuJob<F: FnOnce()> {
    slot: i32,
    discard: Option<F>,
}

fn published_cpu_job(device: i32, slot: i32) -> PublishedCpuJob<impl FnOnce()> {
    PublishedCpuJob {
        slot,
        discard: Some(move || unsafe { ds_cpuexp_discard(device, slot) }),
    }
}

impl<F: FnOnce()> PublishedCpuJob<F> {
    fn complete(mut self) {
        self.discard = None;
    }
}

impl<F: FnOnce()> Drop for PublishedCpuJob<F> {
    fn drop(&mut self) {
        if let Some(discard) = self.discard.take() {
            discard();
        }
    }
}

struct PendingSlot {
    device: i32,
    ptr: *mut c_void,
}

impl PendingSlot {
    fn commit(mut self) -> usize {
        std::mem::replace(&mut self.ptr, ptr::null_mut()) as usize
    }
}
impl Drop for PendingSlot {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ds_slot_free(self.device, self.ptr) };
        }
    }
}

// Exclusive mutable access to one device's cache moves to a scoped launch
// thread. The thread selects that CUDA device before accessing any allocation.
// CUDA resources are owned by the device/context, not the creating OS thread.
unsafe impl Send for DeviceCache {}

struct DeviceCache {
    execution_devices: Vec<i32>,
    idle_pool: Option<IdlePool>,
    device: i32,
    limit_bytes: usize,
    #[cfg(feature = "recipe-prefill")]
    prefill_limit_bytes: Option<usize>,
    slots: KeyMap<(usize, u64)>,
    resident_bytes: usize,
    eviction_order: BTreeSet<(u64, u64, Key)>,
    // Static hot set (`DS4_HOT_PIN=1`): never evicted.
    pinned: KeySet,
    frequencies: Option<Box<[u64]>>,
    // Full-format (decode) misses evict prefill rank shards before any full
    // slot. Shards inherit their expert's decode count, so LFU alone keeps
    // the unused shards of decode-hot experts after a long prompt.
    rank_first: bool,
    decoding: bool,
    // While a prompt streams rank shards, they may displace full (decode)
    // slots until shards hold this share of resident bytes. Plain LFU keeps
    // decode-hot full slots and makes the prompt's shards evict each other.
    prefill_shard_share: f64,
    rank_bytes: usize,
    // Displacement applies only in scheduler steps without decoding
    // requests; with decoders active the two formats would thrash.
    decoders_active: bool,
    // Short prompts need the displaced decode experts again for their tail
    // and first decode step; only prompts with this much left displace.
    prompt_remaining: usize,
    prompt_full_path: bool,
    prefill_shard_min_remaining: usize,
    // The staged peer-to-primary collect is executed by the peer's copy
    // engine. Freeing its destination on the primary does not wait for that
    // copy, so the buffer lives until this device's next router read.
    retired_collect: Option<Dev>,
    /// The routed rows a deferred finish (`DS4_DEFER_FINISH`) still reads.
    retired_weighted: Option<Dev>,
    clock: u64,
    scratch: usize,
    scratch_bytes: usize,
    router: RouterRead,
    /// A router launched ahead of `forward()` (two-chunk prompt pipelining):
    /// `forward()` for the same layer, input and batch skips the logits GEMM,
    /// the top-k and the read-back start and only waits.
    prelaunched: Option<Prelaunched>,
    uploads: usize,
    overlap_router: bool,
    parallel_prefill_router: bool,
    cached_capacity: bool,
    packed_upload: bool,
    inline_metadata: bool,
    recipe_prefill: bool,
    cuda_graph: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_prefill: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_packed_input: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_peer_dma: bool,
    #[cfg(feature = "recipe-prefill")]
    stage_rank_weights: bool,
    #[cfg(feature = "recipe-prefill")]
    upload_workspace: *mut c_void,
    // Pinned double buffer for full-slot uploads during wide prompt groups.
    full_uploads: *mut c_void,
    // Side stream (+ its own scratch) for the pinned cold experts of prompt groups.
    cold_stream: *mut c_void,
    // `DS4_CPU_EXPERTS`: cold experts being copied into slots on a side
    // stream while the CPU serves them (key, slot, completion event).
    promote_stream: *mut c_void,
    promoting: Vec<(Key, usize, usize)>,
    // `DS4_PREFETCH`: the lookahead routes of the current layer (pinned host
    // copy, ready event, the routed buffer kept alive) and the event that
    // orders this device's prefetch copies (recorded before attention).
    look_host: usize,
    look: Option<(usize, usize, usize, Dev)>,
    look_pre: usize,
    #[cfg(feature = "recipe-prefill")]
    rank_workspace: tp2::Workspace,
    // Prompt rank shards cut from full slots: the layer's source pointers and
    // the eviction guard that keeps them valid while the rank threads run.
    #[cfg(feature = "recipe-prefill")]
    shard_sources: Option<tp2::ShardSources>,
    #[cfg(feature = "recipe-prefill")]
    protect_full_layer: Option<usize>,
    #[cfg(feature = "recipe-prefill")]
    shard_builder: *mut c_void,
    // Device mirror of the full-slot pointers (`DS4_GPU_SLOT_TABLE=1`).
    slot_table: *mut c_void,
    // `DS4_SLOT_TABLE_BATCH=1`: while set, `mirror_slot` queues its updates
    // (index, value) in order; `end_table_batch` launches them at once.
    table_batch: bool,
    table_pending: Vec<(i32, u64)>,
    // Persistent storage for the resident decode descriptors (`DS4_GPU_DISPATCH=1`).
    desc: *mut c_void,
    desc_bytes: usize,
    fused: bool,
    packed_decode: bool,
    parallel: bool,
    parallel_draft: bool,
    staged: bool,
    peer_link: *mut c_void,
    metrics: bool,
}

fn expert_budget_bytes(raw: &str, name: &str) -> Result<usize> {
    let gib: f64 = raw
        .parse()
        .with_context(|| format!("{name} must be a number"))?;
    ensure!(gib.is_finite() && gib >= 0.0, "invalid {name}");
    let configured = (gib * 1073741824.0) as usize;
    Ok(configured.min((configured / SLOT_BYTES).max(1) * SLOT_BYTES))
}

impl DeviceCache {
    fn new(device: i32) -> Result<Self> {
        let limit_bytes = expert_budget_bytes(
            &std::env::var("DS4_MOE_CACHE_GIB").unwrap_or_else(|_| "78".into()),
            "DS4_MOE_CACHE_GIB",
        )?;
        #[cfg(feature = "recipe-prefill")]
        let prefill_limit_bytes = match std::env::var("DS4_TP2_PREFILL_EXPERT_GIB") {
            Ok(raw) => Some(expert_budget_bytes(&raw, "DS4_TP2_PREFILL_EXPERT_GIB")?),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.into()),
        };
        let recipe_prefill = recipe_prefill_enabled()?;
        Ok(Self {
            execution_devices: vec![device],
            idle_pool: None,
            recipe_prefill,
            cuda_graph: switch("DS4_MOE_CUDA_GRAPH", false)?,
            #[cfg(feature = "recipe-prefill")]
            tp2_prefill: tp2_prefill_enabled()?,
            #[cfg(feature = "recipe-prefill")]
            tp2_packed_input: switch("DS4_TP2_PACKED_INPUT", false)?,
            #[cfg(feature = "recipe-prefill")]
            stage_rank_weights: switch("DS4_TP2_STAGE_WEIGHTS", false)?,
            #[cfg(feature = "recipe-prefill")]
            upload_workspace: ptr::null_mut(),
            full_uploads: ptr::null_mut(),
            cold_stream: ptr::null_mut(),
            promote_stream: ptr::null_mut(),
            promoting: Vec::new(),
            look_host: 0,
            look: None,
            look_pre: 0,
            #[cfg(feature = "recipe-prefill")]
            tp2_peer_dma: switch("DS4_TP2_PEER_DMA", false)?,
            #[cfg(feature = "recipe-prefill")]
            rank_workspace: tp2::Workspace::default(),
            #[cfg(feature = "recipe-prefill")]
            shard_sources: None,
            #[cfg(feature = "recipe-prefill")]
            protect_full_layer: None,
            #[cfg(feature = "recipe-prefill")]
            shard_builder: ptr::null_mut(),
            slot_table: ptr::null_mut(),
            table_batch: false,
            table_pending: Vec::new(),
            desc: ptr::null_mut(),
            desc_bytes: 0,
            device,
            limit_bytes,
            #[cfg(feature = "recipe-prefill")]
            prefill_limit_bytes,
            slots: KeyMap::default(),
            resident_bytes: 0,
            eviction_order: BTreeSet::new(),
            pinned: KeySet::default(),
            frequencies: match std::env::var("DS4_EXPERT_EVICTION").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("lru") => None,
                Ok("lfu") => Some(vec![0; EXPERT_KEYS].into_boxed_slice()),
                _ => bail!("DS4_EXPERT_EVICTION must be lru or lfu"),
            },
            rank_first: switch("DS4_EVICT_RANK_FIRST", true)?,
            prefill_shard_share: match std::env::var("DS4_PREFILL_SHARD_SHARE") {
                Ok(v) => v
                    .parse::<f64>()
                    .ok()
                    .filter(|f| (0.0..=1.0).contains(f))
                    .context("DS4_PREFILL_SHARD_SHARE must be in 0..=1")?,
                Err(_) => 0.0,
            },
            rank_bytes: 0,
            decoders_active: false,
            prompt_remaining: 0,
            prompt_full_path: false,
            prefill_shard_min_remaining: match std::env::var("DS4_PREFILL_SHARD_MIN_REMAINING") {
                Ok(v) => v
                    .parse()
                    .context("invalid DS4_PREFILL_SHARD_MIN_REMAINING")?,
                Err(_) => 16384,
            },
            retired_collect: None,
            retired_weighted: None,
            decoding: false,
            clock: 0,
            scratch: 0,
            scratch_bytes: 0,
            router: RouterRead::default(),
            prelaunched: None,
            uploads: 0,
            parallel_prefill_router: switch("DS4_PARALLEL_PREFILL_ROUTER", false)?,
            overlap_router: switch("DS4_MOE_OVERLAP_ROUTER", true)?,
            cached_capacity: switch("DS4_MOE_CACHED_CAPACITY", true)?,
            packed_upload: switch("DS4_MOE_PACKED_UPLOAD", true)?,
            inline_metadata: switch("DS4_MOE_INLINE_METADATA", true)?,
            fused: switch("DS4_MOE_FUSED", false)?,
            packed_decode: switch("DS4_MOE_PACKED_DECODE", false)?,
            parallel: switch("DS4_EXPERT_PARALLEL", false)?,
            parallel_draft: switch("DS4_EXPERT_PARALLEL_DRAFT", false)?,
            staged: switch("DS4_EXPERT_STAGED", true)?,
            peer_link: ptr::null_mut(),
            metrics: switch("DS4_MOE_STATS", false)?,
        })
    }

    // Only allocation attempts enter this path. Never retry a dispatch: its
    // uploads or kernels may already have modified device state.
    fn recover_allocation(
        &mut self,
        resource: &'static str,
        bytes: usize,
        group_start: u64,
    ) -> Result<()> {
        self.release_pressure(resource, bytes, Pressure::Plain { reclaim: bytes }, group_start).map(|_| ())
    }

    fn release_pressure(
        &mut self,
        resource: &'static str,
        bytes: usize,
        pressure: Pressure,
        group_start: u64,
    ) -> Result<bool> {
        let before = self.slots.len();
        let mut original = 0;
        cuda(unsafe { cudaGetDevice(&mut original) })?;
        let mut first_free = None;
        let mut final_free = 0;
        let result = (|| {
            cuda(unsafe { cudaSetDevice(self.device) })?;
            let mut idle_pool = self.idle_pool.as_ref().and_then(|p| p.upgrade());
            // `DS4_DECODE_ARENA=1`: the arena's idle buffers are released only
            // once no expert slot is left to evict.
            let arena_idle = idle_pool.clone();
            if let Pressure::Plain { reclaim } = pressure {
                if let Some(pool) = idle_pool.take() {
                    // The pressure pass drains every device and collects all
                    // deferred frees before it measures: no poll window.
                    pool.lock().unwrap_or_else(|p| p.into_inner()).reclaim_no_wait(reclaim);
                }
            }
            let idle_scratch = idle_pool.clone();
            // The pool may hold fragmented chunks. Re-measure physical bytes
            // after each batch. The initial slot count bounds the whole pass.
            let remaining = self.slots.len();
            let mut steps = DevicePressure {
                cache: self,
                idle_scratch,
                idle_pool,
                arena_idle,
                group_start,
            };
            run_pressure(&mut steps, remaining, |first| pressure.target(bytes, first), &mut first_free, &mut final_free)
        })();
        let restore = cuda(unsafe { cudaSetDevice(original) });
        let result = result.and(restore);
        let trigger = if resource == "plain-reservation" { "reservation" } else { "OOM" };
        let retry = !matches!(pressure, Pressure::Pool { retry_failed: true }) || first_free.is_some_and(|n| final_free > n);
        let outcome = if result.is_err() { "failed" } else if retry { "retry" } else { "exhausted" };
        eprintln!("MoE allocation {trigger} resource={resource} device={} requested_bytes={bytes} physical_free={final_free} evicted_slots={} recovery={outcome}",
            self.device, before - self.slots.len());
        result.map(|_| retry)
    }

    fn allocation(
        &mut self,
        resource: &'static str,
        bytes: usize,
        group_start: u64,
        allocate: impl FnMut() -> i32,
    ) -> Result<()> {
        retry_allocation(allocate, || {
            self.recover_allocation(resource, bytes, group_start)
        }).with_context(|| format!("allocating {resource} on device {} ({bytes} bytes)", self.device))
    }

    fn take_slot_after_oom(
        &mut self, bytes: usize, group_start: u64, wait: impl FnOnce(i32) -> Result<()>,
    ) -> Result<Option<usize>> {
        let victim = self.eviction_candidate_matching(group_start, |key| key.2.bytes() == bytes);
        let Some(victim) = victim else { return Ok(None) };
        wait(self.device)?;
        Ok(Some(self.remove_victim(victim)?.0))
    }

    // An allocator can reject a slot even when aggregate pool/driver bytes
    // fit. Replacing an equal-size resident slot needs no new allocation.
    fn allocate_slot(&mut self, resource: &'static str, bytes: usize, group_start: u64) -> Result<*mut c_void> {
        let device = self.device;
        let mut raw = ptr::null_mut();
        let mut malloc_oom = false;
        let mut status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
        if malloc_oom {
            if crate::runtime::async_transients() {
                if let Some(slot) = self.take_slot_after_oom(bytes, group_start, crate::runtime::ScratchFence::wait)
                    .with_context(|| format!("retiring {resource} victim on device {device} ({bytes} bytes)"))? {
                    static REUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = REUSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        eprintln!("MoE allocation OOM resource={resource} device={device} requested_bytes={bytes} recovery=reused-victim reuse_count={n}");
                    }
                    return Ok(slot as *mut c_void);
                }
            }
            if crate::runtime::async_transients() {
                self.release_pressure(resource, bytes, Pressure::Pool { retry_failed: false }, group_start)?;
            } else {
                self.recover_allocation(resource, bytes, group_start)?;
            }
            status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
            if malloc_oom && crate::runtime::async_transients()
                && self.release_pressure(resource, bytes, Pressure::Pool { retry_failed: true }, group_start)? {
                status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
            }
            eprintln!("MoE allocation retry resource={resource} device={device} requested_bytes={bytes} status={status}");
        }
        slot_result(status, malloc_oom, resource, device, bytes)?;
        Ok(raw)
    }

    fn ensure_scratch(&mut self, bytes: usize, group_start: u64) -> Result<()> {
        if self.scratch_bytes >= bytes {
            return Ok(());
        }
        // Callers select this cache's device before growth.
        if self.scratch != 0 {
            unsafe {
                ds_moe_graph_release(self.scratch as *mut c_void);
                ds_free(self.device, self.scratch as *mut c_void);
            }
            self.scratch = 0;
            self.scratch_bytes = 0;
        }
        let mut raw = ptr::null_mut();
        self.allocation("kernel-scratch", bytes, group_start, || unsafe {
            ds_trace_cuda_malloc(&mut raw, bytes, c"src/moe.rs:kernel-scratch".as_ptr())
        })?;
        self.scratch = raw as usize;
        self.scratch_bytes = bytes;
        Ok(())
    }

    fn ensure_cold_stream(&mut self, group_start: u64) -> Result<()> {
        if !self.cold_stream.is_null() {
            return Ok(());
        }
        let count = cold_ring();
        let mut stream = ptr::null_mut();
        cuda(unsafe { ds_cold_stream_create(self.device, &mut stream) })?;
        let status = self.allocation(
            "cold-ring",
            count as usize * SLOT_BYTES,
            group_start,
            || unsafe { ds_cold_ring_init(stream, count) },
        );
        if let Err(error) = status {
            unsafe { ds_cold_stream_destroy(stream) };
            return Err(error);
        }
        self.cold_stream = stream;
        Ok(())
    }

    #[cfg(feature = "recipe-prefill")]
    fn prepare_cold_scratch(&mut self, jobs: usize, rows: usize, group_start: u64) -> Result<()> {
        let bytes = unsafe { ds_recipe_scratch_bytes(jobs as i32, rows as i32, false) };
        let stream = self.cold_stream;
        self.allocation("cold-scratch", bytes, group_start, || unsafe {
            ds_cold_scratch_prepare(stream, bytes)
        })
    }

    fn ensure_resident_scratch(&mut self, rows: usize) -> Result<()> {
        let bytes = rows * ((8 * HIDDEN + 2 * INTER) * size_of::<f32>() + HIDDEN * 2);
        self.ensure_scratch(bytes, self.clock)
    }

    fn evict_reservation_slot(&mut self, scratch_oom: bool) -> Result<Option<(usize, usize)>> {
        let Some(victim) = self.eviction_candidate(u64::MAX) else { return Ok(None) };
        let removed = self.remove_victim(victim);
        // Eager reservations historically stop on an eviction failure. Once
        // malloc has failed, a failed mirror update or broken LRU must reach
        // the caller before another malloc can run.
        if scratch_oom { removed.map(Some) } else { Ok(removed.ok()) }
    }

    fn evict_slot(&mut self, group_start: u64) -> Result<(usize, usize)> {
        let victim = self
            .eviction_candidate(group_start)
            .context("no evictable expert slot")?;
        self.remove_victim(victim)
    }

    fn eviction_candidate(&self, group_start: u64) -> Option<(u64, u64, Key)> {
        self.eviction_candidate_matching(group_start, |_| true)
    }

    fn can_evict_key(&self, key: Key) -> bool {
        // A full slot can still supply a peer's rank thread until the layer finishes.
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && matches!(key.0, Layer::Backbone(l) if Some(l) == self.protect_full_layer) {
            return false;
        }
        !self.pinned.contains(&key)
    }

    fn eviction_candidate_matching(&self, group_start: u64, matches: impl Fn(Key) -> bool) -> Option<(u64, u64, Key)> {
        // Most entries predate this CUDA group. Skip its pinned slots even
        // when their frequency is lower than every evictable slot.
        let evictable = |&&(_, age, key): &&(u64, u64, Key)| {
            age <= group_start && matches(key) && self.can_evict_key(key)
        };
        #[cfg(feature = "recipe-prefill")]
        let shard = (self.rank_first && self.decoding)
            .then(|| {
                self.eviction_order
                    .iter()
                    .filter(evictable)
                    .find(|(_, _, key)| matches!(key.2, SlotFormat::Rank(_)))
                    .copied()
            })
            .flatten()
            .or_else(|| {
                (!self.decoding
                    && !self.decoders_active
                    && self.prompt_remaining >= self.prefill_shard_min_remaining
                    && (self.rank_bytes as f64)
                        < self.prefill_shard_share * self.resident_bytes as f64)
                    .then(|| {
                        self.eviction_order
                            .iter()
                            .filter(evictable)
                            .find(|(_, _, key)| key.2 == SlotFormat::Full)
                            .copied()
                    })
                    .flatten()
            });
        #[cfg(not(feature = "recipe-prefill"))]
        let shard = None;
        shard.or_else(|| self.eviction_order.iter().find(evictable).copied())
    }

    fn remove_victim(&mut self, victim: (u64, u64, Key)) -> Result<(usize, usize)> {
        let key = victim.2;
        let slot = self.slots.get(&key).context("missing LRU slot")?.0;
        self.mirror_slot(key, 0)?;
        self.slots.remove(&key);
        self.eviction_order.remove(&victim);
        let bytes = key.2.bytes();
        self.resident_bytes -= bytes;
        if key.2 != SlotFormat::Full {
            self.rank_bytes = self.rank_bytes.saturating_sub(bytes);
        }
        Ok((slot, bytes))
    }

    fn available_slots(
        resident_bytes: usize,
        free: usize,
        limit_bytes: usize,
        slot_bytes: usize,
    ) -> usize {
        let available = (resident_bytes + free).saturating_sub(expert_headroom());
        (available.min(limit_bytes) / slot_bytes).max(1)
    }

    fn budget_for(&self, slot_bytes: usize) -> usize {
        #[cfg(feature = "recipe-prefill")]
        if slot_bytes == RANK_SLOT_BYTES {
            return self
                .prefill_limit_bytes
                .unwrap_or(self.limit_bytes)
                .min(self.limit_bytes);
        }
        let _ = slot_bytes;
        self.limit_bytes
    }

    fn capacity(&mut self, slot_bytes: usize) -> Result<usize> {
        let mut free = 0;
        let t = crate::runtime::phase::start();
        cuda(unsafe { ds_moe_cache_bytes(self.device, &mut free) })?;
        crate::runtime::phase::add(crate::runtime::phase::CAP_FREE, t);
        let t = crate::runtime::phase::start();
        let before = free;
        // Prompt rank shards do not reclaim pooled transient buffers: the cache
        // then grows into that memory, the pool re-allocates next layer, and
        // the following check frees it again (one device sync per layer).
        // Shortfalls evict a shard instead. Decode keeps the reclaim.
        // `DS4_FULL_RECLAIM=0`: full (decode) slots do not reclaim pooled
        // transients either. At long context the cache sits at its headroom,
        // so each layer's check freed the pool and the next layer's attention
        // re-allocated it (~0.7 ms of cudaFree/cudaMalloc/cudaMemGetInfo per
        // layer at 6 x 400k); a shortfall now evicts a slot instead.
        #[cfg(feature = "recipe-prefill")]
        let reclaim = if slot_bytes == RANK_SLOT_BYTES { rank_reclaim() } else { full_reclaim() };
        #[cfg(not(feature = "recipe-prefill"))]
        let reclaim = true;
        if reclaim {
            free = reclaim_rank_headroom(self.device, self.idle_pool.as_ref(), free, slot_bytes)?;
        }
        if free != before {
            crate::runtime::phase::count(crate::runtime::phase::CAP_RECLAIMED);
        }
        crate::runtime::phase::add(crate::runtime::phase::CAP_RECLAIM, t);
        let t = crate::runtime::phase::start();
        // Leave room for scratch, dense projections and the CUDA context. If
        // another allocation consumes the reserve, later groups shrink again.
        let capacity = Self::available_slots(
            self.resident_bytes,
            free,
            self.budget_for(slot_bytes),
            slot_bytes,
        );
        while self.resident_bytes > capacity * slot_bytes && self.has_evictable() {
            let Ok((slot, _)) = self.evict_slot(u64::MAX) else {
                break;
            };
            unsafe { ds_slot_free(self.device, slot as *mut c_void) };
        }
        crate::runtime::phase::add(crate::runtime::phase::CAP_EVICT, t);
        Ok(capacity)
    }

    fn can_reuse_capacity(&self, layer: Layer, routes: &[Route]) -> bool {
        // Even in the most expensive split (8) and with one job per row, this
        // group needs no new device allocation. External VRAM consumers cannot
        // change that. A miss or larger scratch request uses a fresh query.
        let max_rows = routes.len().min(MAX_GROUP_ROWS);
        let row_bytes = (8 * HIDDEN + 2 * INTER) * size_of::<f32>()
            + HIDDEN * size_of::<half::f16>()
            + size_of::<Job>()
            + size_of::<RoutedRow>();
        self.cached_capacity
            && self.scratch_bytes >= max_rows * row_bytes
            && routes
                .chunk_by(|a, b| a.expert == b.expert)
                .all(|group| self.slots.contains_key(&layer.full(group[0].expert)))
    }

    /// Device storage for the resident decode descriptors, grown on demand.
    /// Pooled buffers are not safe here: the expert kernels read the
    /// descriptors on this device's null stream while other streams on the
    /// same device may already be handed recycled pool memory. Growth is rare
    /// (the decode batch widens) and drains both devices before freeing.
    fn desc_storage(&mut self, bytes: usize, peer: i32) -> Result<*mut c_void> {
        if self.desc_bytes < bytes {
            if !self.desc.is_null() {
                for dev in [self.device, peer] {
                    cuda(unsafe { cudaSetDevice(dev) })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                }
                cuda(unsafe { cudaSetDevice(self.device) })?;
                unsafe { ds_free(self.device, self.desc) };
                self.desc = ptr::null_mut();
                self.desc_bytes = 0;
            }
            let mut raw: *mut f32 = ptr::null_mut();
            let device = self.device;
            self.allocation("decode-descriptors", bytes, self.clock, || unsafe {
                ds_alloc_f32(device, &mut raw, bytes.div_ceil(4))
            })?;
            self.desc = raw as *mut c_void;
            self.desc_bytes = bytes;
        }
        Ok(self.desc)
    }

    /// Whether any slot may still be evicted (the pinned hot set never is).
    /// Start copying a CPU-served cold expert into a slot on the promotion
    /// stream (evicting like a miss upload). No-op if resident or in flight.
    fn promote(&mut self, key: Key, capacity: usize, group_start: u64) -> Result<()> {
        self.promote_after(key, capacity, group_start, ptr::null_mut())
    }

    /// `promote` with the copy ordered after `before` (prefetch: an event
    /// recorded before this layer's attention) instead of all queued work.
    fn promote_after(&mut self, key: Key, capacity: usize, group_start: u64, before: *mut c_void) -> Result<()> {
        if self.slots.contains_key(&key)
            || self.promoting.len() >= promote_limit()
            || self.promoting.iter().any(|p| p.0 == key)
        {
            return Ok(());
        }
        let Some(&src) = cold_experts().get(&key) else {
            return Ok(());
        };
        let mut reuse = None;
        while self.resident_bytes + SLOT_BYTES > capacity * SLOT_BYTES && self.has_evictable() {
            let Ok((old, bytes)) = self.evict_slot(group_start) else {
                break;
            };
            if bytes == SLOT_BYTES && reuse.is_none() && !crate::runtime::async_transients() {
                reuse = Some(old);
            } else {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
        }
        if self.resident_bytes + SLOT_BYTES > capacity * SLOT_BYTES {
            if let Some(old) = reuse {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
            return Ok(());
        }
        let slot = if let Some(slot) = reuse {
            slot as *mut c_void
        } else {
            self.allocate_slot("promotion-slot", SLOT_BYTES, group_start)?
        };
        let pending = PendingSlot {
            device: self.device,
            ptr: slot,
        };
        let mut done = ptr::null_mut();
        cuda(unsafe {
            if before.is_null() {
                ds_promote_copy(slot, src as *const c_void, SLOT_BYTES, &mut self.promote_stream, &mut done)
            } else {
                ds_promote_copy_after(slot, src as *const c_void, SLOT_BYTES, &mut self.promote_stream, &mut done, before)
            }
        })?;
        self.resident_bytes += SLOT_BYTES;
        self.uploads += 1;
        crate::runtime::decode_arena::note_expert_fill();
        self.promoting.push((key, pending.commit(), done as usize));
        Ok(())
    }

    /// A routed expert still being copied: order this device's stream after
    /// the copy (no host wait) and insert its slot.
    fn land_wait(&mut self, key: Key) -> Result<bool> {
        let Some(i) = self.promoting.iter().position(|p| p.0 == key) else {
            return Ok(false);
        };
        let (_, _, done) = self.promoting[i];
        cuda(unsafe { ds_stream_wait_event(done as *mut c_void) })?;
        self.land(i, Self::mirror_slot)?;
        Ok(true)
    }

    /// Insert the promoted experts whose copies have landed.
    fn land_promoted(&mut self) -> Result<()> {
        if self.promoting.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.promoting.len() {
            let (_, _, done) = self.promoting[i];
            let status = unsafe { ds_promote_done(done as *mut c_void) };
            ensure!(status >= 0, "promotion copy failed ({})", -status);
            if status == 0 {
                i += 1;
                continue;
            }
            self.land(i, Self::mirror_slot)?;
        }
        Ok(())
    }

    fn land(
        &mut self,
        index: usize,
        mirror: impl FnOnce(&mut Self, Key, usize) -> Result<()>,
    ) -> Result<()> {
        let (key, slot, done) = self.promoting[index];
        self.clock += 1;
        self.publish_slot(key, slot, self.clock, mirror)?;
        self.promoting.swap_remove(index);
        unsafe { ds_event_free(done as *mut c_void) };
        Ok(())
    }

    fn publish_slot(
        &mut self,
        key: Key,
        slot: usize,
        stamp: u64,
        mirror: impl FnOnce(&mut Self, Key, usize) -> Result<()>,
    ) -> Result<()> {
        mirror(self, key, slot)?;
        self.record_access(key, None, stamp);
        self.slots.insert(key, (slot, stamp));
        Ok(())
    }

    fn has_evictable(&self) -> bool {
        self.slots.len() > self.pinned.len()
    }

    /// Mirror a full-slot insert or removal into the device slot table.
    fn mirror_slot(&mut self, key: Key, slot: usize) -> Result<()> {
        if key.2 != SlotFormat::Full || !gpu_slot_table() {
            return Ok(());
        }
        if self.slot_table.is_null() {
            let mut table = ptr::null_mut();
            if slot == 0 {
                return Ok(());
            }
            let device = self.device;
            // First publication may already have group-owned slots. Only
            // reclaim idle allocations here, without evicting any slot.
            self.allocation("slot-table", EXPERT_KEYS * size_of::<u64>(), 0, || unsafe {
                ds_slot_table_alloc(device, EXPERT_KEYS as i32, &mut table)
            })?;
            self.slot_table = table;
        }
        self.table_update(frequency_index(key) as i32, slot as u64)
    }

    fn table_update(&mut self, index: i32, value: u64) -> Result<()> {
        if self.table_batch {
            self.table_pending.push((index, value));
            return Ok(());
        }
        cuda(unsafe { ds_slot_table_set(self.slot_table, index, value) })
    }

    /// Start queueing slot-table updates (`DS4_SLOT_TABLE_BATCH=1`). Every
    /// call must be paired with `end_table_batch` before anything reads the
    /// device table (the descriptor builders, `verify_slot_table`).
    fn begin_table_batch(&mut self) {
        debug_assert!(self.table_pending.is_empty());
        self.table_batch = slot_table_batch();
    }

    /// Launch the queued updates in order (one launch per 30) on the current
    /// device's stream, the stream the single updates used; stop queueing.
    ///
    /// Unlike the immediate path (which mirrors before touching the host map,
    /// so a failed launch leaves both unchanged), the queued updates belong to
    /// host-map changes and slot frees that already happened. A table left
    /// behind could hand a descriptor builder a freed slot (the Xid 31
    /// pattern), so a failed launch is retried once and a second failure is
    /// fatal, like a failed allocator retirement.
    fn end_table_batch(&mut self) -> Result<()> {
        self.table_batch = false;
        if self.table_pending.is_empty() {
            return Ok(());
        }
        let (index, value): (Vec<i32>, Vec<u64>) = self.table_pending.drain(..).unzip();
        let n: i32 = index.len().try_into()?;
        let mut status = table_set_many(self.slot_table, &index, &value, n);
        if status != 0 {
            // Launch errors are not sticky: clear this one and retry (all
            // updates again; reapplying the ones that landed is idempotent).
            if unsafe { cudaPeekAtLastError() } == status {
                unsafe { cudaGetLastError() };
            }
            eprintln!(
                "slot table batch: launch of {n} updates on device {} failed ({status}), retrying",
                self.device
            );
            status = table_set_many(self.slot_table, &index, &value, n);
        }
        if status != 0 {
            table_divergence_fatal(&format!(
                "slot table batch: {n} updates on device {} failed twice ({status}); the device table no longer matches the expert cache",
                self.device
            ));
        }
        Ok(())
    }

    /// `DS4_SLOT_TABLE_VERIFY=1`: compare the device table with the host map.
    pub(crate) fn verify_slot_table(&self) -> Result<()> {
        if self.slot_table.is_null() {
            return Ok(());
        }
        let (resident, mismatched) = self.slot_table_mismatches()?;
        eprintln!(
            "slot table verify: device {} {resident} full slots, {mismatched} mismatched entries",
            self.device
        );
        Ok(())
    }

    /// (resident full slots, device table entries that differ from the host map).
    fn slot_table_mismatches(&self) -> Result<(usize, usize)> {
        let mut host = vec![0u64; EXPERT_KEYS];
        cuda(unsafe {
            ds_slot_table_read(
                self.device,
                self.slot_table,
                EXPERT_KEYS as i32,
                host.as_mut_ptr(),
            )
        })?;
        let mut expected = vec![0u64; EXPERT_KEYS];
        for (key, (slot, _)) in &self.slots {
            if key.2 == SlotFormat::Full {
                expected[frequency_index(*key)] = *slot as u64;
            }
        }
        let mismatched = host.iter().zip(&expected).filter(|(a, b)| a != b).count();
        let resident = expected.iter().filter(|v| **v != 0).count();
        Ok((resident, mismatched))
    }

    fn touch(&mut self, key: Key, stamp: u64) -> Option<usize> {
        let (slot, age) = *self.slots.get(&key)?;
        self.record_access(key, Some(age), stamp);
        self.slots.insert(key, (slot, stamp));
        Some(slot)
    }

    fn record_access(&mut self, key: Key, old_age: Option<u64>, stamp: u64) {
        let (old, new) = if let Some(frequencies) = &mut self.frequencies {
            let counter = &mut frequencies[frequency_index(key)];
            let old = *counter;
            *counter = old.saturating_add(1);
            (old, *counter)
        } else {
            (0, 0)
        };
        if let Some(age) = old_age {
            self.eviction_order.remove(&(old, age, key));
        }
        // Decode and both prefill shards share the expert's request history.
        #[cfg(feature = "recipe-prefill")]
        if old != new {
            for format in [SlotFormat::Full, SlotFormat::Rank(0), SlotFormat::Rank(1)] {
                let sibling = Key(key.0, key.1, format);
                if sibling != key && !self.pinned.contains(&sibling) {
                    if let Some(&(_, age)) = self.slots.get(&sibling) {
                        self.eviction_order.remove(&(old, age, sibling));
                        self.eviction_order.insert((new, age, sibling));
                    }
                }
            }
        }
        // Pinned slots never leave: keeping them out of the order spares every
        // eviction a scan (and a SipHash per entry) past ~5k pinned experts,
        // ~8 % of the host thread at 6 x 400k.
        if !self.pinned.contains(&key) {
            self.eviction_order.insert((new, stamp, key));
        }
    }

    fn acquire(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
    ) -> Result<usize> {
        self.acquire_for_group(weights, key, capacity, group_start, false)
    }

    fn acquire_for_group(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
        stage_prompt_weights: bool,
    ) -> Result<usize> {
        // Cold experts of the static plan: wide prompt groups read them from
        // pinned host memory over PCIe instead of uploading them into a slot.
        if key.2 == SlotFormat::Full && stage_prompt_weights && cold_prompt() {
            if let Some(&pinned) = cold_experts().get(&key) {
                crate::runtime::phase::count(crate::runtime::phase::COLD_HITS);
                return Ok(pinned);
            }
        }
        self.clock += 1;
        let stamp = self.clock;
        self.decoding = key.2 == SlotFormat::Full;
        if let Some(slot) = self.touch(key, stamp) {
            return Ok(slot);
        }
        let pending = self.upload_slot(weights, key, capacity, group_start, stage_prompt_weights)?;
        self.publish_slot(key, pending.ptr as usize, stamp, Self::mirror_slot)?;
        self.resident_bytes += key.2.bytes();
        if key.2 != SlotFormat::Full {
            self.rank_bytes += key.2.bytes();
        } else {
            crate::runtime::decode_arena::note_expert_fill();
        }
        self.uploads += 1;
        Ok(pending.commit())
    }

    // Preloading and routed misses upload the same validated checkpoint bytes.
    fn upload_slot(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
        stage_prompt_weights: bool,
    ) -> Result<PendingSlot> {
        // Check all sizes before passing mmap pointers over FFI.
        let parts = checkpoint_parts(weights, key)?;
        let slot_bytes = key.2.bytes();
        let mut reuse = None;
        let t = crate::runtime::phase::start();
        crate::runtime::phase::count(crate::runtime::phase::UPLOAD_COUNT);
        while self.resident_bytes + slot_bytes > capacity * slot_bytes && self.has_evictable() {
            let Ok((old, bytes)) = self.evict_slot(group_start) else {
                break;
            };
            if bytes == slot_bytes && reuse.is_none() && !crate::runtime::async_transients() {
                reuse = Some(old);
            } else {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
        }
        crate::runtime::phase::add(crate::runtime::phase::UPLOAD_EVICT, t);
        let t = crate::runtime::phase::start();
        let slot = if let Some(slot) = reuse {
            slot as *mut c_void
        } else {
            self.allocate_slot("expert-slot", slot_bytes, group_start)?
        };
        let pending = PendingSlot {
            device: self.device,
            ptr: slot,
        };
        crate::runtime::phase::add(crate::runtime::phase::UPLOAD_MALLOC, t);
        // Wide prompt groups: pull the expert's pages into the page cache with
        // parallel preads first, so the upload does not read NVMe serially.
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && stage_prompt_weights && full_pread() {
            tp2::warm_expert(weights, &parts);
        }
        let status = match key.2 {
            #[cfg(feature = "recipe-prefill")]
            SlotFormat::Rank(rank) => unsafe {
                if tp2::build_shard(self, key, slot)? {
                    tp2::verify_shard(weights, key, slot, self.device)?;
                    0
                } else if self.stage_rank_weights && tp2::parallel_stage() {
                    tp2::warm_expert(weights, &parts);
                    tp2::staged_rank_parallel(
                        &mut self.upload_workspace,
                        slot,
                        slot_bytes,
                        &parts,
                        rank,
                    )
                } else if self.stage_rank_weights {
                    tp2::warm_expert(weights, &parts);
                    tp2::ds_recipe_staged_rank(
                        &mut self.upload_workspace,
                        slot,
                        slot_bytes,
                        parts.as_ptr(),
                        rank.into(),
                    )
                } else {
                    tp2::ds_recipe_upload_rank(slot, slot_bytes, parts.as_ptr(), rank.into())
                }
            },
            SlotFormat::Full if cold_upload_pinned() && cold_experts().contains_key(&key) => unsafe {
                let src = cold_experts()[&key] as *const c_void;
                ds_moe_copy_h2d_async(slot, src, slot_bytes)
            },
            SlotFormat::Full if stage_prompt_weights && stage_full() => unsafe {
                let mut slab = ptr::null_mut();
                let t = crate::runtime::phase::start();
                let status = ds_moe_stage_full_begin(&mut self.full_uploads, &mut slab);
                crate::runtime::phase::add(crate::runtime::phase::STAGE_WAIT, t);
                if status != 0 {
                    status
                } else {
                    let t = crate::runtime::phase::start();
                    let (slab_addr, parts_addr) = (slab as usize, parts.map(|p| p as usize));
                    (0..8i32).into_par_iter().for_each(|piece| {
                        let parts = parts_addr.map(|p| p as *const c_void);
                        ds_moe_stage_full_fill(slab_addr as *mut u8, parts.as_ptr(), piece, 8);
                    });
                    crate::runtime::phase::add(crate::runtime::phase::STAGE_FILL, t);
                    let t = crate::runtime::phase::start();
                    let status = ds_moe_stage_full_commit(self.full_uploads, slot);
                    crate::runtime::phase::add(crate::runtime::phase::STAGE_COMMIT, t);
                    status
                }
            },
            SlotFormat::Full => unsafe {
                ds_moe_upload_parts(slot, parts.as_ptr(), self.packed_upload.into())
            },
        };
        cuda(status).with_context(|| format!("uploading expert slot on device {} ({slot_bytes} bytes)", self.device))?;
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && matches!(key.0, Layer::Backbone(_)) {
            // The synchronous upload above has finished reading the pages.
            tp2::release_host_pages(weights, &parts);
        }
        Ok(pending)
    }
}

impl Drop for DeviceCache {
    fn drop(&mut self) {
        unsafe { ds_moe_graph_release(self.scratch as *mut c_void) };
        #[cfg(feature = "recipe-prefill")]
        unsafe {
            tp2::ds_recipe_free_uploads(self.device, self.upload_workspace);
            tp2::ds_shard_builder_destroy(self.shard_builder);
        }
        if !self.promote_stream.is_null() {
            unsafe { ds_promote_stream_destroy(self.device, self.promote_stream) };
        }
        for (_, slot, done) in self.promoting.drain(..) {
            unsafe {
                ds_event_free(done as *mut c_void);
                ds_slot_free(self.device, slot as *mut c_void);
            }
        }
        unsafe { ds_slot_table_free(self.device, self.slot_table) };
        unsafe { ds_moe_free_full_uploads(self.device, self.full_uploads) };
        unsafe { ds_cold_stream_destroy(self.cold_stream) };
        if !self.desc.is_null() {
            unsafe { ds_free(self.device, self.desc) };
        }

        #[cfg(feature = "recipe-prefill")]
        self.rank_workspace.free(self.device);
        unsafe { ds_moe_peer_free(self.peer_link) };
        unsafe { ds_moe_router_free(self.device, self.router.host, self.router.ready) };
        for &(slot, _) in self.slots.values() {
            unsafe { ds_slot_free(self.device, slot as *mut c_void) };
        }
        unsafe { ds_moe_free(self.device, self.scratch as *mut c_void) };
    }
}

fn checkpoint_parts(weights: &Weights, Key(layer, expert, _): Key) -> Result<[*const c_void; 9]> {
    let mut parts = [ptr::null(); 9];
    let base = layer.base();
    let (codebook, multiplier) = match layer {
        Layer::Backbone(_) => ("mul1", 0x83dc_d12du32),
        Layer::Draft(_) => ("mcg", 0xcbac_1fedu32),
    };
    for (p, (name, k, n)) in [
        ("w1", HIDDEN, INTER),
        ("w3", HIDDEN, INTER),
        ("w2", INTER, HIDDEN),
    ]
    .into_iter()
    .enumerate()
    {
        let key = format!("{base}.experts.{expert}.{name}");
        let mul = weights.tensor(&format!("{key}.{codebook}"))?;
        ensure!(
            mul.dtype == "I32" && mul.data == multiplier.to_le_bytes(),
            "{key}: expected {codebook} multiplier"
        );
        let expected_tiles = [k / 16, n / 16, 48];
        for (suffix, dtype, shape, slot, bytes) in [
            (
                "trellis",
                "I16",
                expected_tiles.as_slice(),
                p,
                k * n * 3 / 8,
            ),
            ("suh", "F16", [k].as_slice(), 3 + p * 2, 2 * k),
            ("svh", "F16", [n].as_slice(), 4 + p * 2, 2 * n),
        ] {
            let t = weights.tensor(&format!("{key}.{suffix}"))?;
            ensure!(
                t.shape == shape && t.dtype == dtype && t.data.len() == bytes,
                "{key}.{suffix}: unexpected layout"
            );
            parts[slot] = t.data.as_ptr().cast();
        }
    }
    Ok(parts)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Route {
    expert: usize,
    token: usize,
    rank: usize,
    weight: f32,
}

// The upper 16 bits bound each finite logit between two adjacent BF16
// values. log1p(exp(-abs(x))) is at most ln(2) and at most exp(-abs(x)).
// Deliberately loose upper bounds let most experts skip both transcendental
// operations. Candidates that can still win use the original scalar formula.
fn router_upper_scores() -> &'static [f32] {
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|prefix| {
                let start = f32::from_bits(u32::from(prefix) << 16);
                let end = f32::from_bits((u32::from(prefix) << 16) | 65535);
                if !start.is_finite() || !end.is_finite() {
                    return f32::INFINITY;
                }
                let near = start.abs().min(end.abs());
                let tail = if near >= 8.0 {
                    0.001
                } else if near >= 4.0 {
                    0.02
                } else if near >= 2.0 {
                    0.14
                } else if near >= 1.0 {
                    0.37
                } else {
                    0.70
                };
                (start.max(end).max(0.0) + tail).sqrt().next_up()
            })
            .collect()
    })
}

fn routes<const E: usize, const K: usize>(
    logits: &[f32],
    bias: &[f32],
    batch: usize,
    parallel: bool,
) -> Result<Vec<Route>> {
    let prune = parallel
        && batch >= 128
        && std::env::var_os("DS4_PREFILL_ROUTER_BOUNDS").is_some_and(|v| v == "1");
    route_rows::<E, K>(logits, bias, batch, parallel, prune)
}

fn route_rows<const E: usize, const K: usize>(
    logits: &[f32],
    bias: &[f32],
    batch: usize,
    parallel: bool,
    prune: bool,
) -> Result<Vec<Route>> {
    let bounds = prune.then(router_upper_scores);
    ensure!(
        logits.len() == batch * E && bias.len() == E,
        "router shape mismatch"
    );
    let mut output = vec![Route::default(); batch * K];
    let assign = |(token, (scores, dest)): (usize, (&[f32; E], &mut [Route; K]))| {
        let mut top = [(f32::NEG_INFINITY, 0.0, 0); K];
        for (expert, &logit) in scores.iter().enumerate() {
            if let Some(table) = bounds {
                let upper = table[(logit.to_bits() >> 16) as usize];
                if upper + bias[expert] <= top[K - 1].0 {
                    continue;
                }
            }
            let score = (logit.max(0.0) + (-logit.abs()).exp().ln_1p()).sqrt();
            let corrected = score + bias[expert];
            if corrected > top[K - 1].0 {
                let mut i = K - 1;
                while i != 0 && corrected > top[i - 1].0 {
                    top[i] = top[i - 1];
                    i -= 1;
                }
                top[i] = (corrected, score, expert);
            }
        }
        let norm = top.iter().map(|t| t.1).sum::<f32>() + 1e-20;
        for (route, (_, score, expert)) in dest.iter_mut().zip(top) {
            *route = Route {
                expert,
                token,
                rank: 0,
                weight: 1.5 * score / norm,
            };
        }
    };
    let scores = logits.as_chunks::<E>().0;
    let dest = output.as_chunks_mut::<K>().0;
    if parallel && batch >= 32 {
        scores
            .par_iter()
            .zip(dest.par_iter_mut())
            .enumerate()
            .with_min_len(8)
            .for_each(assign);
    } else {
        scores
            .iter()
            .zip(dest.iter_mut())
            .enumerate()
            .for_each(assign);
    }
    Ok(order_routes::<E>(output, batch))
}

/// `DS4_GPU_ROUTER=1`: prompt chunks of 128+ rows score and select experts on
/// the GPU and read back only the compact routes (per token K experts and
/// weights) instead of every logit. Scores use CUDA libm, so weights can
/// differ from the CPU path in the last bits.
fn gpu_router() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_ROUTER").as_deref() == Ok("1"))
}

/// `DS4_RESERVE_LOG=1`: log every expert-cache eviction made to reserve VRAM
/// for a transient allocation (diagnostic).
fn reserve_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RESERVE_LOG").as_deref() == Ok("1"))
}

/// `DS4_FULL_PREAD=1`: before a full-slot upload in a wide prompt group, read
/// the expert's non-resident pages with parallel 2 MiB preads
/// (`tp2::warm_expert`, as the rank shards do). Measured flat on tails after
/// decode, so off by default.
#[cfg(feature = "recipe-prefill")]
fn full_pread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_FULL_PREAD").as_deref() == Ok("1"))
}

/// `DS4_STAGE_FULL=1`: full-slot uploads of wide prompt batches go through a
/// pinned double buffer filled by eight rayon tasks and one async DMA instead
/// of a synchronous pageable `cudaMemcpy` per expert. Measured flat (the
/// uploads are not the tail's limiter), so off by default.
fn stage_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_STAGE_FULL").as_deref() == Ok("1"))
}

/// `DS4_PROMPT_THREADS` (default 1): run the two devices' full-slot prompt
/// placements (acquires and launches) on separate host threads.
fn prompt_threads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_PROMPT_THREADS").as_deref() != Ok("0"))
}

/// `DS4_WIDE_STAGE` (default 1): stage wide prompt batches (>128 rows) of
/// backbone layers through the peer's compact buffers instead of direct peer
/// reads and writes (the direct path faulted on the full-slot prompt tails).
fn wide_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_WIDE_STAGE").as_deref() != Ok("0"))
}

/// `DS4_FULL_TAIL_ROWS` (default 8192): prompts with fewer new tokens run
/// their expert layers on full-format slots (see `set_prompt_full_path`).
/// 0 disables the full-slot prompt path.
fn full_tail_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("DS4_FULL_TAIL_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192)
    })
}

/// `DS4_GPU_SLOT_TABLE=1`: keep a device-resident mirror of the full-slot pointers.
fn table_set_many(table: *mut c_void, index: &[i32], value: &[u64], n: i32) -> i32 {
    #[cfg(test)]
    if let Some(status) = fake_table::launch(index, value) {
        return status;
    }
    unsafe { ds_slot_table_set_many(table, index.as_ptr(), value.as_ptr(), n) }
}

/// Terminate the worker (release trace dumped). Tests panic instead.
fn table_divergence_fatal(what: &str) -> ! {
    #[cfg(test)]
    panic!("{what}");
    #[cfg(not(test))]
    {
        let what = std::ffi::CString::new(what).unwrap_or_default();
        unsafe { ds_fatal_exit(what.as_ptr()) };
        std::process::abort()
    }
}

/// Test double for `ds_slot_table_set_many`: while enabled, launches are
/// logged on this thread and the next `fail` launches return an error.
#[cfg(test)]
mod fake_table {
    use std::cell::{Cell, RefCell};
    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static FAIL: Cell<usize> = const { Cell::new(0) };
        static LOG: RefCell<Vec<Vec<(i32, u64)>>> = const { RefCell::new(Vec::new()) };
    }
    pub(super) struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ON.with(|c| c.set(false));
        }
    }
    pub(super) fn enable(fail: usize) -> Guard {
        ON.with(|c| c.set(true));
        FAIL.with(|c| c.set(fail));
        LOG.with(|l| l.borrow_mut().clear());
        Guard
    }
    pub(super) fn launch(index: &[i32], value: &[u64]) -> Option<i32> {
        if !ON.with(Cell::get) {
            return None;
        }
        if FAIL.with(|f| {
            let n = f.get();
            f.set(n.saturating_sub(1));
            n > 0
        }) {
            return Some(719);
        }
        LOG.with(|l| l.borrow_mut().push(index.iter().copied().zip(value.iter().copied()).collect()));
        Some(0)
    }
    pub(super) fn launches() -> Vec<Vec<(i32, u64)>> {
        LOG.with(|l| l.borrow().clone())
    }
}

/// `DS4_SLOT_TABLE_BATCH=1`: a resident decode layer's slot-table updates
/// (evictions and uploads during `capacity()` and the acquires) are queued
/// and launched as one kernel before the descriptor build, instead of one
/// `slot_table_set` launch each. The table the builders read is identical.
fn slot_table_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_SLOT_TABLE_BATCH").as_deref() == Ok("1"))
}

fn gpu_slot_table() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_SLOT_TABLE").as_deref() == Ok("1"))
}

pub(crate) fn slot_table_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_SLOT_TABLE_VERIFY").as_deref() == Ok("1"))
}

/// `DS4_GPU_DISPATCH=1`: decode layers route, group and build their expert
/// descriptors on the GPU; the host reads back only the compact routes (for
/// LFU and misses) instead of every logit, and does no top-k or descriptor work.
pub(crate) fn gpu_dispatch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_DISPATCH").as_deref() == Ok("1"))
}

/// `DS4_GPU_DISPATCH_SYNC=1`: synchronize both devices after each stage of the
/// resident dispatch and name the stage whose work faulted (diagnostic).
fn dispatch_sync(rt: &Runtime, stage: &str) -> Result<()> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS4_GPU_DISPATCH_SYNC").as_deref() == Ok("1")) {
        return Ok(());
    }
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = rt.debug_sync_force(stage);
    if n < 80 {
        eprintln!(
            "dispatch-sync {}: {stage}",
            if result.is_ok() { "ok" } else { "FAULT" }
        );
    }
    result
}

/// `DS4_MOE_STATS=1`: accumulate one pass's routing and upload counts and
/// print them after the last layer.
fn report_pass(
    rt: &mut Runtime,
    layer: Layer,
    batch: usize,
    routes: &[Route],
    uploads: usize,
    queries: usize,
) {
    let m = &mut rt.moe_cache.metrics;
    if matches!(layer, Layer::Backbone(0) | Layer::Draft(0)) {
        *m = Metrics::default();
    }
    m.routes += routes.len();
    m.unique += routes.chunk_by(|a, b| a.expert == b.expert).count();
    m.uploads += uploads;
    m.capacity_queries += queries;
    if matches!(layer, Layer::Backbone(39) | Layer::Draft(2)) {
        let kind = match layer {
            Layer::Backbone(_) if rt.verification => "verify",
            Layer::Backbone(_) => "target",
            Layer::Draft(_) => "draft",
        };
        let census = |device: i32| {
            rt.moe_cache.devices.get(&device).map_or((0, 0, 0), |c| {
                let full = c.slots.keys().filter(|k| k.2 == SlotFormat::Full).count();
                // Resident drafter slots: their misses compete with the target's.
                let draft = c
                    .slots
                    .keys()
                    .filter(|k| k.2 == SlotFormat::Full && matches!(k.0, Layer::Draft(_)))
                    .count();
                (full, c.slots.len() - full, draft)
            })
        };
        let (full, shards, draft) = census(rt.device);
        let (peer_full, peer_shards, peer_draft) = census(rt.peer_device());
        let m = &rt.moe_cache.metrics;
        eprintln!("moe pass={kind} rows={batch} routes={} unique_layer_experts={} expert_uploads={} expert_h2d_bytes={} capacity_queries={} full_slots={full} rank_slots={shards} peer_full_slots={peer_full} peer_rank_slots={peer_shards} draft_slots={draft} peer_draft_slots={peer_draft}",
                  m.routes, m.unique, m.uploads, m.uploads * SLOT_BYTES, m.capacity_queries);
    }
}

/// `DS4_EXPERT_STATS=<path>`: per (layer, expert) routing counts, split into
/// decode and prompt rows, written as JSON every 60 s. Input for a static
/// expert placement plan (`docs/static-expert-placement.md`).
mod expert_stats {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    const LAYERS: usize = 40;
    const E: usize = super::EXPERTS;
    static COUNTS: [AtomicU32; 2 * LAYERS * E] = [const { AtomicU32::new(0) }; 2 * LAYERS * E];
    static LAST_DUMP: AtomicU64 = AtomicU64::new(0);
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    pub(super) fn path() -> Option<&'static str> {
        PATH.get_or_init(|| {
            std::env::var("DS4_EXPERT_STATS")
                .ok()
                .filter(|p| !p.is_empty())
        })
        .as_deref()
    }
    pub(super) fn record(layer: usize, experts: impl Iterator<Item = usize>, prompt: bool) {
        let Some(path) = path() else { return };
        if layer >= LAYERS {
            return;
        }
        let base = (usize::from(prompt) * LAYERS + layer) * E;
        for e in experts {
            if e < E {
                COUNTS[base + e].fetch_add(1, Relaxed);
            }
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let last = LAST_DUMP.load(Relaxed);
        if now.saturating_sub(last) >= 60
            && LAST_DUMP
                .compare_exchange(last, now, Relaxed, Relaxed)
                .is_ok()
        {
            dump(path);
        }
    }
    fn dump(path: &str) {
        let mut out = String::from("{\"layers\":40,\"experts\":384,\"decode\":[");
        for kind in 0..2 {
            if kind == 1 {
                out.push_str("],\"prompt\":[");
            }
            for l in 0..LAYERS {
                if l > 0 {
                    out.push(',');
                }
                out.push('[');
                for e in 0..E {
                    if e > 0 {
                        out.push(',');
                    }
                    out.push_str(
                        &COUNTS[(kind * LAYERS + l) * E + e]
                            .load(Relaxed)
                            .to_string(),
                    );
                }
                out.push(']');
            }
        }
        out.push_str("]}\n");
        let tmp = format!("{path}.tmp");
        if std::fs::write(&tmp, out).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

/// Static cold-expert plan (`docs/static-expert-placement.md`): the experts
/// listed in `DS4_COLD_PLAN` (JSON `{"cold": {"<layer>": [expert ids]}}`) are
/// copied once at startup into pinned, portable host memory in the full-slot
/// layout. `DS4_COLD_PROMPT=1` lets wide prompt groups run them from there.
static COLD: std::sync::OnceLock<HashMap<Key, usize>> = std::sync::OnceLock::new();

fn cold_experts() -> &'static HashMap<Key, usize> {
    COLD.get_or_init(HashMap::new)
}

/// `DS4_PEER_REDUCE` (default 1): on the full-slot prompt path the peer sums
/// its expert outputs per token before the collect (batch x H floats cross
/// instead of rows x H). Deterministic; the K-way sum order differs from the
/// serial finish, so outputs are not bit-identical to the unreduced path.
fn peer_reduce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_PEER_REDUCE").as_deref() != Ok("0"))
}

/// `DS4_COLD_CTAS` (default 0 = no cap): CTA cap for the cold experts' S8B
/// GEMMs on the side stream.
fn cold_ctas() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_COLD_CTAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// `DS4_COLD_RING` (default 256): VRAM staging slots per device for cold
/// experts (256 × 13.3 MB = 3.3 GiB).
fn cold_ring() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_COLD_RING")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &i32| n > 0)
            .unwrap_or(256)
    })
}

/// `DS4_HOT_PIN=1`: load every expert that is not in the cold plan into its
/// device's full slots at startup and pin it there (even experts on the
/// layer owner, odd on the peer, as the expert-parallel split routes them).
pub(crate) fn load_hot_set(rt: &mut Runtime) -> Result<()> {
    // 1 = load and pin; 2 = load only (diagnostic: the LFU may evict them).
    let mode = std::env::var("DS4_HOT_PIN").ok();
    let pin = match mode.as_deref() {
        Some("1") => true,
        Some("2") => false,
        _ => return Ok(()),
    };
    // `DS4_HOT_VERIFY=N`: re-upload every Nth loaded expert and compare bytes.
    let verify_stride = std::env::var("DS4_HOT_VERIFY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let (mut verified, mut mismatched) = (0usize, 0usize);
    ensure!(
        !cold_experts().is_empty(),
        "DS4_HOT_PIN needs DS4_COLD_PLAN"
    );
    let started = std::time::Instant::now();
    let weights = rt.weights.clone();
    let devices = rt.devices;
    let mut loaded = 0usize;
    for layer in 0..40 {
        let owner = if layer < 20 { devices[0] } else { devices[1] };
        let peer = if owner == devices[0] {
            devices[1]
        } else {
            devices[0]
        };
        for expert in 0..EXPERTS {
            let key = Key(Layer::Backbone(layer), expert, SlotFormat::Full);
            if cold_experts().contains_key(&key) {
                continue;
            }
            let device = if on_primary(expert) { owner } else { peer };
            cuda(unsafe { cudaSetDevice(device) })?;
            let cache = rt.moe_cache.device(device)?;
            if cache.slots.contains_key(&key) {
                cache.pinned.insert(key);
                continue;
            }
            let parts = checkpoint_parts(&weights, key)?;
            #[cfg(feature = "recipe-prefill")]
            tp2::warm_expert(&weights, &parts);
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            let slot = cache.acquire(&weights, key, capacity, group_start)?;
            if pin {
                cache.pinned.insert(key);
            }
            #[cfg(feature = "recipe-prefill")]
            if verify_stride > 0 && loaded % verify_stride == 0 {
                let bad = tp2::verify_full(&weights, key, slot, device)?;
                verified += 1;
                if bad != 0 {
                    mismatched += 1;
                    eprintln!("hot verify: layer {layer} expert {expert} device {device}: {bad} bytes differ");
                }
            }
            // The upload above is synchronous; these pages are never read again.
            #[cfg(feature = "recipe-prefill")]
            tp2::drop_host_pages(&weights, &parts);
            loaded += 1;
        }
    }
    // `DS4_PIN_DRAFTS=1`: also pin the drafter's experts (3 stages x 128,
    // 5 GiB) on both devices; otherwise the LFU remainder holds them as before.
    // `DS4_PIN_DRAFTS=owner`: pin each drafter expert only where the draft
    // layers compute it: all 384 on layer 39's device; with
    // `DS4_EXPERT_PARALLEL_DRAFT=1` the owner's share there and the rest on
    // the peer (`primary_has`); both devices in full with `DS4_HOMES=2`.
    // Residency only: the arithmetic is unchanged.
    // Entries: (device, Some(on_primary share) or None for every expert).
    let draft_devices: Vec<(i32, Option<bool>)> =
        match std::env::var("DS4_PIN_DRAFTS").as_deref() {
            Ok("1") => devices.iter().map(|&d| (d, None)).collect(),
            Ok("owner") if crate::runtime::Runtime::homes() == 2 => {
                devices.iter().map(|&d| (d, None)).collect()
            }
            Ok("owner") => {
                let current = rt.device;
                rt.layer(39)?;
                let owner = rt.device;
                let peer = rt.peer_device();
                rt.device = current;
                let cache = rt.moe_cache.device(owner)?;
                if cache.parallel && cache.parallel_draft {
                    vec![(owner, Some(true)), (peer, Some(false))]
                } else {
                    vec![(owner, None)]
                }
            }
            _ => Vec::new(),
        };
    for &(device, share) in &draft_devices {
        cuda(unsafe { cudaSetDevice(device) })?;
        for stage in 0..3 {
            for expert in (0..DRAFT_EXPERTS).filter(|&e| share.is_none_or(|p| on_primary(e) == p)) {
                let key = Key(Layer::Draft(stage), expert, SlotFormat::Full);
                let cache = rt.moe_cache.device(device)?;
                if cache.slots.contains_key(&key) {
                    cache.pinned.insert(key);
                    continue;
                }
                let parts = checkpoint_parts(&weights, key)?;
                let capacity = cache.capacity(SLOT_BYTES)?;
                let group_start = cache.clock;
                cache.acquire(&weights, key, capacity, group_start)?;
                cache.pinned.insert(key);
                #[cfg(feature = "recipe-prefill")]
                tp2::drop_host_pages(&weights, &parts);
                loaded += 1;
            }
        }
    }
    cuda(unsafe { cudaSetDevice(rt.device) })?;
    let mut per_device = Vec::new();
    for &d in &devices {
        let c = rt.moe_cache.device(d)?;
        per_device.push(format!(
            "device {d}: {} pinned ({:.1} GiB)",
            c.pinned.len(),
            (c.pinned.len() * SLOT_BYTES) as f64 / (1u64 << 30) as f64
        ));
    }
    for &device in devices.iter() {
        let cache = rt.moe_cache.device(device)?;
        let pinned = std::mem::take(&mut cache.pinned);
        cache.eviction_order.retain(|(_, _, k)| !pinned.contains(k));
        cache.pinned = pinned;
    }
    eprintln!(
        "hot set: {loaded} experts loaded{} in {:.0} s; {}",
        if pin { " and pinned" } else { " (not pinned)" },
        started.elapsed().as_secs_f64(),
        per_device.join(", ")
    );
    if verify_stride > 0 {
        eprintln!("hot verify: {verified} slots checked, {mismatched} mismatched");
    }
    Ok(())
}

/// `DS4_WHOLE_GROUPS` (default 1): one S8B group per device per layer on the
/// static layout (0 restores the 256-row groups; diagnostic).
fn whole_groups() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_WHOLE_GROUPS").as_deref() != Ok("0"))
}

/// `DS4_COLD_UPLOAD_PINNED` (default 1): cold-expert slot uploads copy from the
/// pinned plan copies instead of the checkpoint mapping (0 = diagnostic).
fn cold_upload_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_COLD_UPLOAD_PINNED").as_deref() != Ok("0"))
}

/// `DS4_GPU_ROUTER_FULL=1`: use the GPU router on the full-slot prompt path too
/// (default off: its read-back sat on the critical path of short tails).
fn gpu_router_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_ROUTER_FULL").as_deref() == Ok("1"))
}

/// `DS4_GPU_PROMPT_DESC=1`: build the prompt descriptors on the GPUs (static
/// layout, GPU router, peer reduce); the host reads back only counts and the
/// cold rows, so a layer's expert kernels launch without the route read-back
/// and the host sort/hash/upload per layer.
fn gpu_prompt_desc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_PROMPT_DESC").as_deref() == Ok("1"))
}

/// The static layout's prompt layer with device-built descriptors. `packed`
/// holds the GPU router's (expert bits, weight) pairs on the primary.
#[allow(clippy::too_many_arguments)]
fn forward_prompt_device<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    base: &str,
    x: &Dev,
    batch: usize,
    packed: &Dev,
    x_half: Option<&Dev>,
    work: PeerWork,
    weighted: &mut Dev,
    peer_id: i32,
) -> Result<Dev> {
    let primary_id = rt.device;
    let link = work.0;
    let layer_base = frequency_index(Key(layer, 0, SlotFormat::Full));
    let div = device_div();
    let table = |rt: &mut Runtime, dev: i32| -> Result<*const c_void> {
        let t = rt.moe_cache.device(dev)?.slot_table;
        ensure!(
            !t.is_null(),
            "prompt descriptors: slot table missing on device {dev}"
        );
        Ok(unsafe { (t as *const u64).add(layer_base) } as *const c_void)
    };
    let primary_table = table(rt, primary_id)?;
    let peer_table = table(rt, peer_id)?;
    // 1. Routes to the peer (its null stream, after the primary's ready event),
    //    then both builders; the counts read-backs start right after.
    let mut peer_packed: *mut f32 = ptr::null_mut();
    rt.moe_cache.device(peer_id)?.prepare_peer(
        link,
        PeerStorage::Routes,
        ptr::null(),
        batch * K * 2,
        0,
    )?;
    cuda(unsafe { ds_moe_peer_routes(link, packed.as_ptr(), batch * K * 2, &mut peer_packed) })?;
    // Upper bounds: every route could land on one device. Rows and jobs beyond
    // the real counts are dummies (weight 0, sink row), so the hot groups are
    // launched right away and the host never waits for this layer's routing
    // before the expert kernels are queued.
    let max_rows = batch * K;
    let max_jobs = 384 + max_rows / 128;
    let sink = max_rows as i32;
    ensure!(
        weighted.len() >= (max_rows + 1) * HIDDEN,
        "device prompt path needs the sink row in `weighted`"
    );
    for dev in [primary_id, peer_id] {
        cuda(unsafe { cudaSetDevice(dev) })?;
        let cache = rt.moe_cache.device(dev)?;
        #[cfg(feature = "recipe-prefill")]
        cache.ensure_scratch(
            unsafe { ds_recipe_scratch_bytes(max_jobs as i32, max_rows as i32, false) },
            cache.clock,
        )?;
        cache.prepare_storage("prompt-descriptors", |bytes| unsafe {
            ds_prompt_desc_prepare(dev, batch as i32, bytes)
        })?;
    }
    cuda(unsafe { cudaSetDevice(primary_id) })?;
    // 2. Stage the activation to the peer (upper-bound size: rows + sink + the
    //    per-token sums) and mark the compact buffer for the transfer-stream
    //    collect.
    let half = x_half.map_or(ptr::null(), |x| x.as_ptr().cast());
    rt.moe_cache.device(peer_id)?.prepare_peer(
        link,
        PeerStorage::Staging,
        half,
        if half.is_null() { x.len() } else { x.len() * 2 },
        max_rows + 1 + batch,
    )?;
    let mut buffers = PeerBuffers {
        x: ptr::null_mut(),
        output: ptr::null_mut(),
        half: x_half.is_some(),
    };
    if let Some(xh) = x_half {
        let mut staged_x: *mut c_void = ptr::null_mut();
        cuda(unsafe {
            ds_moe_peer_stage_bytes(
                link,
                xh.as_ptr().cast(),
                x.len() * 2,
                max_rows + 1 + batch,
                &mut staged_x,
                &mut buffers.output,
            )
        })?;
        buffers.x = staged_x.cast();
    } else {
        cuda(unsafe {
            ds_moe_peer_stage(
                link,
                x.as_ptr(),
                x.len(),
                max_rows + 1 + batch,
                &mut buffers.x,
                &mut buffers.output,
            )
        })?;
    }
    // Peer-collect destination: pooled, never in the decode arena.
    let mut compact = rt.pooled_buffer(batch * HIDDEN)?;
    cuda(unsafe { ds_moe_peer_mark_compact(link) })?;
    // All potentially evicting allocation work is complete. Take the slot
    // snapshots immediately before the kernels that consume their pointers.
    let (mut pdesc, mut rdesc) = (PromptDescOut::default(), PromptDescOut::default());
    cuda(unsafe {
        ds_prompt_desc_build(
            primary_id,
            packed.as_ptr(),
            batch as i32,
            primary_table,
            0,
            div,
            0,
            max_rows as i32,
            max_jobs as i32,
            sink,
            &mut pdesc,
        )
    })?;
    cuda(unsafe {
        ds_prompt_desc_build(
            peer_id,
            peer_packed,
            batch as i32,
            peer_table,
            1,
            div,
            1,
            max_rows as i32,
            max_jobs as i32,
            sink,
            &mut rdesc,
        )
    })?;
    cuda(unsafe { cudaSetDevice(primary_id) })?;
    // 5. Hot groups from the device descriptors.
    let (px, pxh): (*const c_void, i32) = match x_half {
        Some(xh) => (xh.as_ptr().cast(), 1),
        None => (x.as_ptr().cast(), 0),
    };
    {
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_recipe_group_dev(
                &mut scratch,
                &mut cache.scratch_bytes,
                pdesc.jobs,
                max_jobs as i32,
                pdesc.rows,
                max_rows as i32,
                px,
                pxh,
                weighted.as_mut_ptr(),
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    {
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_recipe_group_dev(
                &mut scratch,
                &mut cache.scratch_bytes,
                rdesc.jobs,
                max_jobs as i32,
                rdesc.rows,
                max_rows as i32,
                buffers.x.cast_const().cast(),
                i32::from(buffers.half),
                buffers.output,
            )
        };
        cache.scratch = scratch as usize;
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
    }
    // 4. Shared expert on the primary (queued behind its hot group).
    let t = crate::runtime::phase::start();
    let mut shared_out = shared(rt, base, x, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
    // 5. Counts and cold rows: the hot kernels are already running.
    let t = crate::runtime::phase::start();
    let (mut pc, mut rc) = ([0i32; 16], [0i32; 16]);
    cuda(unsafe { ds_prompt_desc_counts(primary_id, pc.as_mut_ptr()) })?;
    cuda(unsafe { ds_prompt_desc_counts(peer_id, rc.as_mut_ptr()) })?;
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    let remote_rows = rc[5] as usize;
    // 6. Cold rows (host RAM experts) through each device's ring.
    let weights = rt.weights.clone();
    for (dev, counts, out, cx, cxh, cout) in [
        (primary_id, &pc, &pdesc, px, pxh, weighted.as_mut_ptr()),
        (
            peer_id,
            &rc,
            &rdesc,
            buffers.x.cast_const().cast::<c_void>(),
            i32::from(buffers.half),
            buffers.output,
        ),
    ] {
        let n = counts[2] as usize;
        if n == 0 {
            continue;
        }
        let mut cold = vec![ColdRow::default(); n];
        cuda(unsafe { ds_prompt_desc_cold(dev, n as i32, cold.as_mut_ptr().cast()) })?;
        let _ = out;
        cuda(unsafe { cudaSetDevice(dev) })?;
        let result = launch_cold_rows(
            rt.moe_cache.device(dev)?,
            &weights,
            layer,
            &cold,
            cx,
            cxh,
            cout,
        );
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        result?;
    }
    // 7. Peer reduce on the peer, then the collect into the primary's slots.
    if remote_rows > 0 {
        let peer_sum = unsafe { buffers.output.add((max_rows + 1) * HIDDEN) };
        cuda(unsafe {
            ds_moe_peer_reduce_dev(
                link,
                buffers.output,
                peer_sum,
                batch as i32,
                rdesc.offsets,
                rdesc.ids,
            )
        })?;
        work.finish()?;
        cuda(unsafe {
            ds_moe_peer_collect_reduced_dev(
                link,
                peer_sum,
                batch as i32,
                compact.as_mut_ptr(),
                rdesc.slot,
                rdesc.zero,
                rc[4],
                weighted.as_mut_ptr(),
            )
        })?;
    } else {
        work.finish()?;
    }
    cuda(unsafe {
        ds_moe_finish(
            weighted.as_ptr(),
            shared_out.as_mut_ptr(),
            shared_out.len(),
            K as i32,
        )
    })?;
    drop(compact);
    Ok(shared_out)
}

/// Run device-built cold rows (expert-major, token-ascending, outputs already
/// assigned) the way `run_group` runs its cold experts: pinned plan copies go
/// through the ring on the side stream; anything else is uploaded and run as
/// a small host-descriptor group.
fn launch_cold_rows(
    device: &mut DeviceCache,
    weights: &Weights,
    layer: Layer,
    cold: &[ColdRow],
    x: *const c_void,
    x_half: i32,
    out: *mut f32,
) -> Result<()> {
    let group_start = device.clock;
    let mut capacity = None;
    let mut ring: Vec<(usize, Vec<Job>, Vec<RoutedRow>)> = Vec::new();
    let (mut jobs, mut rows): (Vec<Job>, Vec<RoutedRow>) = (Vec::new(), Vec::new());
    let mut begin = 0;
    while begin < cold.len() {
        let expert = cold[begin].expert as usize;
        let count = cold[begin..].partition_point(|r| r.expert as usize == expert);
        let key = layer.full(expert);
        let pinned = cold_experts().get(&key).copied();
        let slot = match pinned {
            Some(p) => p,
            None => {
                let cap = match capacity {
                    Some(c) => c,
                    None => {
                        let c = device.capacity(SLOT_BYTES)?;
                        capacity = Some(c);
                        c
                    }
                };
                device.acquire_for_group(weights, key, cap, group_start, true)?
            }
        };
        let (jobs_out, rows_out) = if pinned.is_some() {
            ring.push((slot, Vec::new(), Vec::new()));
            let last = ring.last_mut().unwrap();
            (&mut last.1, &mut last.2)
        } else {
            (&mut jobs, &mut rows)
        };
        let first = rows_out.len();
        for start in (0..count).step_by(128) {
            jobs_out.push(Job {
                expert: slot,
                begin: (first + start) as i32,
                count: (count - start).min(128) as i32,
            });
        }
        for r in &cold[begin..begin + count] {
            rows_out.push(RoutedRow {
                expert: slot,
                token: r.token,
                output: r.output,
                weight: half::f16::from_f32(r.weight).to_f32(),
            });
        }
        begin += count;
    }
    if !ring.is_empty() {
        device.ensure_cold_stream(group_start)?;
        for batch in ring.chunks(cold_ring() as usize) {
            let pinned: Vec<*const c_void> =
                batch.iter().map(|(p, _, _)| *p as *const c_void).collect();
            let mut slots: Vec<*mut c_void> = vec![ptr::null_mut(); batch.len()];
            cuda(unsafe {
                ds_cold_stage(
                    device.cold_stream,
                    pinned.as_ptr(),
                    batch.len() as i32,
                    slots.as_mut_ptr(),
                )
            })?;
            let mut bjobs = Vec::new();
            let mut brows = Vec::new();
            for ((_, ejobs, erows), slot) in batch.iter().zip(&slots) {
                let base = brows.len() as i32;
                let slot = *slot as usize;
                bjobs.extend(ejobs.iter().map(|j| Job {
                    expert: slot,
                    begin: j.begin + base,
                    count: j.count,
                }));
                brows.extend(erows.iter().map(|r| RoutedRow { expert: slot, ..*r }));
            }
            #[cfg(feature = "recipe-prefill")]
            device.prepare_cold_scratch(bjobs.len(), brows.len(), group_start)?;
            cuda(unsafe {
                ds_recipe_group_cold(
                    device.cold_stream,
                    bjobs.as_ptr(),
                    bjobs.len() as i32,
                    brows.as_ptr(),
                    brows.len() as i32,
                    x,
                    x_half,
                    out,
                    cold_ctas(),
                    batch.len() as i32,
                )
            })?;
        }
    }
    if !jobs.is_empty() {
        #[cfg(feature = "recipe-prefill")]
        device.ensure_scratch(
            unsafe { ds_recipe_scratch_bytes(jobs.len() as i32, rows.len() as i32, false) },
            group_start,
        )?;
        // Experts outside the plan and not resident: uploaded above, run as
        // one S8B group with host descriptors on the null stream.
        let mut scratch = device.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_dev(
                &mut scratch,
                &mut device.scratch_bytes,
                jobs.as_ptr(),
                jobs.len() as i32,
                rows.as_ptr(),
                rows.len() as i32,
                x as *const f32,
                out,
                0,
                8,
                device.inline_metadata.into(),
                3,
                0,
                x_half,
            )
        };
        device.scratch = scratch as usize;
        cuda(status)?;
    }
    Ok(())
}

/// `DS4_HALF_STAGE=1`: stage S8B prompt activations to the peer as half.
fn half_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_HALF_STAGE").as_deref() == Ok("1"))
}

/// `DS4_PROMPT_GROUPS` (default 1): slices per device per layer on the static
/// layout (1 = one whole-layer group).
fn prompt_groups() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_PROMPT_GROUPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (1..=64).contains(&n))
            .unwrap_or(1)
    })
}

/// `DS4_OWNER_DIV` (default 2): the layer owner runs the experts with
/// `expert % div == 0`, the peer the rest. 2 is the even/odd split; a larger
/// divisor moves expert work to the peer, which otherwise idles while the
/// owner alone runs attention tails, router, shared expert and residuals
/// (profile: peer idle 20 % of a prompt chunk while the owner computes). The
/// pinned hot set follows the same rule, so VRAM stays balanced across the
/// two owner halves (layers 0–19 / 20–39).
fn owner_div() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_OWNER_DIV")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| (2..=16).contains(&n))
            .unwrap_or(2)
    })
}
fn on_primary(expert: usize) -> bool {
    if owner_invert() {
        expert % owner_div() != 0
    } else {
        expert % owner_div() == 0
    }
}
/// `DS4_OWNER_INVERT=1`: the owner keeps the experts with `expert % div != 0`
/// (div 3 = two thirds on the owner), the peer the rest; hot pin, prompt and
/// decode partitions and the device builders all follow it.
fn owner_invert() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_OWNER_INVERT").as_deref() == Ok("1"))
}
/// The divisor passed to device code: negative encodes the inverted rule.
fn device_div() -> i32 {
    if owner_invert() {
        -(owner_div() as i32)
    } else {
        owner_div() as i32
    }
}
/// Does the primary (current) device compute this expert? The pinned hot set
/// gives the even experts to the layer's stage owner; when a session home runs
/// a layer of the other stage the roles swap (odd on the primary, even on the
/// peer). Draft layers are not pinned and keep the plain rule.
fn primary_has(rt: &Runtime, layer: Layer, expert: usize) -> bool {
    match layer {
        Layer::Backbone(l) => on_primary(expert) != rt.swapped_roles(l),
        Layer::Draft(_) => on_primary(expert),
    }
}
/// Device-side parity codes for the primary and the peer (0 = even experts,
/// 1 = odd), following `primary_has`.
fn parities(rt: &Runtime, layer: Layer) -> (i32, i32) {
    let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
    if swapped {
        (1, 0)
    } else {
        (0, 1)
    }
}

fn cold_prompt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_COLD_PROMPT").as_deref() == Ok("1"))
}

/// Load the cold plan into pinned host memory (one allocation per layer).
pub(crate) fn load_cold_plan(weights: &Weights, path: &str) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let plan: serde_json::Value = serde_json::from_str(&text).context("parsing the cold plan")?;
    let cold = plan
        .get("cold")
        .and_then(|c| c.as_object())
        .context("cold plan: missing \"cold\" object")?;
    let started = std::time::Instant::now();
    let mut table = HashMap::new();
    let mut total = 0usize;
    for (layer_text, ids) in cold {
        let layer: usize = layer_text.parse().context("cold plan: layer key")?;
        let ids: Vec<usize> = ids
            .as_array()
            .context("cold plan: expert list")?
            .iter()
            .filter_map(|v| v.as_u64().map(|v| v as usize))
            .filter(|&e| e < EXPERTS)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let mut base = ptr::null_mut();
        cuda(unsafe { ds_cold_alloc(ids.len() * SLOT_BYTES, &mut base) })
            .with_context(|| format!("pinning {} cold experts of layer {layer}", ids.len()))?;
        let keys: Vec<Key> = ids
            .iter()
            .map(|&e| Key(Layer::Backbone(layer), e, SlotFormat::Full))
            .collect();
        let parts: Vec<[usize; 9]> = keys
            .iter()
            .map(|&k| checkpoint_parts(weights, k).map(|p| p.map(|q| q as usize)))
            .collect::<Result<_>>()?;
        let base_addr = base as usize;
        parts.par_iter().enumerate().for_each(|(i, p)| {
            let parts = p.map(|q| q as *const c_void);
            unsafe {
                ds_moe_stage_full_fill(
                    (base_addr + i * SLOT_BYTES) as *mut u8,
                    parts.as_ptr(),
                    0,
                    1,
                );
            }
        });
        #[cfg(feature = "recipe-prefill")]
        for p in &parts {
            tp2::drop_host_pages(weights, &p.map(|q| q as *const c_void));
        }
        for (i, &k) in keys.iter().enumerate() {
            table.insert(k, base_addr + i * SLOT_BYTES);
        }
        total += ids.len();
    }
    eprintln!(
        "cold plan: {total} experts ({:.1} GiB) pinned in {:.0} s from {path}",
        (total * SLOT_BYTES) as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    COLD.set(table)
        .map_err(|_| anyhow::anyhow!("cold plan loaded twice"))?;
    Ok(())
}

/// `DS4_CPU_EXPERTS=1`: decode routes whose expert has no VRAM slot but a
/// pinned cold-plan copy run on a CPU pool (the recipe's expert runtime,
/// `DS4_CPU_EXPERTS_LIB`, dlopened) instead of being uploaded. Set by
/// `init_cpu_experts` once the runtime is up.
static CPU_EXPERTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// `DS4_CPU_PROMOTE`: cold-expert copies in flight per device while the CPU
/// serves them (0 = never promote; default 4).
fn promote_limit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_CPU_PROMOTE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
    })
}

/// Tokens per CPU job when the CPU expert runtime is up (0 = off).
fn cpu_experts_max_t() -> usize {
    CPU_EXPERTS.get().copied().unwrap_or(0)
}

fn parse_cpus(text: &str) -> Result<Vec<i32>> {
    let mut cpus = Vec::new();
    for part in text.split(',').filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            cpus.extend(a.trim().parse::<i32>()?..=b.trim().parse::<i32>()?);
        } else {
            cpus.push(part.trim().parse()?);
        }
    }
    Ok(cpus)
}

/// Start the CPU expert runtime and register every backbone layer's cold
/// experts (pointers into the pinned full-slot copies).
pub(crate) fn init_cpu_experts() -> Result<()> {
    if std::env::var("DS4_CPU_EXPERTS").as_deref() != Ok("1") {
        return Ok(());
    }
    let lib = std::env::var("DS4_CPU_EXPERTS_LIB")
        .unwrap_or_else(|_| "/cpuexp/libcpuexp_rt.so".into());
    let cpus = parse_cpus(
        &std::env::var("DS4_CPU_EXPERTS_CPUS").unwrap_or_else(|_| "0-4,6-10,12-16,18-22".into()),
    )?;
    let max_t: i32 = std::env::var("DS4_CPU_EXPERTS_MAX_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let prec: i32 = std::env::var("DS4_CPU_EXPERTS_PREC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let path = std::ffi::CString::new(lib.clone())?;
    let status =
        unsafe { ds_cpuexp_init(path.as_ptr(), cpus.as_ptr(), cpus.len() as i32, max_t, prec) };
    ensure!(status == 0, "cpu experts: init failed ({status}) from {lib}");
    let cold = cold_experts();
    const T: usize = HIDDEN * INTER * 3 / 8;
    let mut layers = 0;
    let mut experts = 0;
    for layer in 0..64 {
        let mut table = vec![ptr::null::<c_void>(); EXPERTS * 9];
        let mut any = false;
        for e in 0..EXPERTS {
            let Some(&base) = cold.get(&Key(Layer::Backbone(layer), e, SlotFormat::Full)) else {
                continue;
            };
            any = true;
            // Full-slot layout: w1, w2, w3 trellis, then w1.suh (H), w1.svh (I),
            // w2.suh (I), w2.svh (H), w3.suh (H), w3.svh (I).
            let o = [
                0,
                2 * T,
                T,
                3 * T,
                3 * T + 2 * HIDDEN,
                3 * T + 2 * HIDDEN + 2 * INTER + 2 * INTER + 2 * HIDDEN,
                3 * T + 4 * HIDDEN + 4 * INTER + 2 * HIDDEN,
                3 * T + 2 * HIDDEN + 2 * INTER,
                3 * T + 2 * HIDDEN + 4 * INTER,
            ];
            for (i, off) in o.into_iter().enumerate() {
                table[e * 9 + i] = (base + off) as *const c_void;
            }
        }
        if !any {
            continue;
        }
        let n = unsafe { ds_cpuexp_register(layer as i32, EXPERTS as i32, table.as_ptr()) };
        ensure!(n > 0, "cpu experts: registering layer {layer} failed ({n})");
        layers += 1;
        experts += n as usize;
    }
    eprintln!(
        "cpu experts: runtime up on {} cpus, prec {prec}, max T {max_t}; {experts} experts in {layers} layers",
        cpus.len()
    );
    CPU_EXPERTS
        .set(max_t as usize)
        .map_err(|_| anyhow::anyhow!("cpu experts initialised twice"))?;
    Ok(())
}

/// Log the CPU expert runtime counters (jobs, rescues, rows, experts, busy,
/// max, errors, degraded) at most every 30 s.
fn cpu_experts_report() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now < last + 30 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut s = [0u64; 8];
    if unsafe { ds_cpuexp_stats(s.as_mut_ptr(), 8) } == 0 {
        eprintln!(
            "cpu experts: jobs {} rescues {} rows {} experts {} mean {:.0} us max {:.0} us errors {} degraded {}",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4] as f64 / s[0].max(1) as f64 / 1e3,
            s[5] as f64 / 1e3,
            s[6],
            s[7]
        );
    }
}

/// Byte layout of one device's resident decode descriptors.
struct DescLayout {
    packed: usize,
    jobs: usize,
    rows: usize,
    counts: usize,
    dest: usize,
    total: usize,
}
impl DescLayout {
    fn new(batch: usize, k: usize) -> Self {
        let align = |n: usize| n.div_ceil(16) * 16;
        let max_rows = batch * k;
        let packed = 0;
        let jobs = packed + align(batch * k * 2 * size_of::<f32>());
        let rows = jobs + align(max_rows * size_of::<Job>());
        let counts = rows + align(max_rows * size_of::<RoutedRow>());
        let dest = counts + 64;
        let total = dest + align(max_rows * size_of::<i32>());
        Self {
            packed,
            jobs,
            rows,
            counts,
            dest,
            total,
        }
    }
    fn dest_ptr(&self, base: *mut c_void) -> *mut i32 {
        unsafe { base.add(self.dest) as *mut i32 }
    }
    fn pointers(&self, base: *mut c_void) -> (*mut c_void, *mut c_void, *mut i32) {
        unsafe {
            (
                base.add(self.jobs),
                base.add(self.rows),
                base.add(self.counts) as *mut i32,
            )
        }
    }
}

/// Decode FFN with device-built descriptors. Returns `Ok(None)` when this
/// layer must take the host path (no slot table yet, too many experts for the
/// slot capacity, or an unsupported mode).
#[allow(clippy::too_many_arguments)]
fn forward_resident<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    base: &str,
    x: &Dev,
    batch: usize,
    logits: &Dev,
    weighted: &mut Dev,
    peer_id: i32,
    parallel: bool,
) -> Result<Option<Dev>> {
    let primary_id = rt.device;
    let skip = |why: &str| {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
            eprintln!(
                "resident skip: {why} (batch {batch}, verification {})",
                rt.verification
            );
        }
        Ok(None)
    };
    {
        let cache = rt.moe_cache.device(primary_id)?;
        if cache.slot_table.is_null() {
            return skip("primary slot table null");
        }
        if !cache.fused {
            return skip("not fused");
        }
        if cache.cuda_graph {
            return skip("cuda graph decode");
        }
        if parallel && !cache.staged {
            return skip("peer not staged");
        }
        if parallel && rt.moe_cache.device(peer_id)?.slot_table.is_null() {
            return skip("peer slot table null");
        }
    }
    // Decode always verifies several rows or routes fewer than 32 jobs: the
    // host rule gives 8 splits. Keep the host path for anything else.
    if !rt.verification && batch > 1 {
        return skip("plain decode batch > 1");
    }
    dispatch_sync(rt, "resident: entry")?;
    let splits = 8;
    let fused = {
        let cache = rt.moe_cache.device(primary_id)?;
        1 + i32::from(cache.packed_decode)
    };
    let layer_base = frequency_index(Key(layer, 0, SlotFormat::Full));
    let max_rows = batch * K;
    let max_jobs = max_rows;
    // 1. Router and top-k on the GPU; start the compact read-back.
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
    // Descriptors live in persistent per-device storage:
    // [packed routes][jobs][rows][counts].
    let layout = DescLayout::new(batch, K);
    rt.moe_cache
        .device(primary_id)?
        .ensure_resident_scratch(max_rows)?;
    let primary_desc = rt
        .moe_cache
        .device(primary_id)?
        .desc_storage(layout.total, peer_id)?;
    let packed = unsafe { primary_desc.add(layout.packed) } as *mut f32;
    cuda(unsafe {
        ds_moe_route_topk(
            logits.as_ptr(),
            bias_dev,
            batch as i32,
            E as i32,
            K as i32,
            packed,
        )
    })?;
    dispatch_sync(rt, "resident: router top-k")?;
    rt.moe_cache
        .device(primary_id)?
        .router
        .start_ptr(packed, batch * K * 2)?;
    let t = crate::runtime::phase::start();
    let mut shared_out = shared(rt, base, x, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
    dispatch_sync(rt, "resident: shared expert")?;
    // 2. Peer link: ready after the router kernels; the peer copies the routes
    //    and the activation on its stream, then builds its descriptors.
    let peer_work = if parallel {
        Some(PeerWork::begin(rt.moe_cache.device(primary_id)?, peer_id)?)
    } else {
        None
    };
    let mut peer_desc = None;
    if let Some(work) = &peer_work {
        let mut peer_packed = ptr::null_mut();
        rt.moe_cache.device(peer_id)?.prepare_peer(
            work.0,
            PeerStorage::Routes,
            ptr::null(),
            batch * K * 2,
            0,
        )?;
        cuda(unsafe { ds_moe_peer_routes(work.0, packed, batch * K * 2, &mut peer_packed) })?;
        rt.moe_cache.device(peer_id)?.prepare_peer(
            work.0,
            PeerStorage::Staging,
            ptr::null(),
            x.len(),
            max_rows,
        )?;
        let mut buffers = PeerBuffers {
            x: ptr::null_mut(),
            output: ptr::null_mut(),
            half: false,
        };
        cuda(unsafe {
            ds_moe_peer_stage(
                work.0,
                x.as_ptr(),
                x.len(),
                max_rows,
                &mut buffers.x,
                &mut buffers.output,
            )
        })?;
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        rt.moe_cache
            .device(peer_id)?
            .ensure_resident_scratch(max_rows)?;
        let desc = rt
            .moe_cache
            .device(peer_id)?
            .desc_storage(layout.total, primary_id);
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        let desc = desc?;
        let (jobs, rows, counts) = layout.pointers(desc);
        let dest = layout.dest_ptr(desc);
        peer_desc = Some((peer_packed, buffers, jobs, rows, counts, dest));
        dispatch_sync(rt, "resident: peer routes and staging copies")?;
    }
    let (jobs, rows, counts) = layout.pointers(primary_desc);
    let primary_dest = layout.dest_ptr(primary_desc);
    let build = |rt: &mut Runtime,
                 device: i32,
                 packed_ptr: *const f32,
                 parity: i32,
                 staged: bool,
                 jobs: *mut c_void,
                 rows: *mut c_void,
                 counts: *mut i32,
                 skip_missing: i32,
                 dest: *mut i32|
     -> Result<()> {
        let table = rt.moe_cache.device(device)?.slot_table as *const u64;
        cuda(unsafe { cudaSetDevice(device) })?;
        let status = unsafe {
            ds_moe_build_decode(
                packed_ptr,
                batch as i32,
                E as i32,
                K as i32,
                table.add(layer_base) as *const c_void,
                parity,
                device_div(),
                staged.into(),
                16,
                jobs,
                rows,
                counts,
                max_jobs as i32,
                max_rows as i32,
                skip_missing,
                dest,
            )
        };
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)
    };
    // `DS4_RESIDENT_NOWAIT=1`: build both devices' descriptors on the GPUs,
    // launch the expert kernels, and only then look at the counts (mirrored
    // right after the builders): with the pinned hot set a layer rarely has a
    // missing expert, so the host no longer drains the GPU for the route
    // read-back and the acquire loop every layer. Misses are fixed up after
    // the kernels: the builder left those routes out, the host uploads the
    // experts and runs the few rows, then the collect and finish run.
    if (resident_nowait() || sync_free_layer(layer, batch))
        && !gpu_dispatch_verify()
        && expert_stats::path().is_none()
        && !rt.moe_cache.device(primary_id)?.metrics
    {
        return resident_nowait_layer::<E, K>(
            rt,
            layer,
            x,
            batch,
            packed,
            peer_work,
            peer_desc,
            (jobs, rows, counts, primary_dest),
            (max_jobs, max_rows, splits, fused),
            weighted,
            shared_out,
            peer_id,
            parallel,
            &build,
        );
    }
    let (primary_code, peer_code) = parities(rt, layer);
    let primary_parity = if parallel { primary_code } else { -1 };
    // 3. Host side: compact routes for LFU touches and misses; the builds
    //    follow the acquires so no descriptor can hold an evicted slot.
    let t = crate::runtime::phase::start();
    let wait_range = crate::runtime::phase::range(c"res_wait");
    let packed_host = rt
        .moe_cache
        .device(primary_id)?
        .router
        .scores(batch * K * 2)?
        .to_vec();
    drop(wait_range);
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    let acquire_range = crate::runtime::phase::range(c"res_acquire");
    let t = crate::runtime::phase::start();
    let routes = routes_from_gpu::<E, K>(&packed_host, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
    if let Layer::Backbone(index) = layer {
        expert_stats::record(index, routes.iter().map(|r| r.expert), false);
    }
    drop(rt.moe_cache.device(primary_id)?.retired_collect.take());
    let report = rt.moe_cache.device(primary_id)?.metrics;
    let uploads_before =
        rt.moe_cache.device(primary_id)?.uploads + rt.moe_cache.device(peer_id)?.uploads;
    let mut queries = 0;
    if prefetch() {
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        for r in &routes {
            let device = if !parallel || (on_primary(r.expert) != swapped) { primary_id } else { peer_id };
            let key = layer.full(r.expert);
            if rt.moe_cache.device(device)?.promoting.iter().any(|p| p.0 == key) {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_wait(key);
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
        for device in [primary_id, peer_id] {
            if parallel || device == primary_id {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_promoted();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
    }
    if lookahead_probe() {
        if let Layer::Backbone(index) = layer {
            let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
            let mut missing = Vec::new();
            for r in &routes {
                let device = if !parallel || (on_primary(r.expert) != swapped) { primary_id } else { peer_id };
                if !rt.moe_cache.device(device)?.slots.contains_key(&layer.full(r.expert)) {
                    missing.push(r.expert);
                }
            }
            missing.sort_unstable();
            missing.dedup();
            lookahead_report(index, &routes, &missing);
        }
    }
    // `DS4_CPU_EXPERTS`: routes whose expert has no slot on its device but a
    // pinned cold copy go to the CPU pool; the builders skip them (no slot).
    let cpu_slot = match layer {
        Layer::Backbone(index) if batch <= cpu_experts_max_t() => Some(index),
        _ => None,
    };
    let mut cpu_routes: Vec<&Route> = Vec::new();
    if cpu_slot.is_some() {
        // Recovery may evict slots. Prepare the publisher before taking
        // the residency snapshot that partitions CPU and GPU routes.
        let cache = rt.moe_cache.device(primary_id)?;
        cache.allocation("host-cpu-arrival", size_of::<u32>(), cache.clock, || unsafe {
            ds_cpuexp_prepare_host(primary_id)
        })?;
        for device in [primary_id, peer_id] {
            if parallel || device == primary_id {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_promoted();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
        let cold = cold_experts();
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        for r in &routes {
            let device = if !parallel || (on_primary(r.expert) != swapped) {
                primary_id
            } else {
                peer_id
            };
            let key = layer.full(r.expert);
            if !rt.moe_cache.device(device)?.slots.contains_key(&key) && cold.contains_key(&key) {
                cpu_routes.push(r);
            }
        }
    }
    let published = if let (Some(slot), false) = (cpu_slot, cpu_routes.is_empty()) {
        let mut ordered = cpu_routes.clone();
        ordered.sort_by_key(|r| (r.expert, r.token));
        let mut jobs = Vec::new();
        let mut tok = Vec::with_capacity(ordered.len());
        let mut w = Vec::with_capacity(ordered.len());
        for (i, r) in ordered.iter().enumerate() {
            if i == 0 || ordered[i - 1].expert != r.expert {
                jobs.extend([r.expert as i32, i as i32, 0]);
            }
            let n = jobs.len();
            jobs[n - 1] += 1;
            tok.push(r.token as i32);
            w.push(half::f16::from_f32(r.weight).to_f32());
        }
        cuda(unsafe {
            ds_cpuexp_submit(
                slot as i32,
                batch as i32,
                jobs.as_ptr(),
                (jobs.len() / 3) as i32,
                tok.as_ptr(),
                w.as_ptr(),
                tok.len() as i32,
                x.as_ptr(),
                primary_id,
            )
        })?;
        let job = published_cpu_job(primary_id, slot as i32);
        cpu_experts_report();
        Some(job)
    } else {
        None
    };
    // Promotions run after this layer's kernels are queued and may only evict
    // slots this layer did not touch (stamps up to these clocks).
    let promote_starts = (
        rt.moe_cache.device(primary_id)?.clock,
        if parallel { rt.moe_cache.device(peer_id)?.clock } else { 0 },
    );
    let (local, remote): (Vec<&Route>, Vec<&Route>) = routes
        .iter()
        .filter(|r| !cpu_routes.iter().any(|c| std::ptr::eq(*c, *r)))
        .partition(|r| !parallel || primary_has(rt, layer, r.expert));
    let skip_cold = i32::from(!cpu_routes.is_empty());
    for (device, part, parity, staged, jb, rw, ct) in [(
        primary_id,
        &local,
        primary_parity,
        false,
        jobs,
        rows,
        counts,
    )]
    .into_iter()
    .chain(
        peer_desc
            .as_ref()
            .map(|(_, _, pj, pr, pc, _)| (peer_id, &remote, peer_code, true, *pj, *pr, *pc)),
    ) {
        let unique: Vec<usize> = {
            let mut e: Vec<usize> = part.iter().map(|r| r.expert).collect();
            e.sort_unstable();
            e.dedup();
            e
        };
        if unique.is_empty() {
            continue;
        }
        cuda(unsafe { cudaSetDevice(device) })?;
        let weights = rt.weights.clone();
        let cache = rt.moe_cache.device(device)?;
        // `DS4_SLOT_TABLE_BATCH=1`: this device's table updates (capacity
        // evictions, miss evictions and uploads) go out as one launch below,
        // before the build reads the table, whatever the outcome.
        cache.begin_table_batch();
        let acquired = (|| -> Result<()> {
            // `DS4_LAZY_CAPACITY=1`: query free memory (and reclaim pooled
            // transients) only when an expert must be uploaded. At 6 x 400k the
            // per-layer query sat below the headroom every layer, freed the idle
            // transients and the next layer re-allocated them (cudaMemGetInfo,
            // cudaFree and cudaMalloc ~27 % of the host thread's time).
            let all_resident = lazy_capacity()
                && unique.iter().all(|&e| cache.slots.contains_key(&layer.full(e)));
            let capacity = if all_resident {
                usize::MAX
            } else {
                queries += 1;
                cache.capacity(SLOT_BYTES)?
            };
            if unique.len() > capacity {
                return Err(anyhow::anyhow!(
                    "resident dispatch: {} experts exceed slot capacity {capacity}",
                    unique.len()
                ));
            }
            let group_start = cache.clock;
            for &expert in &unique {
                cache.acquire(&weights, layer.full(expert), capacity, group_start)?;
            }
            Ok(())
        })();
        let flushed = cache.end_table_batch();
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        acquired?;
        flushed?;
        // Build after the acquires: every slot the descriptors reference is
        // resident and protected from eviction for this layer.
        let packed_ptr = if device == primary_id {
            packed as *const f32
        } else {
            peer_desc.as_ref().unwrap().0 as *const f32
        };
        build(
            rt,
            device,
            packed_ptr,
            parity,
            staged,
            jb,
            rw,
            ct,
            skip_cold,
            ptr::null_mut(),
        )?;
        dispatch_sync(rt, &format!("resident: build on device {device}"))?;
    }
    drop(acquire_range);
    if report {
        let uploads = rt.moe_cache.device(primary_id)?.uploads
            + rt.moe_cache.device(peer_id)?.uploads
            - uploads_before;
        report_pass(rt, layer, batch, &routes, uploads, queries);
    }
    // 4. Expert kernels over the device descriptors. A side without routes
    //    built nothing this layer: its persistent descriptors still describe
    //    the previous layer (or, right after a growth, nothing at all), so it
    //    must not launch. A freshly grown peer storage running garbage
    //    descriptors faulted (Xid 31) after a 7.3k-token prompt.
    let launch_range = crate::runtime::phase::range(c"res_launch");
    if !local.is_empty() {
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                jobs as *const c_void,
                max_jobs as i32,
                rows as *const c_void,
                max_rows as i32,
                x.as_ptr(),
                weighted.as_mut_ptr(),
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
        dispatch_sync(rt, "resident: primary expert kernels")?;
    }
    // No peer routes this layer: nothing was built for the peer, and the
    // link's drop still ends it.
    if let (Some(work), Some((_, buffers, pj, pr, _, _))) = (
        &peer_work,
        peer_desc.as_ref().filter(|_| !remote.is_empty()),
    ) {
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                *pj as *const c_void,
                max_jobs as i32,
                *pr as *const c_void,
                max_rows as i32,
                buffers.x,
                buffers.output,
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
        dispatch_sync(rt, "resident: peer expert kernels")?;
        let link = work.0;
        // Peer-collect destination (written by the peer's copy engine): pooled,
        // never in the decode arena.
        let mut compact = rt.pooled_buffer(remote.len().max(1) * HIDDEN)?;
        // Peer rows are numbered in expert-major, token-ascending order.
        let mut ordered: Vec<&Route> = remote.clone();
        ordered.sort_by_key(|r| (r.expert, r.token));
        let destinations: Vec<i32> = ordered
            .iter()
            .map(|r| (r.token * K + r.rank) as i32)
            .collect();
        peer_work.as_ref().unwrap();
        cuda(unsafe { ds_moe_peer_end(link) })?;
        if !remote.is_empty() {
            cuda(unsafe {
                ds_moe_peer_collect(
                    link,
                    buffers.output,
                    compact.as_mut_ptr(),
                    destinations.as_ptr(),
                    remote.len().try_into()?,
                    weighted.as_mut_ptr(),
                )
            })?;
        }
        rt.moe_cache.device(primary_id)?.retired_collect = Some(compact);
        dispatch_sync(rt, "resident: peer collect")?;
    }
    drop(launch_range);
    let _finish_range = crate::runtime::phase::range(c"res_finish");
    drop(peer_work);
    dispatch_sync(rt, "resident: peer end")?;
    if let Some(job) = published {
        let mut seen = vec![false; batch];
        let rows: Vec<i32> = cpu_routes
            .iter()
            .map(|r| {
                let first = !std::mem::replace(&mut seen[r.token], true);
                ((r.token * K + r.rank) as i32) | if first { i32::MIN } else { 0 }
            })
            .collect();
        cuda(unsafe {
            ds_cpuexp_combine(
                job.slot,
                rows.as_ptr(),
                rows.len() as i32,
                K as i32,
                weighted.as_mut_ptr(),
            )
        })?;
        job.complete();
        dispatch_sync(rt, "resident: cpu experts")?;
        if promote_limit() > 0 {
            let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
            for (device, group_start) in [(primary_id, promote_starts.0), (peer_id, promote_starts.1)] {
                if device == peer_id && !parallel {
                    continue;
                }
                let keys: Vec<Key> = {
                    let cache = rt.moe_cache.device(device)?;
                    let mut keys: Vec<Key> = cpu_routes
                        .iter()
                        .filter(|r| {
                            !parallel || (on_primary(r.expert) != swapped) == (device == primary_id)
                        })
                        .map(|r| layer.full(r.expert))
                        .filter(|k| !cache.promoting.iter().any(|p| p.0 == *k))
                        .collect();
                    keys.sort_unstable();
                    keys.dedup();
                    keys.truncate(promote_limit().saturating_sub(cache.promoting.len()));
                    keys
                };
                if keys.is_empty() {
                    continue;
                }
                cuda(unsafe { cudaSetDevice(device) })?;
                let result = (|| -> Result<()> {
                    let cache = rt.moe_cache.device(device)?;
                    let capacity = cache.capacity(SLOT_BYTES)?;
                    for key in keys {
                        cache.promote(key, capacity, group_start)?;
                    }
                    Ok(())
                })();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                result?;
            }
        }
    }
    cuda(unsafe {
        ds_moe_finish(
            weighted.as_ptr(),
            shared_out.as_mut_ptr(),
            shared_out.len(),
            K as i32,
        )
    })?;
    dispatch_sync(rt, "resident: finish")?;
    Ok(Some(shared_out))
}

/// `DS4_LAZY_CAPACITY=1`: decode layers whose experts are all resident skip
/// the expert cache's capacity query (see `forward_resident`).
fn lazy_capacity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_LAZY_CAPACITY").as_deref() == Ok("1"))
}

/// `DS4_SYNC_FREE=1` (needs `DS4_CPU_EXPERTS=1`): backbone decode layers
/// never read routes back. Routes without a slot on their device go to the
/// CPU pool, published and combined on the GPU; the peer's rows are collected
/// at the upper bound with the count read on the device. No LFU updates.
fn sync_free_layer(layer: Layer, batch: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_SYNC_FREE").as_deref() == Ok("1"))
        && matches!(layer, Layer::Backbone(_))
        && batch <= cpu_experts_max_t()
}

/// Sync-free decode: land finished promotions, then start promotions for the
/// cold experts the GPUs logged as CPU-served (`ds_cpuexp_misses`).
fn sync_free_promote(rt: &mut Runtime, primary: i32, peer: Option<i32>) -> Result<()> {
    let mut wanted: HashMap<i32, Vec<Key>> = HashMap::new();
    let mut buf = [0u32; 512];
    for logger in [Some(primary), peer].into_iter().flatten() {
        loop {
            let n = unsafe { ds_cpuexp_misses(logger, buf.as_mut_ptr(), buf.len() as i32) };
            for &v in &buf[..n.max(0) as usize] {
                let (slot, device, expert) = ((v >> 16) as usize, ((v >> 10) & 0x3f) as i32, (v & 0x3ff) as usize);
                let key = Key(Layer::Backbone(slot), expert, SlotFormat::Full);
                let list = wanted.entry(device).or_default();
                if !list.contains(&key) {
                    list.push(key);
                }
            }
            if (n as usize) < buf.len() {
                break;
            }
        }
    }
    for device in [Some(primary), peer].into_iter().flatten() {
        cuda(unsafe { cudaSetDevice(device) })?;
        let result = (|| -> Result<()> {
            let cache = rt.moe_cache.device(device)?;
            cache.land_promoted()?;
            let Some(keys) = wanted.get(&device) else {
                return Ok(());
            };
            let keys: Vec<Key> = keys
                .iter()
                .copied()
                .filter(|k| !cache.slots.contains_key(k) && !cache.promoting.iter().any(|p| p.0 == *k))
                .take(promote_limit().saturating_sub(cache.promoting.len()))
                .collect();
            if keys.is_empty() {
                return Ok(());
            }
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            for key in keys {
                cache.promote(key, capacity, group_start)?;
            }
            Ok(())
        })();
        cuda(unsafe { cudaSetDevice(primary) })?;
        result?;
    }
    Ok(())
}

/// `DS4_RESIDENT_NOWAIT=1`: decode layers launch their expert kernels from
/// device-built descriptors before the host has seen the routes (see
/// `forward_resident`).
fn resident_nowait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RESIDENT_NOWAIT").as_deref() == Ok("1"))
}

type BuildFn<'a> = dyn Fn(
        &mut Runtime,
        i32,
        *const f32,
        i32,
        bool,
        *mut c_void,
        *mut c_void,
        *mut i32,
        i32,
        *mut i32,
    ) -> Result<()>
    + 'a;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn resident_nowait_layer<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    x: &Dev,
    batch: usize,
    packed: *mut f32,
    peer_work: Option<PeerWork>,
    peer_desc: Option<(
        *mut f32,
        PeerBuffers,
        *mut c_void,
        *mut c_void,
        *mut i32,
        *mut i32,
    )>,
    primary: (*mut c_void, *mut c_void, *mut i32, *mut i32),
    shape: (usize, usize, i32, i32),
    weighted: &mut Dev,
    mut shared_out: Dev,
    peer_id: i32,
    parallel: bool,
    build: &BuildFn<'_>,
) -> Result<Option<Dev>> {
    let primary_id = rt.device;
    let (jobs, rows, counts, dest) = primary;
    let (max_jobs, max_rows, splits, fused) = shape;
    let sync_free = sync_free_layer(layer, batch);
    let mut compact = if sync_free && peer_desc.is_some() {
        Some(rt.pooled_buffer(max_rows * HIDDEN)?)
    } else { None };
    if sync_free {
        let cache = rt.moe_cache.device(primary_id)?;
        let peer = if parallel { peer_id } else { -1 };
        cache.prepare_storage("cpu-publisher", |bytes| unsafe {
            ds_cpuexp_prepare_dev(primary_id, peer, bytes)
        })?;
    }
    // 1. Device builds (missing experts left out) and the counts mirrors.
    build(
        rt,
        primary_id,
        packed,
        if parallel { 0 } else { -1 },
        false,
        jobs,
        rows,
        counts,
        1,
        dest,
    )?;
    if !sync_free {
        cuda(unsafe { ds_desc_counts_begin(primary_id, counts) })?;
    }
    if let Some((pp, _, pj, pr, pc, pd)) = &peer_desc {
        build(rt, peer_id, *pp, 1, true, *pj, *pr, *pc, 1, *pd)?;
        if !sync_free {
            cuda(unsafe { ds_desc_counts_begin(peer_id, *pc) })?;
        }
    }
    // Sync-free: publish the slot-less routes to the CPU pool right away, so
    // it computes them while the GPUs run the resident experts.
    let cpu_slot = match layer {
        Layer::Backbone(index) if sync_free => Some(index as i32),
        _ => None,
    };
    let published = if let Some(slot) = cpu_slot {
        let base = frequency_index(Key(layer, 0, SlotFormat::Full));
        let table_p = unsafe { (rt.moe_cache.device(primary_id)?.slot_table as *const u64).add(base) };
        let table_q = if parallel {
            unsafe { (rt.moe_cache.device(peer_id)?.slot_table as *const u64).add(base) }
        } else {
            ptr::null()
        };
        cuda(unsafe {
            ds_cpuexp_publish_dev(
                slot,
                packed,
                batch as i32,
                E as i32,
                K as i32,
                table_p.cast(),
                table_q.cast(),
                if parallel { 0 } else { -1 },
                device_div(),
                x.as_ptr(),
                primary_id,
                peer_id,
            )
        })?;
        Some(published_cpu_job(primary_id, slot))
    } else { None };
    // 2. Expert kernels on both devices at the upper bounds.
    {
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                jobs as *const c_void,
                max_jobs as i32,
                rows as *const c_void,
                max_rows as i32,
                x.as_ptr(),
                weighted.as_mut_ptr(),
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    if let Some((_, buffers, pj, pr, _, _)) = &peer_desc {
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                *pj as *const c_void,
                max_jobs as i32,
                *pr as *const c_void,
                max_rows as i32,
                buffers.x,
                buffers.output,
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
    }
    // Promotion may evict slots. Both devices must have submitted the
    // kernels that consume this layer's descriptor snapshot first.
    if cpu_slot.is_some() && promote_limit() > 0 {
        sync_free_promote(rt, primary_id, if parallel { Some(peer_id) } else { None })?;
    }
    if let Some(job) = published {
        if let (Some(work), Some((_, buffers, _, _, pc, pd))) = (&peer_work, &peer_desc) {
            let link = work.0;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            let mut compact = compact.take().unwrap();
            cuda(unsafe {
                ds_moe_peer_collect_dev_n(
                    link,
                    buffers.output,
                    compact.as_mut_ptr(),
                    *pd,
                    *pc,
                    max_rows as i32,
                    weighted.as_mut_ptr(),
                )
            })?;
            rt.moe_cache.device(primary_id)?.retired_collect = Some(compact);
        }
        drop(peer_work);
        cuda(unsafe {
            ds_cpuexp_combine_dev(job.slot, max_rows as i32, K as i32, weighted.as_mut_ptr(), primary_id)
        })?;
        job.complete();
        cpu_experts_report();
        cuda(unsafe {
            ds_moe_finish(
                weighted.as_ptr(),
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        })?;
        return Ok(Some(shared_out));
    }
    // 3. Counts: ready as soon as the builders ran, long before the kernels end.
    let t = crate::runtime::phase::start();
    let mut pcnt = [0i32; 4];
    cuda(unsafe { ds_desc_counts_wait(primary_id, pcnt.as_mut_ptr()) })?;
    let mut rcnt = [0i32; 4];
    if peer_desc.is_some() {
        cuda(unsafe { ds_desc_counts_wait(peer_id, rcnt.as_mut_ptr()) })?;
    }
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    let mut peer_rows = rcnt[0] as usize;
    // 4. Fix-up for routes whose expert had no slot: upload, run the rows.
    if pcnt[2] > 0 || rcnt[2] > 0 {
        crate::runtime::phase::count(crate::runtime::phase::ACQ_MISS);
        let packed_host = rt
            .moe_cache
            .device(primary_id)?
            .router
            .scores(batch * K * 2)?
            .to_vec();
        let routes = routes_from_gpu::<E, K>(&packed_host, batch)?;
        let weights = rt.weights.clone();
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        let sides: Vec<(i32, bool, bool)> = if parallel {
            vec![(primary_id, true, false), (peer_id, false, true)]
        } else {
            vec![(primary_id, true, false)]
        };
        for (device, primary_side, staged) in sides {
            let missing: Vec<Route> = {
                let cache = rt.moe_cache.device(device)?;
                routes
                    .iter()
                    .copied()
                    .filter(|r| !parallel || (on_primary(r.expert) != swapped) == primary_side)
                    .filter(|r| !cache.slots.contains_key(&layer.full(r.expert)))
                    .collect()
            };
            if missing.is_empty() {
                continue;
            }
            cuda(unsafe { cudaSetDevice(device) })?;
            let result = (|| -> Result<()> {
                let cache = rt.moe_cache.device(device)?;
                let capacity = cache.capacity(SLOT_BYTES)?;
                let group_start = cache.clock;
                let mut experts: Vec<usize> = missing.iter().map(|r| r.expert).collect();
                experts.sort_unstable();
                experts.dedup();
                for e in &experts {
                    cache.acquire(&weights, layer.full(*e), capacity, group_start)?;
                }
                let mut fjobs = Vec::new();
                let mut frows = Vec::with_capacity(missing.len());
                let mut dests = Vec::new();
                let mut begin = 0;
                while begin < missing.len() {
                    let expert = missing[begin].expert;
                    let count = missing[begin..].partition_point(|r| r.expert == expert);
                    let slot = cache.slots[&layer.full(expert)].0;
                    for start in (0..count).step_by(16) {
                        fjobs.push(Job {
                            expert: slot,
                            begin: (frows.len() + start) as i32,
                            count: (count - start).min(16) as i32,
                        });
                    }
                    for r in &missing[begin..begin + count] {
                        let output = if staged {
                            let o = peer_rows + frows.len();
                            dests.push((r.token * K + r.rank) as i32);
                            o
                        } else {
                            r.token * K + r.rank
                        };
                        frows.push(RoutedRow {
                            expert: slot,
                            token: r.token as i32,
                            output: output as i32,
                            weight: half::f16::from_f32(r.weight).to_f32(),
                        });
                    }
                    begin += count;
                }
                let (xp, out) = match &peer_desc {
                    Some((_, b, ..)) if staged => (b.x.cast_const(), b.output),
                    _ => (x.as_ptr(), weighted.as_mut_ptr()),
                };
                let bytes = frows.len()
                    * ((splits as usize * HIDDEN + 2 * INTER) * size_of::<f32>()
                        + HIDDEN * 2
                        + size_of::<RoutedRow>())
                    + fjobs.len() * size_of::<Job>();
                cache.ensure_scratch(bytes, group_start)?;
                let mut scratch = cache.scratch as *mut c_void;
                let status = unsafe {
                    ds_moe_run_dev(
                        &mut scratch,
                        &mut cache.scratch_bytes,
                        fjobs.as_ptr(),
                        fjobs.len() as i32,
                        frows.as_ptr(),
                        frows.len() as i32,
                        xp,
                        out,
                        0,
                        splits,
                        cache.inline_metadata.into(),
                        fused,
                        0,
                        0,
                    )
                };
                cache.scratch = scratch as usize;
                cuda(status)?;
                if staged {
                    if let Some((_, _, _, _, _, pd)) = &peer_desc {
                        cuda(unsafe {
                            ds_moe_copy_h2d_async(
                                pd.add(peer_rows) as *mut c_void,
                                dests.as_ptr().cast(),
                                dests.len() * size_of::<i32>(),
                            )
                        })?;
                        // The pageable source is consumed when the async copy returns.
                        peer_rows += dests.len();
                    }
                }
                Ok(())
            })();
            cuda(unsafe { cudaSetDevice(primary_id) })?;
            result?;
        }
    }
    // 5. Collect the peer's rows into their slots, then finish.
    if let (Some(work), Some((_, buffers, _, _, _, pd))) = (&peer_work, &peer_desc) {
        let link = work.0;
        cuda(unsafe { ds_moe_peer_end(link) })?;
        if peer_rows > 0 {
            let mut compact = rt.pooled_buffer(peer_rows * HIDDEN)?;
            cuda(unsafe {
                ds_moe_peer_collect_dev(
                    link,
                    buffers.output,
                    compact.as_mut_ptr(),
                    *pd,
                    peer_rows as i32,
                    weighted.as_mut_ptr(),
                )
            })?;
            rt.moe_cache.device(primary_id)?.retired_collect = Some(compact);
        }
    }
    drop(peer_work);
    cuda(unsafe {
        ds_moe_finish(
            weighted.as_ptr(),
            shared_out.as_mut_ptr(),
            shared_out.len(),
            K as i32,
        )
    })?;
    Ok(Some(shared_out))
}

/// `DS4_GPU_DISPATCH_VERIFY=1`: build the decode descriptors on the GPU from
/// the host routes and the slot table, and compare them with the host build.
pub(crate) fn gpu_dispatch_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_GPU_DISPATCH_VERIFY").as_deref() == Ok("1"))
}

/// Upload the host routes as (expert bits, weight) pairs in token order, run
/// the device build for one device's partition and compare it with what the
/// host dispatch would build for the same routes.
fn verify_device_build<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    routes: &[Route],
    batch: usize,
    parity: i32,
    staged: bool,
) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let device = rt.device;
    let cache = rt.moe_cache.device(device)?;
    if cache.slot_table.is_null() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED
            .call_once(|| eprintln!("gpu dispatch verify: device {device} has no slot table yet"));
        return Ok(());
    }
    // The kernel indexes the table by expert within this layer.
    let table = unsafe {
        (cache.slot_table as *const u64).add(frequency_index(Key(layer, 0, SlotFormat::Full)))
    } as *const c_void;
    // Packed host routes, token-major with the token's K experts in ascending order.
    let mut packed = vec![0f32; batch * K * 2];
    let mut per_token: Vec<Vec<&Route>> = vec![Vec::new(); batch];
    for r in routes {
        per_token[r.token].push(r);
    }
    for (t, list) in per_token.iter_mut().enumerate() {
        list.sort_by_key(|r| r.expert);
        for (k, r) in list.iter().enumerate() {
            packed[(t * K + k) * 2] = f32::from_bits(r.expert as u32);
            packed[(t * K + k) * 2 + 1] = r.weight;
        }
    }
    let packed_dev = rt.to_device(&packed)?;
    let max_rows = batch * K;
    let job_size = 16;
    let jobs_dev = rt.buffer((max_rows * size_of::<Job>()).div_ceil(4))?;
    let rows_dev = rt.buffer((max_rows * size_of::<RoutedRow>()).div_ceil(4))?;
    let mut counts_dev = rt.buffer(4)?;
    cuda(unsafe {
        ds_moe_build_decode(
            packed_dev.as_ptr(),
            batch as i32,
            E as i32,
            K as i32,
            table,
            parity,
            device_div(),
            staged.into(),
            job_size,
            jobs_dev.as_ptr() as *mut c_void,
            rows_dev.as_ptr() as *mut c_void,
            counts_dev.as_mut_ptr() as *mut i32,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    })?;
    let counts = rt.to_host(&counts_dev)?;
    let (n_rows, n_jobs, missing) = (
        counts[0].to_bits() as i32,
        counts[1].to_bits() as i32,
        counts[2].to_bits() as i32,
    );
    // Expected rows: the host's partition in expert-major, token-ascending order.
    let mut expected: Vec<&Route> = routes
        .iter()
        .filter(|r| parity < 0 || on_primary(r.expert) == (parity == 0))
        .collect();
    expected.sort_by_key(|r| (r.expert, r.token));
    let rows_host = rt.to_host(&rows_dev)?;
    let rows_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(rows_host.as_ptr().cast(), rows_host.len() * 4) };
    let mut bad = 0u64;
    if n_rows as usize != expected.len() {
        bad += 1;
    } else {
        let cache = rt.moe_cache.device(device)?;
        for (i, r) in expected.iter().enumerate() {
            let off = i * size_of::<RoutedRow>();
            let rec = &rows_bytes[off..off + size_of::<RoutedRow>()];
            let expert_ptr = u64::from_ne_bytes(rec[0..8].try_into().unwrap());
            let token = i32::from_ne_bytes(rec[8..12].try_into().unwrap());
            let output = i32::from_ne_bytes(rec[12..16].try_into().unwrap());
            let weight = f32::from_ne_bytes(rec[16..20].try_into().unwrap());
            let slot = cache
                .slots
                .get(&layer.full(r.expert))
                .map_or(0, |(s, _)| *s as u64);
            let want_output = if staged {
                i as i32
            } else {
                (r.token * K + r.rank) as i32
            };
            let want_weight = half::f16::from_f32(r.weight).to_f32();
            if expert_ptr != slot
                || token != r.token as i32
                || output != want_output
                || weight.to_bits() != want_weight.to_bits()
            {
                if bad == 0 {
                    eprintln!(
                        "gpu dispatch verify mismatch: row {i} expert {} got ptr {expert_ptr:#x} token {token} output {output} weight {weight:e}; want ptr {slot:#x} token {} output {want_output} weight {want_weight:e}",
                        r.expert, r.token
                    );
                }
                bad += 1;
            }
        }
    }
    let expected_jobs: usize = {
        let mut n = 0;
        let mut i = 0;
        while i < expected.len() {
            let e = expected[i].expert;
            let mut j = i;
            while j < expected.len() && expected[j].expert == e {
                j += 1;
            }
            n += (j - i).div_ceil(job_size as usize);
            i = j;
        }
        n
    };
    if n_jobs as usize != expected_jobs {
        bad += 1;
    }
    let checks = CHECKS.fetch_add(1, Relaxed) + 1;
    let total_bad = BAD.fetch_add(bad, Relaxed) + bad;
    if bad > 0 || checks == 1 || checks % 400 == 0 {
        eprintln!(
            "gpu dispatch verify: layer {:?} parity {parity} rows {n_rows}/{} jobs {n_jobs}/{expected_jobs} missing {missing} bad {bad}; cumulative checks {checks} bad {total_bad}",
            frequency_index(Key(layer, 0, SlotFormat::Full)) / EXPERTS,
            expected.len()
        );
    }
    Ok(())
}

/// `DS4_ROUTER_VERIFY=1`: also run the CPU router and log how the GPU routes differ.
fn router_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_ROUTER_VERIFY").as_deref() == Ok("1"))
}

fn compare_routes(gpu: &[Route], cpu: &[Route], layer: Layer, batch: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOKENS: AtomicU64 = AtomicU64::new(0);
    static SET_DIFF: AtomicU64 = AtomicU64::new(0);
    static ORDER_DIFF: AtomicU64 = AtomicU64::new(0);
    static MAX_DW: std::sync::Mutex<f32> = std::sync::Mutex::new(0.0);
    let per_token = |routes: &[Route]| {
        let mut by_token: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); batch];
        for r in routes {
            by_token[r.token].push((r.rank, r.expert, r.weight));
        }
        for t in &mut by_token {
            t.sort_unstable_by_key(|v| v.0);
        }
        by_token
    };
    let (g, c) = (per_token(gpu), per_token(cpu));
    let mut set_diff = 0;
    let mut order_diff = 0;
    let mut max_dw = 0.0f32;
    for (gt, ct) in g.iter().zip(&c) {
        let mut ge: Vec<usize> = gt.iter().map(|v| v.1).collect();
        let mut ce: Vec<usize> = ct.iter().map(|v| v.1).collect();
        if gt.iter().map(|v| v.1).ne(ct.iter().map(|v| v.1)) {
            order_diff += 1;
        }
        ge.sort_unstable();
        ce.sort_unstable();
        if ge != ce {
            set_diff += 1;
        } else {
            for (a, b) in gt.iter().zip(ct) {
                // Same expert set: compare weights expert by expert.
                if let Some(bw) = ct.iter().find(|v| v.1 == a.1) {
                    max_dw = max_dw.max((a.2 - bw.2).abs());
                }
                let _ = b;
            }
        }
    }
    let tokens = TOKENS.fetch_add(batch as u64, Relaxed) + batch as u64;
    let sets = SET_DIFF.fetch_add(set_diff, Relaxed) + set_diff;
    let orders = ORDER_DIFF.fetch_add(order_diff, Relaxed) + order_diff;
    let mut dw = MAX_DW.lock().unwrap();
    *dw = dw.max(max_dw);
    if set_diff > 0 || matches!(layer, Layer::Backbone(39)) {
        eprintln!(
            "router verify: layer {:?} tokens {batch} set_diff {set_diff} order_diff {order_diff} max_dw {max_dw:.3e}; cumulative tokens {tokens} set_diff {sets} order_diff {orders} max_dw {:.3e}",
            frequency_index(Key(layer, 0, SlotFormat::Full)) / EXPERTS,
            *dw
        );
    }
}

/// Expert-major order plus per-token rank, shared by the CPU and GPU routers.
fn order_routes<const E: usize>(output: Vec<Route>, batch: usize) -> Vec<Route> {
    // Expert-major, token-ascending order. Each token selects distinct
    // experts, so a stable counting sort by expert equals sorting by
    // (expert, token) and avoids a serial comparison sort of every prompt row.
    let mut output = sort_by_expert::<E>(output);
    // Match the original expert-major sequential accumulation, including when
    // a token's routes span multiple groups or its expert slot is evicted.
    let mut counts = vec![0; batch];
    for route in &mut output {
        route.rank = counts[route.token];
        counts[route.token] += 1;
    }
    output
}

/// Decode the GPU router's (expert bits, weight) pairs.
fn routes_from_gpu<const E: usize, const K: usize>(
    packed: &[f32],
    batch: usize,
) -> Result<Vec<Route>> {
    ensure!(packed.len() == batch * K * 2, "GPU router shape mismatch");
    let mut output = Vec::with_capacity(batch * K);
    for (token, row) in packed.chunks_exact(K * 2).enumerate() {
        for pair in row.chunks_exact(2) {
            let expert = pair[0].to_bits() as usize;
            ensure!(expert < E, "GPU router produced expert {expert}");
            output.push(Route {
                expert,
                token,
                rank: 0,
                weight: pair[1],
            });
        }
    }
    Ok(order_routes::<E>(output, batch))
}

fn sort_by_expert<const E: usize>(routes: Vec<Route>) -> Vec<Route> {
    let mut starts = vec![0usize; E + 1];
    for r in &routes {
        starts[r.expert + 1] += 1;
    }
    for e in 0..E {
        starts[e + 1] += starts[e];
    }
    let mut sorted = vec![Route::default(); routes.len()];
    for r in routes {
        sorted[starts[r.expert]] = r;
        starts[r.expert] += 1;
    }
    sorted
}

fn shared(rt: &mut Runtime, base: &str, x: &Dev, batch: usize) -> Result<Dev> {
    let mut gate = rt.linear_dev(&format!("{base}.shared_experts.w1.weight"), x, batch, 1)?;
    let up = rt.linear_dev_reuse(&format!("{base}.shared_experts.w3.weight"), x, batch, 1)?;
    ensure!(
        gate.len() == batch * INTER && gate.len() == up.len(),
        "shared expert shape mismatch"
    );
    cuda(unsafe { ds_moe_shared_swiglu(gate.as_mut_ptr(), up.as_ptr(), gate.len()) })?;
    rt.linear_dev(&format!("{base}.shared_experts.w2.weight"), &gate, batch, 1)
}

#[derive(Clone, Copy)]
struct PeerBuffers {
    x: *mut f32,
    output: *mut f32,
    /// `x` holds half values (an S8B prompt activation staged at half width).
    half: bool,
}

#[repr(i32)]
#[derive(Clone, Copy)]
enum PeerStorage {
    Routes,
    EarlyInput,
    Staging,
    PeerMetadata,
    PrimaryMetadata,
}

impl DeviceCache {
    fn prepare_storage(
        &mut self,
        resource: &'static str,
        mut prepare: impl FnMut(&mut usize) -> i32,
    ) -> Result<()> {
        let mut bytes = 0;
        let code = prepare(&mut bytes);
        if code != CUDA_ERROR_MEMORY_ALLOCATION {
            return cuda(code);
        }
        let _ = cuda(code);
        self.recover_allocation(resource, bytes, self.clock)?;
        cuda(prepare(&mut bytes))
    }

    fn prepare_peer(
        &mut self,
        link: *mut c_void,
        kind: PeerStorage,
        half: *const c_void,
        count: usize,
        rows: usize,
    ) -> Result<()> {
        let resource = match kind {
            PeerStorage::Routes => "peer-routes",
            PeerStorage::EarlyInput => "peer-early-input",
            PeerStorage::Staging => "peer-staging",
            PeerStorage::PeerMetadata => "peer-reduction-metadata",
            PeerStorage::PrimaryMetadata => "primary-collect-metadata",
        };
        self.prepare_storage(resource, |bytes| unsafe {
            ds_moe_peer_prepare(link, kind, half, count, rows, bytes)
        })
    }
}

struct Dispatch<'a> {
    weights: &'a Weights,
    layer: Layer,
    x: *const f32,
    /// The owner's activation already rounded to half (S8B prompt groups
    /// round it anyway); null when the layer does not stage at half width.
    x_half: *const c_void,
    weighted: *mut f32,
    top_k: usize,
    recipe_eligible: bool,
    cuda_graph: bool,
}
// The pointers address buffers that outlive the dispatch; the two device
// placements only read them (kernel arguments), so one dispatch can drive
// both devices' threads.
unsafe impl Sync for Dispatch<'_> {}

impl Dispatch<'_> {
    fn run_group(
        &self,
        device: &mut DeviceCache,
        routes: &[Route],
        capacity: usize,
        splits: i32,
        staged: Option<PeerBuffers>,
    ) -> Result<()> {
        let mut jobs = Vec::new();
        let mut rows = Vec::with_capacity(routes.len());
        // Pinned cold experts of a wide prompt group get their own descriptor
        // lists and run on the device's side stream next to the hot group.
        // (pinned source, jobs with begins relative to the expert's rows, rows)
        let mut cold: Vec<(usize, Vec<Job>, Vec<RoutedRow>)> = Vec::new();
        let recipe = self.recipe_eligible && device.recipe_prefill;
        let job_size = if recipe { 128 } else { 16 };
        let split_cold = recipe && cold_prompt() && !cold_experts().is_empty();
        let group_start = device.clock;
        let mut begin = 0;
        let mut compact = 0usize;
        while begin < routes.len() {
            let expert = routes[begin].expert;
            let count = routes[begin..].partition_point(|r| r.expert == expert);
            let key = self.layer.full(expert);
            let slot = device.acquire_for_group(self.weights, key, capacity, group_start, recipe)?;
            let is_cold = split_cold && cold_experts().contains_key(&key);
            if is_cold {
                cold.push((slot, Vec::new(), Vec::new()));
            }
            let (jobs_out, rows_out) = if is_cold {
                let last = cold.last_mut().unwrap();
                (&mut last.1, &mut last.2)
            } else {
                (&mut jobs, &mut rows)
            };
            let first = rows_out.len();
            for start in (0..count).step_by(job_size) {
                jobs_out.push(Job {
                    expert: slot,
                    begin: (first + start) as i32,
                    count: (count - start).min(job_size) as i32,
                });
            }
            for route in &routes[begin..begin + count] {
                let output = if staged.is_some() {
                    compact
                } else {
                    route.token * self.top_k + route.rank
                };
                compact += 1;
                rows_out.push(RoutedRow {
                    expert: slot,
                    token: route.token.try_into()?,
                    output: output.try_into()?,
                    weight: half::f16::from_f32(route.weight).to_f32(),
                });
            }
            begin += count;
        }
        let _cold_range = crate::runtime::phase::range(c"ep_cold");
        if !cold.is_empty() {
            device.ensure_cold_stream(group_start)?;
            let (x_ptr, x_half) = self.input(staged, recipe);
            let out_ptr = staged.map_or(self.weighted, |p| p.output);
            // Batches of at most a ring's worth of experts: DMA them into the
            // ring on the copy stream, then run their S8B group from VRAM on
            // the side stream; the next batch's copies overlap this batch's kernels.
            for batch in cold.chunks(cold_ring() as usize) {
                let pinned: Vec<*const c_void> =
                    batch.iter().map(|(p, _, _)| *p as *const c_void).collect();
                let mut slots: Vec<*mut c_void> = vec![ptr::null_mut(); batch.len()];
                cuda(unsafe {
                    ds_cold_stage(
                        device.cold_stream,
                        pinned.as_ptr(),
                        batch.len() as i32,
                        slots.as_mut_ptr(),
                    )
                })?;
                let mut bjobs = Vec::new();
                let mut brows = Vec::new();
                for ((_, ejobs, erows), slot) in batch.iter().zip(&slots) {
                    let base = brows.len() as i32;
                    let slot = *slot as usize;
                    bjobs.extend(ejobs.iter().map(|j| Job {
                        expert: slot,
                        begin: j.begin + base,
                        count: j.count,
                    }));
                    brows.extend(erows.iter().map(|r| RoutedRow { expert: slot, ..*r }));
                }
                #[cfg(feature = "recipe-prefill")]
                device.prepare_cold_scratch(bjobs.len(), brows.len(), group_start)?;
                cuda(unsafe {
                    ds_recipe_group_cold(
                        device.cold_stream,
                        bjobs.as_ptr(),
                        bjobs.len() as i32,
                        brows.as_ptr(),
                        brows.len() as i32,
                        x_ptr,
                        x_half,
                        out_ptr,
                        cold_ctas(),
                        batch.len() as i32,
                    )
                })?;
            }
            if jobs.is_empty() {
                return Ok(());
            }
        }
        drop(_cold_range);
        let mut bytes = rows.len()
            * ((splits as usize * HIDDEN + 2 * INTER) * size_of::<f32>()
                + HIDDEN * 2
                + size_of::<RoutedRow>())
            + jobs.len() * size_of::<Job>();
        #[cfg(feature = "recipe-prefill")]
        if recipe {
            bytes = unsafe { ds_recipe_scratch_bytes(jobs.len() as i32, rows.len() as i32, false) };
        }
        device.ensure_scratch(bytes, group_start)?;
        let _hot_range = crate::runtime::phase::range(c"ep_hot");
        if std::env::var("DS4_ACT_TRACE").as_deref() == Ok("1") {
            eprintln!(
                "moe-group {} device {} jobs {} rows {} splits {splits} job_size {job_size} recipe {recipe} fused {} packed {} mcg {} inline {} graph {} staged {} capacity {capacity}",
                match self.layer {
                    Layer::Backbone(l) => format!("backbone {l}"),
                    Layer::Draft(s) => format!("draft {s}"),
                },
                device.device,
                jobs.len(),
                rows.len(),
                device.fused,
                device.packed_decode,
                matches!(self.layer, Layer::Draft(_)),
                device.inline_metadata,
                self.cuda_graph && !recipe,
                staged.is_some(),
            );
        }
        let mut scratch = device.scratch as *mut c_void;
        let (hot_x, hot_x_half) = self.input(staged, recipe);
        let status = unsafe {
            ds_moe_run_dev(
                &mut scratch,
                &mut device.scratch_bytes,
                jobs.as_ptr(),
                jobs.len() as i32,
                rows.as_ptr(),
                rows.len() as i32,
                hot_x as *const f32,
                staged.map_or(self.weighted, |p| p.output),
                i32::from(matches!(self.layer, Layer::Draft(_))),
                splits,
                device.inline_metadata.into(),
                if recipe {
                    3
                } else if device.fused {
                    1 + i32::from(device.packed_decode)
                } else {
                    0
                },
                (self.cuda_graph && !recipe).into(),
                hot_x_half,
            )
        };
        device.scratch = scratch as usize;
        cuda(status)
    }

    /// The activation a group reads and whether it is half: the peer's staged
    /// copy as staged, the owner's half copy for S8B groups when present.
    fn input(&self, staged: Option<PeerBuffers>, recipe: bool) -> (*const c_void, i32) {
        match staged {
            Some(p) => (p.x.cast_const().cast(), i32::from(p.half)),
            None if recipe && !self.x_half.is_null() => (self.x_half, 1),
            None => (self.x.cast(), 0),
        }
    }
}

// Each group respects the slot capacity and contains at most 16 rows per MMA
// job. Compute its split-K once before distributing jobs across the cards.
fn group_shape(routes: &[Route], max_experts: usize) -> (usize, usize) {
    routes[..routes.len().min(MAX_GROUP_ROWS)]
        .chunk_by(|a, b| a.expert == b.expert)
        .take(max_experts)
        .fold((0, 0), |(rows, jobs), group| {
            (rows + group.len(), jobs + group.len().div_ceil(16))
        })
}

// Prefix snapshots must reproduce the same arithmetic at any physical slot limit.
fn logical_plan(routes: &[Route], verification: bool) -> (usize, i32) {
    let (rows, jobs) = group_shape(routes, MAX_GROUP_EXPERTS);
    let splits = if verification || jobs < 32 { 8 } else { 2 };
    (rows, splits)
}

// The staged peer buffers are device pointers owned by the peer link; a
// placement is driven by exactly one thread at a time.
unsafe impl Send for Placement {}

struct Placement {
    device: i32,
    capacity: usize,
    queried: usize,
    uploads_before: usize,
    staged: Option<PeerBuffers>,
    completed_rows: usize,
}

impl Placement {
    fn prepare(
        cache: &mut DeviceCache,
        layer: Layer,
        owned: &[Route],
        select: bool,
    ) -> Result<Self> {
        if select {
            cuda(unsafe { cudaSetDevice(cache.device) })?;
        }
        let query = !owned.is_empty() && !cache.can_reuse_capacity(layer, owned);
        Ok(Self {
            device: cache.device,
            capacity: if query {
                cache.capacity(SLOT_BYTES)?
            } else {
                cache.slots.len().max(1)
            },
            queried: usize::from(query),
            uploads_before: cache.uploads,
            staged: None,
            completed_rows: 0,
        })
    }

    fn run(
        &mut self,
        device: &mut DeviceCache,
        dispatch: &Dispatch<'_>,
        mut rows: &[Route],
        splits: i32,
        select: bool,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        if select {
            cuda(unsafe { cudaSetDevice(self.device) })?;
        }
        let whole = dispatch.recipe_eligible
            && device.recipe_prefill
            && cold_prompt()
            && !cold_experts().is_empty()
            && whole_groups();
        // `DS4_PROMPT_GROUPS=N` (default 1): split the whole-layer group into N
        // slices at expert boundaries so the GPU starts on the first slice
        // while the host still builds the rest.
        let slices = prompt_groups();
        let total = rows.len();
        while !rows.is_empty() {
            let n = if whole && slices > 1 {
                let target = total.div_ceil(slices).max(1);
                let mut n = 0;
                for group in rows.chunk_by(|a, b| a.expert == b.expert) {
                    if n > 0 && n + group.len() > target {
                        break;
                    }
                    n += group.len();
                }
                n.max(1)
            } else if whole {
                rows.len()
            } else {
                group_shape(rows, self.capacity).0
            };
            let staged = self.staged.map(|p| PeerBuffers {
                x: p.x,
                output: unsafe { p.output.add(self.completed_rows * HIDDEN) },
                half: p.half,
            });
            dispatch.run_group(device, &rows[..n], self.capacity, splits, staged)?;
            self.completed_rows += n;
            rows = &rows[n..];
        }
        Ok(())
    }
}

/// Router work launched before another chunk's attention (see `prelaunch_router`).
pub(crate) struct Prelaunched {
    layer: Layer,
    x_ptr: usize,
    batch: usize,
    logits: Dev,
    packed: Option<Dev>,
}

/// Launch this layer's router for `x` now (logits GEMM, GPU top-k when the
/// GPU router applies, and the read-back) without waiting, so a following
/// `forward_dev` with the same arguments finds the routes already on their
/// way. Lets the two-chunk prompt pipeline queue chunk B's attention between
/// chunk A's router and chunk A's experts.
/// `DS4_LOOKAHEAD_PROBE=1` (diagnostic, adds a sync per layer): route the
/// attention input with this layer's router before attention runs and keep
/// the predicted experts, so `forward_resident` can report how many of its
/// expert misses a prefetch issued during attention would have covered.
static LOOKAHEAD: std::sync::Mutex<Option<HashMap<usize, Vec<usize>>>> = std::sync::Mutex::new(None);
static PREV_ROUTES: std::sync::Mutex<Option<HashMap<usize, Vec<usize>>>> = std::sync::Mutex::new(None);
pub(crate) fn lookahead_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_LOOKAHEAD_PROBE").as_deref() == Ok("1"))
}
pub fn lookahead_route(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    if !lookahead_probe() || rt.target_prefill {
        return Ok(());
    }
    let base = Layer::Backbone(layer).base();
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let mut packed = rt.buffer(batch * TOP_K * 2)?;
    cuda(unsafe {
        ds_moe_route_topk(logits.as_ptr(), bias_dev, batch as i32, EXPERTS as i32, TOP_K as i32, packed.as_mut_ptr())
    })?;
    let host = rt.to_host(&packed)?;
    let mut experts: Vec<usize> = host.chunks(2).map(|p| p[0].to_bits() as usize).collect();
    experts.sort_unstable();
    experts.dedup();
    LOOKAHEAD.lock().unwrap().get_or_insert_with(HashMap::new).insert(layer, experts);
    Ok(())
}
fn lookahead_report(layer: usize, routes: &[Route], missing: &[usize]) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static C: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    static LAST: AtomicU64 = AtomicU64::new(0);
    let predicted = LOOKAHEAD.lock().unwrap().as_mut().and_then(|m| m.remove(&layer)).unwrap_or_default();
    let mut actual: Vec<usize> = routes.iter().map(|r| r.expert).collect();
    actual.sort_unstable();
    actual.dedup();
    let prev = {
        let mut g = PREV_ROUTES.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        m.insert(layer, actual.clone()).unwrap_or_default()
    };
    let hit = actual.iter().filter(|e| predicted.binary_search(e).is_ok()).count();
    let miss_cov = missing.iter().filter(|e| predicted.binary_search(e).is_ok()).count();
    let miss_prev = missing.iter().filter(|e| prev.binary_search(e).is_ok()).count();
    for (i, v) in [actual.len(), hit, predicted.len(), missing.len(), miss_cov, miss_prev, 1, 0].into_iter().enumerate() {
        C[i].fetch_add(v as u64, Relaxed);
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if now >= LAST.load(Relaxed) + 20 {
        LAST.store(now, Relaxed);
        let g = |i: usize| C[i].load(Relaxed) as f64;
        eprintln!(
            "lookahead: layers {} experts/layer {:.1} predicted/layer {:.1} recall {:.3} misses/layer {:.2} misses covered by lookahead {:.3} by previous step {:.3}",
            g(6), g(0) / g(6), g(2) / g(6), g(1) / g(0).max(1.), g(3) / g(6), g(4) / g(3).max(1.), g(5) / g(3).max(1.)
        );
    }
}

/// `DS4_PREFETCH=1`: route the attention input with the layer's router before
/// attention, read the routes back once attention is queued, and start
/// copying predicted cold experts into slots so they land before the MoE
/// (probe at 6 x 400k: 42 % of misses predicted). `DS4_PREFETCH_MAX` caps the
/// copies per device and layer (default 2).
fn prefetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_PREFETCH").as_deref() == Ok("1"))
}
fn prefetch_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS4_PREFETCH_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}
pub fn prefetch_start(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    if !prefetch() || rt.target_prefill || batch * TOP_K * 2 > 8192 {
        return Ok(());
    }
    let owner = rt.device;
    let peer = rt.peer_device();
    let base = Layer::Backbone(layer).base();
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let mut packed = rt.buffer(batch * TOP_K * 2)?;
    cuda(unsafe {
        ds_moe_route_topk(logits.as_ptr(), bias_dev, batch as i32, EXPERTS as i32, TOP_K as i32, packed.as_mut_ptr())
    })?;
    let cache = rt.moe_cache.device(owner)?;
    if cache.look_host == 0 {
        let mut p = ptr::null_mut();
        cuda(unsafe { ds_host_pinned(8192 * size_of::<f32>(), &mut p) })?;
        cache.look_host = p as usize;
    }
    let mut ready = ptr::null_mut();
    cuda(unsafe { ds_lookahead_start(packed.as_ptr(), batch * TOP_K * 2, cache.look_host as *mut f32, &mut ready) })?;
    let mut pre = ptr::null_mut();
    cuda(unsafe { ds_event_mark(&mut pre) })?;
    if let Some((_, r, _, _)) = cache.look.take() {
        unsafe { ds_event_free(r as *mut c_void) };
    }
    if cache.look_pre != 0 {
        unsafe { ds_event_free(cache.look_pre as *mut c_void) };
    }
    cache.look = Some((layer, ready as usize, batch * TOP_K * 2, packed));
    cache.look_pre = pre as usize;
    cuda(unsafe { cudaSetDevice(peer) })?;
    let mut ppre = ptr::null_mut();
    let marked = cuda(unsafe { ds_event_mark(&mut ppre) });
    cuda(unsafe { cudaSetDevice(owner) })?;
    marked?;
    let pc = rt.moe_cache.device(peer)?;
    if pc.look_pre != 0 {
        unsafe { ds_event_free(pc.look_pre as *mut c_void) };
    }
    pc.look_pre = ppre as usize;
    Ok(())
}
pub fn prefetch_issue(rt: &mut Runtime, layer: usize) -> Result<()> {
    if !prefetch() || rt.target_prefill {
        return Ok(());
    }
    let owner = rt.device;
    let peer = rt.peer_device();
    let Some((l, ready, n, packed)) = rt.moe_cache.device(owner)?.look.take() else {
        return Ok(());
    };
    if l != layer {
        unsafe { ds_event_free(ready as *mut c_void) };
        return Ok(());
    }
    cuda(unsafe { ds_event_wait_host(ready as *mut c_void) })?;
    unsafe { ds_event_free(ready as *mut c_void) };
    drop(packed);
    let host = rt.moe_cache.device(owner)?.look_host as *const f32;
    let routes = unsafe { std::slice::from_raw_parts(host, n) };
    let mut experts: Vec<usize> = routes.chunks(2).map(|p| p[0].to_bits() as usize).filter(|&e| e < EXPERTS).collect();
    experts.sort_unstable();
    experts.dedup();
    let swapped = rt.swapped_roles(layer);
    let cold = cold_experts();
    let mut want: [(i32, Vec<Key>); 2] = [(owner, Vec::new()), (peer, Vec::new())];
    for e in experts {
        let key = Layer::Backbone(layer).full(e);
        let d = usize::from(on_primary(e) == swapped);
        let cache = rt.moe_cache.device(want[d].0)?;
        if want[d].1.len() < prefetch_max()
            && cold.contains_key(&key)
            && !cache.slots.contains_key(&key)
            && !cache.promoting.iter().any(|p| p.0 == key)
        {
            want[d].1.push(key);
        }
    }
    for (device, keys) in want {
        if keys.is_empty() {
            continue;
        }
        cuda(unsafe { cudaSetDevice(device) })?;
        let result = (|| -> Result<()> {
            let cache = rt.moe_cache.device(device)?;
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            let before = cache.look_pre as *mut c_void;
            for key in keys {
                cache.promote_after(key, capacity, group_start, before)?;
            }
            Ok(())
        })();
        cuda(unsafe { cudaSetDevice(owner) })?;
        result?;
    }
    Ok(())
}

pub fn prelaunch_router(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    let layer = Layer::Backbone(layer);
    let base = layer.base();
    let cache = rt.moe_cache.device(rt.device)?;
    if !cache.overlap_router || !rt.target_prefill || batch < 128 {
        return Ok(());
    }
    let parallel_router = cache.parallel_prefill_router && rt.target_prefill;
    let use_gpu_router =
        gpu_router() && parallel_router && (!cache.prompt_full_path || gpu_router_full());
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let packed = if use_gpu_router {
        let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
        let mut packed = rt.buffer(batch * TOP_K * 2)?;
        cuda(unsafe {
            ds_moe_route_topk(
                logits.as_ptr(),
                bias_dev,
                batch as i32,
                EXPERTS as i32,
                TOP_K as i32,
                packed.as_mut_ptr(),
            )
        })?;
        let cache = rt.moe_cache.device(rt.device)?;
        cache.router.start(&packed)?;
        Some(packed)
    } else {
        let cache = rt.moe_cache.device(rt.device)?;
        cache.router.start(&logits)?;
        None
    };
    rt.moe_cache.device(rt.device)?.prelaunched = Some(Prelaunched {
        layer,
        x_ptr: x.as_ptr() as usize,
        batch,
        logits,
        packed,
    });
    Ok(())
}

pub fn forward_dev(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<Dev> {
    flush_deferred_finish(rt)?;
    forward::<EXPERTS, TOP_K>(rt, Layer::Backbone(layer), x, batch)
}

/// `DS4_HOMES_MERGE` (default 1): two-home decode steps run one merged expert
/// pass per layer instead of one per lane.
fn early_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_EARLY_STAGE").as_deref() == Ok("1"))
}

/// `DS4_FUSED_FINISH=1`: on the host-descriptor prompt path the peer's
/// per-token sums are added inside `finish` (no slot zeroing / scatter).
fn fused_finish() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_FUSED_FINISH").as_deref() == Ok("1"))
}

pub(crate) fn homes_merge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_HOMES_MERGE").as_deref() != Ok("0"))
}

fn homes_link(devs: [i32; 2]) -> Result<*mut c_void> {
    static LINK: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut guard = LINK.lock().unwrap();
    if *guard == 0 {
        let mut link: *mut c_void = ptr::null_mut();
        cuda(unsafe { ds_homes_begin(&mut link, devs[0], devs[1]) })
            .context("enabling peer access between the two homes")?;
        *guard = link as usize;
    }
    Ok(*guard as *mut c_void)
}

/// Decode FFN for one layer with the step's rows split across two homes:
/// `x_a` lives on one GPU, `x_b` on the other. Each side pulls the other's
/// packed routes and activation, runs the experts of its pinned parity over
/// all rows (one expert pass per device per layer), and the sides exchange
/// the rank-slot blocks of the foreign tokens; zero-initialised slots make
/// `own += received` exact, so every row's arithmetic equals the one-home
/// path. Returns `Ok(None)` when the resident path's preconditions fail and
/// the caller must run the lanes separately.
pub fn forward_two_homes(
    rt: &mut Runtime,
    layer: usize,
    x_a: &Dev,
    x_b: &Dev,
) -> Result<Option<(Dev, Dev)>> {
    const E: usize = EXPERTS;
    const K: usize = TOP_K;
    let layer_id = Layer::Backbone(layer);
    let devs = [x_a.device(), x_b.device()];
    let xs = [x_a, x_b];
    let rows = [x_a.len() / HIDDEN, x_b.len() / HIDDEN];
    let total = rows[0] + rows[1];
    ensure!(
        devs[0] != devs[1] && rows[0] * HIDDEN == x_a.len() && rows[1] * HIDDEN == x_b.len(),
        "two-home FFN expects one activation per device"
    );
    if !(gpu_dispatch() && gpu_slot_table() && rt.verification && total <= 512) {
        return Ok(None);
    }
    for &d in &devs {
        let c = rt.moe_cache.device(d)?;
        if c.slot_table.is_null() || !c.fused || c.cuda_graph {
            return Ok(None);
        }
    }
    let link = homes_link(devs)?;
    let base = layer_id.base();
    let layout = DescLayout::new(total, K);
    let max_rows = total * K;
    let max_jobs = max_rows;
    let layer_base = frequency_index(Key(layer_id, 0, SlotFormat::Full));
    // 1. Per side: router top-k on its own rows, shared expert, zeroed rank
    //    slots for all rows, own activation at the head of the concatenation.
    let mut weighted = Vec::with_capacity(2);
    let mut shared_out = Vec::with_capacity(2);
    let mut xc = Vec::with_capacity(2);
    let mut desc = Vec::with_capacity(2);
    let mut packed: Vec<*mut f32> = Vec::with_capacity(2);
    for s in 0..2 {
        rt.set_home(Some(devs[s]));
        rt.layer(layer)?;
        let logits = rt.linear_dev(&format!("{base}.gate.weight"), xs[s], rows[s], 1)?;
        let bias = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
        rt.moe_cache
            .device(devs[s])?
            .ensure_resident_scratch(max_rows)?;
        let d = rt
            .moe_cache
            .device(devs[s])?
            .desc_storage(layout.total, devs[1 - s])?;
        let p = unsafe { d.add(layout.packed) } as *mut f32;
        cuda(unsafe {
            ds_moe_route_topk(logits.as_ptr(), bias, rows[s] as i32, E as i32, K as i32, p)
        })?;
        rt.moe_cache
            .device(devs[s])?
            .router
            .start_ptr(p, rows[s] * K * 2)?;
        let so = shared(rt, &base, xs[s], rows[s])?;
        // Two-home exchange buffers cross the link: pooled, never in the arena.
        let mut w = rt.pooled_buffer(total * K * HIDDEN)?;
        cuda(unsafe { ds_homes_zero(devs[s], w.as_mut_ptr(), w.len()) })?;
        let mut x = rt.pooled_buffer(total * HIDDEN)?;
        cuda(unsafe { ds_homes_copy(devs[s], x.as_mut_ptr(), xs[s].as_ptr(), xs[s].len()) })?;
        weighted.push(w);
        shared_out.push(so);
        xc.push(x);
        desc.push(d);
        packed.push(p);
    }
    // 2. Each side pulls the other's packed routes and activation into its
    //    tails (consumer pulls on its null stream; slot 0).
    for s in 0..2 {
        let o = 1 - s;
        cuda(unsafe {
            ds_homes_pull(
                link,
                0,
                devs[s],
                packed[s].add(rows[s] * K * 2).cast(),
                devs[o],
                packed[o].cast_const().cast(),
                rows[o] * K * 2 * size_of::<f32>(),
            )
        })?;
        cuda(unsafe {
            ds_homes_pull(
                link,
                0,
                devs[s],
                xc[s].as_mut_ptr().add(rows[s] * HIDDEN).cast(),
                devs[o],
                xs[o].as_ptr().cast(),
                rows[o] * HIDDEN * size_of::<f32>(),
            )
        })?;
    }
    // 3. Host: both sides' routes; acquire each side's parity experts over
    //    all rows, then build its descriptors over the concatenation.
    let t = crate::runtime::phase::start();
    let mut routes: [Vec<Route>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        let host = rt
            .moe_cache
            .device(devs[s])?
            .router
            .scores(rows[s] * K * 2)?
            .to_vec();
        routes[s] = routes_from_gpu::<E, K>(&host, rows[s])?;
    }
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    expert_stats::record(
        layer,
        routes[0].iter().chain(routes[1].iter()).map(|r| r.expert),
        false,
    );
    let weights = rt.weights.clone();
    let mut has = [false, false];
    for s in 0..2 {
        let even = devs[s] == rt.stage_owner(layer);
        let code = i32::from(!even);
        let mut mine: Vec<usize> = routes[0]
            .iter()
            .chain(routes[1].iter())
            .filter(|r| on_primary(r.expert) == even)
            .map(|r| r.expert)
            .collect();
        mine.sort_unstable();
        mine.dedup();
        if mine.is_empty() {
            continue;
        }
        has[s] = true;
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        let cache = rt.moe_cache.device(devs[s])?;
        let capacity = cache.capacity(SLOT_BYTES)?;
        ensure!(
            mine.len() <= capacity,
            "two-home dispatch: {} experts exceed slot capacity {capacity}",
            mine.len()
        );
        let group_start = cache.clock;
        for &expert in &mine {
            cache.acquire(&weights, layer_id.full(expert), capacity, group_start)?;
        }
        let (jobs, rws, counts) = layout.pointers(desc[s]);
        let table = cache.slot_table as *const u64;
        cuda(unsafe {
            ds_moe_build_decode(
                packed[s],
                total as i32,
                E as i32,
                K as i32,
                table.add(layer_base) as *const c_void,
                code,
                device_div(),
                0,
                16,
                jobs,
                rws,
                counts,
                max_jobs as i32,
                max_rows as i32,
                0,
                ptr::null_mut(),
            )
        })?;
    }
    // 4. Expert kernels per side over the concatenated rows.
    for s in 0..2 {
        if !has[s] {
            continue;
        }
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        let cache = rt.moe_cache.device(devs[s])?;
        let fused = 1 + i32::from(cache.packed_decode);
        let mut scratch = cache.scratch as *mut c_void;
        let (jobs, rws, _) = layout.pointers(desc[s]);
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                jobs as *const c_void,
                max_jobs as i32,
                rws as *const c_void,
                max_rows as i32,
                xc[s].as_ptr(),
                weighted[s].as_mut_ptr(),
                0,
                8,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    // 5. Exchange the foreign token blocks (slot 1) and fold them in.
    let mut recv = Vec::with_capacity(2);
    for s in 0..2 {
        rt.set_home(Some(devs[s]));
        recv.push(rt.pooled_buffer(rows[s] * K * HIDDEN)?);
    }
    for s in 0..2 {
        let o = 1 - s;
        cuda(unsafe {
            ds_homes_pull(
                link,
                1,
                devs[s],
                recv[s].as_mut_ptr().cast(),
                devs[o],
                weighted[o].as_ptr().add(rows[o] * K * HIDDEN).cast(),
                rows[s] * K * HIDDEN * size_of::<f32>(),
            )
        })?;
    }
    for s in 0..2 {
        cuda(unsafe {
            ds_homes_add(
                devs[s],
                weighted[s].as_mut_ptr(),
                recv[s].as_ptr(),
                rows[s] * K * HIDDEN,
            )
        })?;
    }
    // 6. Each side waits for the other's pulls before its buffers can be
    //    reused or freed (the pool frees behind this stream's events).
    for s in 0..2 {
        cuda(unsafe { ds_homes_release(link, 0, devs[s]) })?;
        cuda(unsafe { ds_homes_release(link, 1, devs[s]) })?;
    }
    // 7. Finish per side on its own rows.
    for s in 0..2 {
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        cuda(unsafe {
            ds_moe_finish(
                weighted[s].as_ptr(),
                shared_out[s].as_mut_ptr(),
                rows[s] * HIDDEN,
                K as i32,
            )
        })?;
    }
    rt.set_home(Some(devs[0]));
    rt.layer(layer)?;
    let y_b = shared_out.pop().unwrap();
    let y_a = shared_out.pop().unwrap();
    Ok(Some((y_a, y_b)))
}

pub fn draft_forward(rt: &mut Runtime, stage: usize, x: &Dev, batch: usize) -> Result<Dev> {
    ensure!(stage < 3, "invalid DSpark stage");
    forward::<DRAFT_EXPERTS, DRAFT_TOP_K>(rt, Layer::Draft(stage), x, batch)
}

fn forward<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    x: &Dev,
    batch: usize,
) -> Result<Dev> {
    ensure!(
        batch > 0 && batch.checked_mul(HIDDEN) == Some(x.len()),
        "invalid FFN input shape"
    );
    let base = layer.base();
    // Reserve the output before recording readiness: a pooled allocation may
    // still have ordered uses from the previous layer on the primary stream.
    let mut weighted = rt.buffer(
        x.len().checked_mul(K).context("routed output overflow")?
            + if gpu_prompt_desc() && rt.target_prefill && batch >= 128 {
                HIDDEN
            } else {
                0
            },
    )?;
    let peer_id = rt.peer_device();
    let cache = rt.moe_cache.device(rt.device)?;
    #[cfg(feature = "recipe-prefill")]
    let tp2 = tp2::eligible(
        cache.tp2_prefill,
        rt.target_prefill,
        rt.verification,
        layer,
        batch,
        cache.prompt_full_path,
    );
    #[cfg(not(feature = "recipe-prefill"))]
    let tp2 = false;
    let parallel =
        !tp2 && cache.parallel && (matches!(layer, Layer::Backbone(_)) || cache.parallel_draft);
    // Wide staged prompt batches triggered a copy-engine fault on the dual
    // RTX PRO 6000. Peer kernels can read and write the primary buffers
    // directly. Keep compact transfers for decode and smaller prompt batches.
    // `DS4_WIDE_STAGE=1` keeps the compact staging copies for wide prompt
    // batches too (the direct peer reads/writes are the legacy wide path).
    let wide_prefill =
        rt.target_prefill && batch > 128 && !(wide_stage() && matches!(layer, Layer::Backbone(_)));
    let stage_copy = parallel && cache.staged && !wide_prefill;
    // `DS4_HALF_STAGE=1`: S8B prompt layers stage the activation to the peer
    // as half (the S8B path rounds it to half first thing anyway): half the
    // bytes of the largest per-layer PCIe transfer. Converted before the peer
    // link starts so the peer's copy is ordered after it; declared before
    // `peer_work` so it outlives the peer's reads.
    let half_stage = half_stage()
        && rt.target_prefill
        && batch >= 128
        && matches!(layer, Layer::Backbone(_))
        && cache.recipe_prefill
        && stage_copy
        && !tp2;
    let x_half_dev = if half_stage {
        let mut buffer = rt.buffer(x.len().div_ceil(2))?;
        cuda(unsafe { ds_f32_to_half(x.as_ptr(), buffer.as_mut_ptr().cast(), x.len()) })?;
        Some(buffer)
    } else {
        None
    };
    let cache = rt.moe_cache.device(rt.device)?;
    let mut peer_work = if parallel {
        Some(PeerWork::begin(cache, peer_id)?)
    } else {
        None
    };
    // `DS4_EARLY_STAGE=1`: send the half-precision activation to the peer now,
    // so the copy overlaps the router and shared expert instead of following them.
    if let (Some(work), Some(xh)) = (&peer_work, &x_half_dev) {
        if early_stage() {
            rt.moe_cache.device(peer_id)?.prepare_peer(
                work.0,
                PeerStorage::EarlyInput,
                ptr::null(),
                x.len() * 2,
                0,
            )?;
            cuda(unsafe { ds_moe_peer_stage_early(work.0, xh.as_ptr().cast(), x.len() * 2) })?;
        }
    }
    // A prelaunched router for exactly this call: reuse its logits (and
    // packed routes); its read-back is already in flight.
    let prelaunched = rt
        .moe_cache
        .device(rt.device)?
        .prelaunched
        .take()
        .filter(|p| p.layer == layer && p.x_ptr == x.as_ptr() as usize && p.batch == batch);
    let had_prelaunch = prelaunched.is_some();
    let (logits, mut pre_packed) = match prelaunched {
        Some(p) => (p.logits, p.packed),
        None => (
            rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?,
            None,
        ),
    };
    if gpu_dispatch()
        && !rt.target_prefill
        && !tp2
        && E == EXPERTS
        && K == TOP_K
        && matches!(layer, Layer::Backbone(_))
        && gpu_slot_table()
    {
        if let Some(out) = forward_resident::<E, K>(
            rt,
            layer,
            &base,
            x,
            batch,
            &logits,
            &mut weighted,
            peer_id,
            parallel,
        )? {
            drop(peer_work);
            dispatch_sync(rt, "resident: outer peer end")?;
            return Ok(out);
        }
    }
    let bias = rt.weights.vector(&format!("{base}.gate.bias"))?;
    // Only router logits visit the CPU, which computes the checkpoint's top-k
    // and chooses mmap-backed expert weights for the GPU slot cache.
    let peer_table_ready = rt
        .moe_cache
        .device(peer_id)
        .map(|c| !c.slot_table.is_null())
        .unwrap_or(false);
    let cache = rt.moe_cache.device(rt.device)?;
    let parallel_router =
        cache.parallel_prefill_router && rt.target_prefill && matches!(layer, Layer::Backbone(_));
    // The GPU router pays off on TP2 chunks (−5% at 60k); on the full-slot
    // prompt path its read-back is on the critical path and tails got slower.
    let use_gpu_router = gpu_router()
        && parallel_router
        && (!cache.prompt_full_path || gpu_router_full())
        && batch >= 128
        && E == EXPERTS
        && K == TOP_K
        && cache.overlap_router;
    // Device-built descriptors: static layout (pinned hot set + cold plan),
    // GPU router, staged peer with per-token reduce, both slot tables present.
    let device_prompt = use_gpu_router
        && gpu_prompt_desc()
        && cache.prompt_full_path
        && cache.recipe_prefill
        && !tp2
        && stage_copy
        && peer_work.is_some()
        && peer_reduce()
        && cold_prompt()
        && !cold_experts().is_empty()
        && gpu_slot_table()
        && !cache.slot_table.is_null()
        && expert_stats::path().is_none()
        && peer_table_ready;
    let (routes, mut shared_out) = if use_gpu_router {
        let mut packed = match pre_packed.take() {
            Some(packed) => packed,
            None => {
                let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
                let mut packed = rt.buffer(batch * K * 2)?;
                cuda(unsafe {
                    ds_moe_route_topk(
                        logits.as_ptr(),
                        bias_dev,
                        batch as i32,
                        E as i32,
                        K as i32,
                        packed.as_mut_ptr(),
                    )
                })?;
                packed
            }
        };
        if device_prompt {
            let work = peer_work
                .take()
                .context("peer link for the device prompt path")?;
            return forward_prompt_device::<E, K>(
                rt,
                layer,
                &base,
                x,
                batch,
                &packed,
                x_half_dev.as_ref(),
                work,
                &mut weighted,
                peer_id,
            );
        }
        if !had_prelaunch {
            let cache = rt.moe_cache.device(rt.device)?;
            cache.router.start(&packed)?;
        }
        let t = crate::runtime::phase::start();
        let shared_out = shared(rt, &base, x, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
        let read = &rt.moe_cache.device(rt.device)?.router;
        let t = crate::runtime::phase::start();
        let packed_host = read.scores(batch * K * 2)?;
        crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
        let t = crate::runtime::phase::start();
        let gpu_routes = routes_from_gpu::<E, K>(packed_host, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
        if router_verify() {
            let reference = routes::<E, K>(&rt.to_host(&logits)?, &bias, batch, parallel_router)?;
            compare_routes(&gpu_routes, &reference, layer, batch);
        }
        (gpu_routes, shared_out)
    } else if cache.overlap_router {
        if !had_prelaunch {
            cache.router.start(&logits)?;
        }
        let t = crate::runtime::phase::start();
        let shared_out = shared(rt, &base, x, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
        let read = &rt.moe_cache.device(rt.device)?.router;
        let t = crate::runtime::phase::start();
        let scores = {
            let _r = crate::runtime::phase::range(c"router_wait");
            read.scores(logits.len())?
        };
        crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
        let t = crate::runtime::phase::start();
        let routes = {
            let _r = crate::runtime::phase::range(c"routes");
            routes::<E, K>(scores, &bias, batch, parallel_router)?
        };
        crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
        (routes, shared_out)
    } else {
        let routes = routes::<E, K>(&rt.to_host(&logits)?, &bias, batch, parallel_router)?;
        (routes, shared(rt, &base, x, batch)?)
    };
    if let Layer::Backbone(index) = layer {
        expert_stats::record(index, routes.iter().map(|r| r.expert), rt.target_prefill);
    }
    // The router read above waited for this device's stream, which orders
    // the previous staged collect, so its destination can be released now.
    drop(rt.moe_cache.device(rt.device)?.retired_collect.take());
    drop(rt.moe_cache.device(rt.device)?.retired_weighted.take());
    ensure!(
        shared_out.len() == x.len(),
        "shared expert output shape mismatch"
    );
    #[cfg(feature = "recipe-prefill")]
    if tp2 {
        let Layer::Backbone(index) = layer else {
            unreachable!()
        };
        tp2::dispatch(rt, index, x, &mut weighted, &mut shared_out, &routes)?;
        return Ok(shared_out);
    }
    let peer_rows;
    let primary_rows;
    let (local, remote): (&[Route], &[Route]) = if parallel {
        (primary_rows, peer_rows) = routes
            .iter()
            .copied()
            .partition::<Vec<Route>, _>(|r| primary_has(rt, layer, r.expert));
        (&primary_rows, &peer_rows)
    } else {
        (&routes, &[])
    };
    // Wide prompt batches: the peer sums its rows per token before the
    // collect, so batch x H floats cross instead of rows x H (~3x fewer).
    let reduce = stage_copy && rt.target_prefill && batch >= 128 && peer_reduce();
    let mut compact = if stage_copy && !remote.is_empty() {
        Some(rt.pooled_buffer(if reduce { batch } else { remote.len() } * HIDDEN)?)
    } else {
        None
    };
    // Prompt layers: let the collect copy run on the link's transfer stream
    // while this device's expert kernels still run (the buffer's earlier uses
    // are all behind the null stream at this point).
    if let (Some(work), Some(_)) = (&peer_work, &compact) {
        if rt.target_prefill && batch >= 128 {
            cuda(unsafe { ds_moe_peer_mark_compact(work.0) })?;
        }
    }
    if gpu_dispatch_verify() && !rt.target_prefill && E == EXPERTS && K == TOP_K && gpu_slot_table()
    {
        verify_device_build::<E, K>(
            rt,
            layer,
            &routes,
            batch,
            if parallel { 0 } else { -1 },
            false,
        )?;
    }
    let device = rt.moe_cache.device(rt.device)?;
    let cuda_graph = !rt.target_prefill && device.cuda_graph;
    let mut primary = Placement::prepare(device, layer, local, false)?;
    let report = device.metrics;
    let mut peer = if let Some(work) = &peer_work {
        let buffers = if compact.is_some() {
            let extra_rows = if reduce { batch } else { 0 };
            let half = x_half_dev
                .as_ref()
                .map_or(ptr::null(), |x| x.as_ptr().cast());
            rt.moe_cache.device(peer_id)?.prepare_peer(
                work.0,
                PeerStorage::Staging,
                half,
                if half.is_null() { x.len() } else { x.len() * 2 },
                remote.len() + extra_rows,
            )?;
            let mut buffers = PeerBuffers {
                x: ptr::null_mut(),
                output: ptr::null_mut(),
                half: x_half_dev.is_some(),
            };
            if let Some(xh) = &x_half_dev {
                let mut staged_x: *mut c_void = ptr::null_mut();
                cuda(unsafe {
                    ds_moe_peer_stage_bytes(
                        work.0,
                        xh.as_ptr().cast(),
                        x.len() * 2,
                        remote.len() + extra_rows,
                        &mut staged_x,
                        &mut buffers.output,
                    )
                })?;
                buffers.x = staged_x.cast();
            } else {
                cuda(unsafe {
                    ds_moe_peer_stage(
                        work.0,
                        x.as_ptr(),
                        x.len(),
                        remote.len() + extra_rows,
                        &mut buffers.x,
                        &mut buffers.output,
                    )
                })?;
            }
            Some(buffers)
        } else {
            None
        };
        // Staging already occupies its physical bytes before sizing expert slots.
        let mut placement = Placement::prepare(rt.moe_cache.device(peer_id)?, layer, remote, true)?;
        placement.staged = buffers;
        Some(placement)
    } else {
        None
    };
    let dispatch = Dispatch {
        weights: &rt.weights,
        layer,
        x: x.as_ptr(),
        x_half: x_half_dev
            .as_ref()
            .map_or(ptr::null(), |b| b.as_ptr().cast()),
        weighted: weighted.as_mut_ptr(),
        top_k: K,
        recipe_eligible: rt.target_prefill && batch >= 128 && matches!(layer, Layer::Backbone(_)),
        cuda_graph,
    };
    // Logical groups (fixed arithmetic boundaries) with each device's share.
    let verify = rt.verification && matches!(layer, Layer::Backbone(_));
    // Static layout + S8B: grouping does not change the arithmetic (each row's
    // expert output is one job), hot experts are pinned and cold ones go
    // through the ring, so one group per device per layer replaces ~100 small
    // ones (the profile showed the host launch-bound with the GPUs half idle).
    let whole_layer_groups = dispatch.recipe_eligible
        && rt.moe_cache.device(rt.device)?.recipe_prefill
        && cold_prompt()
        && !cold_experts().is_empty()
        && whole_groups();
    let mut plan: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
    let (mut begin, mut ni, mut pi) = (0, 0, 0);
    while begin < routes.len() {
        let (count, splits) = if whole_layer_groups {
            (routes.len() - begin, 8)
        } else {
            logical_plan(&routes[begin..], verify)
        };
        let nr = if peer.is_some() {
            routes[begin..begin + count]
                .iter()
                .filter(|r| !primary_has(rt, layer, r.expert))
                .count()
        } else {
            0
        };
        plan.push((ni, count - nr, pi, nr, splits));
        ni += count - nr;
        pi += nr;
        begin += count;
    }
    let threaded = prompt_threads() && rt.target_prefill && batch >= 128 && peer.is_some();
    let _ep_range = crate::runtime::phase::range(c"ep_groups");
    if threaded {
        // Wide prompt batches on full slots: each device stages its misses
        // and launches its groups on its own thread, so the two uploads
        // streams overlap instead of alternating on one host thread.
        let primary_id = rt.device;
        let [Some(primary_cache), Some(peer_cache)] = rt
            .moe_cache
            .devices
            .get_disjoint_mut([&primary_id, &peer_id])
        else {
            bail!("missing MoE device cache");
        };
        let peer_place = peer.as_mut().unwrap();
        let dispatch_ref = &dispatch;
        let plan_ref = &plan;
        let result = std::thread::scope(|scope| {
            let worker = std::thread::Builder::new()
                .spawn_scoped(scope, move || -> Result<()> {
                    for &(_, _, pi, nr, splits) in plan_ref {
                        peer_place.run(
                            peer_cache,
                            dispatch_ref,
                            &remote[pi..pi + nr],
                            splits,
                            true,
                        )?;
                    }
                    Ok(())
                })
                .context("starting the peer expert worker")?;
            let local_result = (|| -> Result<()> {
                for &(ni, nl, _, _, splits) in plan_ref {
                    primary.run(
                        primary_cache,
                        dispatch_ref,
                        &local[ni..ni + nl],
                        splits,
                        true,
                    )?;
                }
                Ok(())
            })();
            let peer_result = worker
                .join()
                .map_err(|_| anyhow::anyhow!("peer expert worker panicked"))?;
            local_result.and(peer_result)
        });
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        result?;
    } else {
        for &(ni, nl, pi, nr, splits) in &plan {
            if let Some(peer) = &mut peer {
                peer.run(
                    rt.moe_cache.device(peer_id)?,
                    &dispatch,
                    &remote[pi..pi + nr],
                    splits,
                    true,
                )?;
            }
            primary.run(
                rt.moe_cache.device(rt.device)?,
                &dispatch,
                &local[ni..ni + nl],
                splits,
                parallel,
            )?;
        }
    }
    let mut finished = false;
    // `DS4_Y_BF16`: the caller's fused residual expand reads a BF16 output.
    let want_y16 = std::mem::take(&mut rt.moe_y_b16);
    let mut y16: Option<Dev> = None;
    if let Some(work) = peer_work {
        let link = work.0;
        let staged_buffers = peer.as_ref().and_then(|p| p.staged);
        if reduce && !remote.is_empty() {
            if let Some(buffers) = staged_buffers {
                let _r = crate::runtime::phase::range(c"ep_reduce_collect");
                // Peer rows are in `remote` order; group them per token.
                let mut offsets = vec![0i32; batch + 1];
                for r in remote.iter() {
                    offsets[r.token + 1] += 1;
                }
                for t in 0..batch {
                    offsets[t + 1] += offsets[t];
                }
                let mut fill = offsets.clone();
                let mut ids = vec![0i32; remote.len()];
                let mut slot = vec![-1i32; batch];
                let mut zero = Vec::new();
                let fused = fused_finish();
                let mut codes = if fused { vec![0u8; batch * K] } else { Vec::new() };
                for (i, r) in remote.iter().enumerate() {
                    ids[fill[r.token] as usize] = i as i32;
                    fill[r.token] += 1;
                    let s = (r.token * K + r.rank) as i32;
                    if slot[r.token] < 0 {
                        slot[r.token] = s;
                        if fused {
                            codes[s as usize] = 1;
                        }
                    } else {
                        zero.push(s);
                        if fused {
                            codes[s as usize] = 2;
                        }
                    }
                }
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    link,
                    PeerStorage::PeerMetadata,
                    ptr::null(),
                    batch + 1 + remote.len(),
                    0,
                )?;
                rt.moe_cache.device(rt.device)?.prepare_peer(
                    link,
                    PeerStorage::PrimaryMetadata,
                    ptr::null(),
                    if fused {
                        (batch * K).div_ceil(4)
                    } else {
                        batch + zero.len()
                    },
                    0,
                )?;
                let peer_sum = unsafe { buffers.output.add(remote.len() * HIDDEN) };
                cuda(unsafe {
                    ds_moe_peer_reduce(
                        link,
                        buffers.output,
                        peer_sum,
                        batch as i32,
                        offsets.as_ptr(),
                        ids.as_ptr(),
                        remote.len() as i32,
                    )
                })?;
                work.finish()?;
                let compact = compact.as_mut().unwrap();
                if fused {
                    if want_y16 {
                        y16 = Some(rt.buffer((shared_out.len()).div_ceil(2))?);
                    }
                    cuda(unsafe {
                        ds_moe_peer_collect_finish(
                            link,
                            peer_sum,
                            batch as i32,
                            compact.as_mut_ptr(),
                            codes.as_ptr(),
                            weighted.as_ptr(),
                            shared_out.as_mut_ptr(),
                            K as i32,
                            y16.as_mut()
                                .map_or(ptr::null_mut(), |y| y.as_mut_ptr().cast()),
                        )
                    })?;
                    finished = true;
                } else {
                cuda(unsafe {
                    ds_moe_peer_collect_reduced(
                        link,
                        peer_sum,
                        batch as i32,
                        compact.as_mut_ptr(),
                        slot.as_ptr(),
                        zero.as_ptr(),
                        zero.len() as i32,
                        weighted.as_mut_ptr(),
                    )
                })?;
                }
            } else {
                work.finish()?;
            }
        } else {
            work.finish()?;
            if let (Some(compact), Some(buffers)) = (compact.as_mut(), staged_buffers) {
                let destinations: Vec<i32> = remote
                    .iter()
                    .map(|r| (r.token * K + r.rank) as i32)
                    .collect();
                cuda(unsafe {
                    ds_moe_peer_collect(
                        link,
                        buffers.output,
                        compact.as_mut_ptr(),
                        destinations.as_ptr(),
                        remote.len().try_into()?,
                        weighted.as_mut_ptr(),
                    )
                })?;
            }
        }
    }
    if let Some(compact) = compact {
        rt.moe_cache.device(primary.device)?.retired_collect = Some(compact);
    }
    if !finished {
        cuda(unsafe {
            ds_moe_finish(
                weighted.as_ptr(),
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        })?;
    }
    if report {
        let mut uploads = rt.moe_cache.device(primary.device)?.uploads - primary.uploads_before;
        let mut queries = primary.queried;
        if let Some(peer) = peer {
            uploads += rt.moe_cache.device(peer.device)?.uploads - peer.uploads_before;
            queries += peer.queried;
        }
        report_pass(rt, layer, batch, &routes, uploads, queries);
    }
    if finished {
        rt.moe_cache.device(primary.device)?.retired_weighted = Some(weighted);
    }
    if let Some(y) = y16 {
        return Ok(y);
    }
    Ok(shared_out)
}

/// `DS4_DEFER_FINISH=1`: the next sliced peer collect on this device leaves its
/// finish slices for the fused residual expand that reads the MoE output.
pub(crate) fn defer_finish() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DEFER_FINISH").as_deref() == Ok("1"))
}
pub(crate) struct DeferredFinishGuard(i32);
impl DeferredFinishGuard {
    pub(crate) fn arm(device: i32) -> Self {
        unsafe { ds_moe_defer_finish_once(device) };
        Self(device)
    }
    pub(crate) fn disarm(&self) {
        unsafe { ds_moe_defer_disarm(self.0) };
    }
}
impl Drop for DeferredFinishGuard {
    fn drop(&mut self) {
        unsafe { ds_moe_deferred_cancel(self.0) };
    }
}
/// Queue any pending deferred finish (before another reader of the output).
pub(crate) fn flush_deferred_finish(rt: &Runtime) -> Result<()> {
    cuda(unsafe { ds_moe_deferred_flush(rt.device) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use Layer::Backbone;
    #[test]
    fn encoder_preload_validates_bounds_and_tp2() {
        assert_eq!(
            encoder_preload_layers(Err(std::env::VarError::NotPresent), false).unwrap(),
            0
        );
        assert_eq!(encoder_preload_layers(Ok("0".into()), false).unwrap(), 0);
        for layers in 1..=20 {
            assert_eq!(
                encoder_preload_layers(Ok(layers.to_string()), true).unwrap(),
                layers
            );
        }
        assert!(encoder_preload_layers(Ok("1".into()), false).is_err());
        for bad in ["", "-1", "21", "all"] {
            assert!(encoder_preload_layers(Ok(bad.into()), true).is_err());
        }
    }

    #[test]
    fn cache_capacity_reclaims_headroom_and_honors_the_user_limit() {
        assert_eq!(
            DeviceCache::available_slots(5 * SLOT_BYTES, 512 << 20, 10 * SLOT_BYTES, SLOT_BYTES),
            5
        );
        assert_eq!(
            DeviceCache::available_slots(
                5 * SLOT_BYTES,
                (512 << 20) - SLOT_BYTES,
                10 * SLOT_BYTES,
                SLOT_BYTES
            ),
            4
        );
        assert_eq!(
            DeviceCache::available_slots(5 * SLOT_BYTES, 8192 << 20, 10 * SLOT_BYTES, SLOT_BYTES),
            10
        );
        assert_eq!(DeviceCache::available_slots(0, 0, 10, SLOT_BYTES), 1);
    }

    #[test]
    fn logical_job_count_survives_smaller_physical_cache_groups() {
        let routes: Vec<_> = (0..40)
            .map(|expert| Route {
                expert,
                token: expert,
                rank: 0,
                weight: 1.,
            })
            .collect();
        assert_eq!(logical_plan(&routes, false), (40, 2));
        assert_eq!(logical_plan(&routes, true), (40, 8));
        let owned: Vec<_> = routes
            .iter()
            .copied()
            .filter(|r| r.expert % 2 == 1)
            .collect();
        for limit in [1, 8, MAX_GROUP_EXPERTS] {
            let (n, _) = group_shape(&owned, limit);
            assert_eq!(n, limit.min(owned.len()));
            // An isolated physical subset would choose eight splits. Dispatch
            // uses the full group’s two splits at every VRAM/cache limit.
            assert_eq!(logical_plan(&owned[..n], false), (n, 8));
        }
    }

    #[test]
    fn cached_capacity_needs_both_resident_experts_and_sufficient_scratch() {
        let mut cache = DeviceCache::new(0).unwrap();
        let layer = Backbone(0);
        let routes = [Route {
            expert: 0,
            token: 0,
            rank: 0,
            weight: 1.,
        }];
        cache.cached_capacity = true;
        cache.scratch_bytes = usize::MAX;
        assert!(!cache.can_reuse_capacity(layer, &routes));
        cache.slots.insert(layer.full(0), (0, 1));
        assert!(cache.can_reuse_capacity(layer, &routes));
        cache.scratch_bytes = 0;
        assert!(!cache.can_reuse_capacity(layer, &routes));
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn rank_budget_only_limits_prefill_and_never_exceeds_the_shared_cap() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.limit_bytes = 4 * SLOT_BYTES;
        for limit in [
            None,
            Some(0),
            Some(RANK_SLOT_BYTES),
            Some(2 * SLOT_BYTES),
            Some(8 * SLOT_BYTES),
        ] {
            cache.prefill_limit_bytes = limit;
            assert_eq!(cache.budget_for(SLOT_BYTES), 4 * SLOT_BYTES);
            assert_eq!(
                cache.budget_for(RANK_SLOT_BYTES),
                limit.unwrap_or(4 * SLOT_BYTES).min(4 * SLOT_BYTES)
            );
        }
        assert!(expert_budget_bytes("nan", "test").is_err());
        assert!(expert_budget_bytes("-1", "test").is_err());
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn pressure_candidates_preserve_snapshot_pins_and_current_group() {
        let mut cache = DeviceCache::new(0).unwrap();
        let snapshot = Backbone(2).full(1);
        let pinned = Backbone(4).full(1);
        let current = Backbone(4).full(2);
        let idle = Backbone(6).full(1);
        cache.protect_full_layer = Some(2);
        cache.pinned.insert(pinned);
        for (age, key) in [(1, snapshot), (2, pinned), (3, idle), (5, current)] {
            cache.eviction_order.insert((0, age, key));
        }
        assert!(cache.eviction_candidate(3).map(|v| v.2) == Some(idle));
        cache.eviction_order.remove(&(0, 3, idle));
        assert!(cache.eviction_candidate(3).is_none());
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn slot_oom_reuses_only_a_fenced_matching_eligible_victim() -> Result<()> {
        let mut cache = DeviceCache::new(0)?;
        let snapshot = Backbone(2).full(0);
        let pinned = Backbone(4).full(0);
        let shard = Key(Backbone(4), 1, SlotFormat::Rank(0));
        let recent = Backbone(4).full(2);
        let old = Backbone(4).full(3);
        cache.protect_full_layer = Some(2);
        cache.pinned.insert(pinned);
        for (stamp, key) in [(1, snapshot), (2, pinned), (3, shard), (4, old), (5, recent)] {
            cache.slots.insert(key, (0, stamp));
            cache.eviction_order.insert((0, stamp, key));
            cache.resident_bytes += key.2.bytes();
        }
        let before = cache.resident_bytes;
        assert!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| anyhow::bail!("failed fence")).is_err());
        assert_eq!(cache.resident_bytes, before);
        assert!(cache.slots.contains_key(&old));
        assert_eq!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| Ok(()))?, Some(0));
        assert_eq!(cache.resident_bytes, before - SLOT_BYTES);
        assert!(!cache.slots.contains_key(&old));
        assert_eq!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| panic!("no compatible victim"))?, None);
        for key in [snapshot, pinned, recent, shard] { assert!(cache.slots.contains_key(&key)); }
        Ok(())
    }

    #[test]
    fn only_proven_malloc_exhaustion_can_end_preload_early() {
        let rejected = slot_result(2, true, "expert-slot", 1, SLOT_BYTES).unwrap_err();
        let publication = slot_result(2, false, "expert-slot", 1, SLOT_BYTES).unwrap_err();
        let upload = anyhow::Error::new(MoeCudaError(2, "upload failed".into())).context("uploading expert slot");
        assert!(rejected.is::<SlotExhausted>());
        assert!(!publication.is::<SlotExhausted>());
        assert!(!upload.is::<SlotExhausted>());
        assert!(publication.is::<MoeCudaError>());
    }

    #[test]
    fn pressure_remeasures_without_retrimming_replenished_idle_sources() -> Result<()> {
        let idle = std::cell::Cell::new(64);
        let index = std::cell::Cell::new(32);
        let (mut scratch_pass, mut index_pass) = (Some(&idle), Some(&index));
        let mut measured = 0;
        loop {
            measured += 1;
            assert!(measured <= 3);
            if reclaim_once(&mut scratch_pass, |v| Ok(v.replace(0)))? != 0 {
                idle.set(64); // Another thread returned a buffer before the next measurement.
                continue;
            }
            if reclaim_once(&mut index_pass, |v| Ok(v.replace(0)))? != 0 {
                index.set(32);
                continue;
            }
            break; // The pass can now evict eligible expert slots or return.
        }
        assert_eq!((measured, idle.get(), index.get()), (3, 64, 32));
        Ok(())
    }

    #[test]
    fn pool_growth_requires_margin_and_more_physical_bytes_after_rejected_retry() {
        let bytes = 251_658_240;
        let physical = 259_194_880;
        let first = Pressure::Pool { retry_failed: false }.target(bytes, physical);
        assert!(first > physical);
        assert_eq!(first, bytes + (64 << 20));
        assert_eq!(Pressure::Pool { retry_failed: true }.target(bytes, first), first + (64 << 20));
        assert_eq!(Pressure::Plain { reclaim: bytes }.target(bytes, physical), bytes);
    }

    #[test]
    fn failed_slot_publication_does_not_create_a_hit() {
        let mut cache = DeviceCache::new(0).unwrap();
        let layer = Backbone(2);
        let first = layer.full(1);
        let second = layer.full(2);
        let mut mirrored = HashMap::new();
        assert!(cache
            .publish_slot(first, 0, 1, |_, _, _| anyhow::bail!("table OOM"))
            .is_err());
        assert!(cache.touch(first, 2).is_none());
        assert!(cache.eviction_order.is_empty());
        for (stamp, key) in [(3, second), (4, first)] {
            cache
                .publish_slot(key, 0, stamp, |_, key, slot| {
                    mirrored.insert(key, slot);
                    Ok(())
                })
                .unwrap();
        }
        assert!(cache
            .slots
            .iter()
            .all(|(key, (slot, _))| mirrored.get(key) == Some(slot)));
        assert_eq!(cache.slots.len(), 2);
    }

    #[test]
    fn failed_promotion_publication_retains_slot_until_retry() {
        let mut cache = DeviceCache::new(0).unwrap();
        let key = Backbone(2).full(3);
        cache.promoting.push((key, 0, 0));
        cache.resident_bytes = SLOT_BYTES;
        assert!(cache.land(0, |_, _, _| anyhow::bail!("table OOM")).is_err());
        assert!(cache.slots.is_empty() && cache.eviction_order.is_empty());
        assert_eq!(cache.promoting.len(), 1);
        cache.land(0, |_, _, _| Ok(())).unwrap();
        assert!(cache.promoting.is_empty() && cache.slots.contains_key(&key));
        assert_eq!(cache.resident_bytes, SLOT_BYTES);
    }

    #[test]
    fn published_cpu_job_is_discarded_on_promotion_oom() {
        let retired = std::cell::Cell::new(0);
        let run = |promotion: Result<()>| -> Result<()> {
            let job = PublishedCpuJob {
                slot: 3,
                discard: Some(|| retired.set(retired.get() + 1)),
            };
            promotion?;
            job.complete();
            Ok(())
        };
        assert!(run(Err(anyhow::anyhow!("promotion slot OOM"))).is_err());
        assert_eq!(retired.get(), 1);
        run(Ok(())).unwrap();
        assert_eq!(retired.get(), 1);
    }

    #[test]
    fn plain_scratch_reservation_uses_the_requested_recovery_target() {
        let mib = 1 << 20;
        let size = 512 * mib;
        assert_eq!(reservation_shortfall(size, size + 1024 * mib, 640 * mib, false), 896 * mib);
        assert_eq!(reservation_shortfall(size, size, 640 * mib, false), 0);
        assert_eq!(reservation_shortfall(size, size + TRANSIENT_MARGIN, 640 * mib, false), 0);
    }

    #[test]
    fn plain_scratch_oom_retries_on_clean_exhaustion_but_preserves_eviction_errors() {
        use crate::runtime::{allocate_plain_scratch, ScratchAttempt};
        for broken_lru in [false, true] {
            let mut cache = DeviceCache::new(0).unwrap();
            let pinned = Backbone(0).full(0);
            cache.slots.insert(pinned, (0, 0));
            cache.eviction_order.insert((0, 0, pinned));
            cache.pinned.insert(pinned);
            cache.resident_bytes = SLOT_BYTES;
            if broken_lru {
                // Inject a stale eviction entry for a missing resident slot.
                let resident = Backbone(1).full(1);
                cache.slots.insert(resident, (0, 0));
                cache.eviction_order.insert((0, 0, Backbone(2).full(2)));
                cache.resident_bytes += SLOT_BYTES;
            }
            let before = (cache.resident_bytes, cache.slots.len(), cache.eviction_order.len());
            let mut mallocs = 0;
            let result = allocate_plain_scratch(true, |attempt| {
                if attempt == ScratchAttempt::Reservation {
                    assert!(cache.evict_reservation_slot(true)?.is_none());
                }
                mallocs += 1;
                Ok(if attempt == ScratchAttempt::Initial { 2 } else { 0 })
            });
            if broken_lru {
                assert_eq!(result.unwrap_err().to_string(), "missing LRU slot");
                assert_eq!(mallocs, 1);
            } else {
                result.unwrap();
                assert_eq!(mallocs, 2);
            }
            assert_eq!((cache.resident_bytes, cache.slots.len(), cache.eviction_order.len()), before);
        }
    }

    #[test]
    fn scratch_trace_counts_only_evictable_resident_experts_on_the_target_device() {
        let mut moe = MoeCache::default();
        let cache = moe.device(0).unwrap();
        for i in 0..3 {
            let key = Backbone(i).full(i);
            cache.slots.insert(key, (0, 0));
            cache.eviction_order.insert((0, 0, key));
            cache.resident_bytes += SLOT_BYTES;
        }
        cache.pinned.insert(Backbone(0).full(0));
        #[cfg(feature = "recipe-prefill")]
        { cache.protect_full_layer = Some(1); }
        let evictable = if cfg!(feature = "recipe-prefill") { 1 } else { 2 };
        assert_eq!(moe.scratch_expert_usage(0), (3, 3 * SLOT_BYTES, evictable, evictable * SLOT_BYTES));
        // promote_after charges the allocated slot as soon as the copy is submitted.
        // land publishes the slot without charging those bytes a second time.
        let cache = moe.device(0).unwrap();
        cache.promoting.push((Backbone(3).full(3), 0, 0));
        cache.resident_bytes += SLOT_BYTES;
        assert_eq!(moe.scratch_expert_usage(0), (4, 4 * SLOT_BYTES, evictable, evictable * SLOT_BYTES));
        moe.device(0).unwrap().land(0, |_, _, _| Ok(())).unwrap();
        assert_eq!(moe.scratch_expert_usage(0), (4, 4 * SLOT_BYTES, evictable + 1, (evictable + 1) * SLOT_BYTES));
        assert_eq!(moe.scratch_expert_usage(1), (0, 0, 0, 0));
    }

    #[test]
    fn pooled_preallocation_uses_available_slack_without_a_physical_margin() {
        let mib = 1 << 20;
        let wanted = 64 * mib;
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, (32 + 512) * mib, true), 0);
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, wanted, true), 0);
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, 32 * mib, false), 96 * mib);
    }

    #[test]
    fn failed_pressure_drain_suppresses_allocation_retry() {
        let mut attempts = 0;
        let result = retry_allocation(
            || {
                attempts += 1;
                CUDA_ERROR_MEMORY_ALLOCATION
            },
            || anyhow::bail!("deferred cudaFree failed"),
        );
        assert_eq!(result.unwrap_err().to_string(), "deferred cudaFree failed");
        assert_eq!(attempts, 1);
    }

    #[derive(Default)]
    struct FakePressure {
        free: usize,
        slots: usize,
        slot_bytes: usize,
        scratch: usize,
        arena: usize,
        log: Vec<&'static str>,
    }
    impl PressureSteps for FakePressure {
        fn measure(&mut self) -> Result<usize> {
            Ok(self.free)
        }
        fn trim_scratch(&mut self) -> Result<usize> {
            self.log.push("scratch");
            self.free += self.scratch;
            Ok(std::mem::take(&mut self.scratch))
        }
        fn trim_index(&mut self) -> Result<usize> {
            self.log.push("index");
            Ok(0)
        }
        fn release_arena(&mut self) -> Result<usize> {
            self.log.push("arena");
            self.free += self.arena;
            Ok(std::mem::take(&mut self.arena))
        }
        fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()> {
            self.log.push("evict");
            let mut released = 0;
            for _ in 0..8.min(*remaining) {
                if self.slots == 0 {
                    *remaining = 0;
                    break;
                }
                self.slots -= 1;
                *remaining -= 1;
                self.free += self.slot_bytes;
                released += self.slot_bytes;
                if released >= needed {
                    break;
                }
            }
            Ok(())
        }
    }

    fn pressure(mut steps: FakePressure, target: usize) -> (FakePressure, usize) {
        let (mut first, mut last) = (None, 0);
        let remaining = steps.slots;
        run_pressure(&mut steps, remaining, |_| target, &mut first, &mut last).unwrap();
        (steps, last)
    }

    #[test]
    fn pressure_releases_the_decode_arena_only_after_expert_slots_run_out() {
        // Slots cannot cover the target: every slot goes first, then the arena.
        let (s, free) = pressure(FakePressure { slots: 10, slot_bytes: 10, scratch: 5, arena: 1000, ..Default::default() }, 500);
        assert_eq!(s.slots, 0);
        let arena_at = s.log.iter().position(|&l| l == "arena").unwrap();
        assert!(s.log[..arena_at].iter().filter(|&&l| l == "evict").count() >= 2);
        assert!(!s.log[arena_at..].contains(&"evict"));
        assert_eq!(s.log.iter().filter(|&&l| l == "arena").count(), 1);
        assert_eq!(free, 5 + 100 + 1000);
        // Slots suffice: the arena is never touched.
        let (s, _) = pressure(FakePressure { slots: 50, slot_bytes: 10, arena: 1000, ..Default::default() }, 200);
        assert!(!s.log.contains(&"arena") && s.arena == 1000);
        // No slots at all: idle scratch and index first, then the arena.
        let (s, free) = pressure(FakePressure { scratch: 5, arena: 7, ..Default::default() }, 100);
        assert_eq!(s.log, ["scratch", "index", "arena"]);
        assert_eq!(free, 12, "still short: the pass ends after the single arena release");
        // Enough after the scratch trim: nothing else runs.
        let (s, _) = pressure(FakePressure { scratch: 100, arena: 7, slots: 3, slot_bytes: 1, ..Default::default() }, 50);
        assert_eq!(s.log, ["scratch"]);
    }

    #[test]
    fn allocation_retry_only_handles_oom_once() {
        for (codes, calls, recoveries) in [
            ([0, 0], 1, 0),
            ([1, 0], 1, 0),
            ([2, 0], 2, 1),
            ([2, 2], 2, 1),
        ] {
            let (mut attempts, mut recovered) = (0, 0);
            let result = retry_allocation(
                || {
                    attempts += 1;
                    codes[attempts - 1]
                },
                || {
                    recovered += 1;
                    Ok(())
                },
            );
            assert_eq!((attempts, recovered), (calls, recoveries));
            assert_eq!(result.is_ok(), codes[calls - 1] == 0);
        }
    }

    #[test]
    fn cached_hits_protect_their_slot_during_eviction() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = None;
        cache.resident_bytes = 3 * SLOT_BYTES;
        // Null entries need no CUDA allocation. Exercise the same ordering
        // that protects experts collected for a pending group kernel.
        for i in 0..3 {
            cache.slots.insert(Backbone(2).full(i), (0, i as u64));
            cache
                .eviction_order
                .insert((0, i as u64, Backbone(2).full(i)));
        }
        assert_eq!(cache.touch(Backbone(2).full(0), 3), Some(0));
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&Backbone(2).full(1)));
        assert!(cache.slots.contains_key(&Backbone(2).full(0)));
        assert!(cache.slots.contains_key(&Backbone(2).full(2)));
    }

    #[test]
    fn lfu_preserves_group_slots_and_breaks_frequency_ties_by_recency() {
        let mut cache = DeviceCache::new(0).unwrap();
        let keys = [
            Backbone(39).full(383),
            Layer::Draft(0).full(0),
            Layer::Draft(2).full(127),
        ];
        let mut frequency = vec![0; EXPERT_KEYS].into_boxed_slice();
        for (i, key) in keys.iter().copied().enumerate() {
            cache.slots.insert(key, (0, i as u64 + 1));
            frequency[frequency_index(key)] = [8, 8, 1][i];
            cache
                .eviction_order
                .insert(([8, 8, 1][i], i as u64 + 1, key));
        }
        cache.frequencies = Some(frequency);
        cache.resident_bytes = 3 * SLOT_BYTES;
        assert_eq!(cache.touch(keys[2], 4), Some(0));
        cache.evict_slot(3).unwrap();
        assert!(!cache.slots.contains_key(&keys[0]));
        assert!(cache.slots.contains_key(&keys[2]));
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&keys[2]));
        assert_eq!(
            cache.frequencies.as_ref().unwrap()[frequency_index(keys[2])],
            2
        );
        assert!(cache.evict_slot(0).is_err());
        assert_eq!(cache.slots.len(), 1);
    }

    #[test]
    fn counting_sort_matches_expert_token_order() {
        use rand::{seq::index::sample, Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for batch in [1, 31, 500, 8192] {
            // Token-major routes with distinct experts per token, as scored.
            let routes: Vec<Route> = (0..batch)
                .flat_map(|token| {
                    let experts = sample(&mut rng, EXPERTS, TOP_K).into_vec();
                    let weights: Vec<f32> = (0..TOP_K).map(|_| rng.gen()).collect();
                    experts
                        .into_iter()
                        .zip(weights)
                        .map(move |(expert, weight)| Route {
                            expert,
                            token,
                            rank: 0,
                            weight,
                        })
                })
                .collect();
            let mut reference = routes.clone();
            reference.sort_unstable_by_key(|r| (r.expert, r.token));
            assert_eq!(sort_by_expert::<EXPERTS>(routes), reference);
        }
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn prompt_shards_displace_full_slots_below_their_share() {
        let shard = Key(Backbone(3), 7, SlotFormat::Rank(0));
        let full = Backbone(3).full(9);
        let setup = |share: f64| {
            let mut cache = DeviceCache::new(0).unwrap();
            // The full slot is decode-hot; the prompt shard is cold.
            for (key, count, age) in [(shard, 1, 1), (full, 50, 2)] {
                cache.slots.insert(key, (0, age));
                cache.eviction_order.insert((count, age, key));
            }
            cache.resident_bytes = SLOT_BYTES + RANK_SLOT_BYTES;
            cache.rank_bytes = RANK_SLOT_BYTES;
            cache.decoding = false;
            cache.prefill_shard_share = share;
            cache.prompt_remaining = usize::MAX;
            cache
        };
        let mut below = setup(0.7);
        below.evict_slot(u64::MAX).unwrap();
        assert!(!below.slots.contains_key(&full) && below.slots.contains_key(&shard));
        assert_eq!(below.rank_bytes, RANK_SLOT_BYTES);
        let mut short = setup(0.7);
        short.prompt_remaining = 8192;
        short.evict_slot(u64::MAX).unwrap();
        assert!(!short.slots.contains_key(&shard) && short.slots.contains_key(&full));
        let mut busy = setup(0.7);
        busy.decoders_active = true;
        busy.evict_slot(u64::MAX).unwrap();
        assert!(!busy.slots.contains_key(&shard) && busy.slots.contains_key(&full));
        let mut plain = setup(0.0);
        plain.evict_slot(u64::MAX).unwrap();
        assert!(!plain.slots.contains_key(&shard) && plain.slots.contains_key(&full));
        assert_eq!(plain.rank_bytes, 0);
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn decode_misses_evict_prompt_shards_before_full_slots() {
        let mut cache = DeviceCache::new(0).unwrap();
        let shard = Key(Backbone(3), 7, SlotFormat::Rank(0));
        let full = Backbone(3).full(9);
        // The shard inherited a decode-hot count; the full slot is colder.
        for (key, count, age) in [(shard, 50, 1), (full, 2, 2)] {
            cache.slots.insert(key, (0, age));
            cache.eviction_order.insert((count, age, key));
        }
        cache.resident_bytes = SLOT_BYTES + RANK_SLOT_BYTES;
        cache.decoding = false;
        let mut prompt = DeviceCache::new(0).unwrap();
        prompt.slots = cache.slots.clone();
        prompt.eviction_order = cache.eviction_order.clone();
        prompt.resident_bytes = cache.resident_bytes;
        prompt.evict_slot(u64::MAX).unwrap();
        assert!(
            !prompt.slots.contains_key(&full),
            "prompt keeps plain LFU order"
        );
        cache.decoding = true;
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&shard));
        assert!(cache.slots.contains_key(&full));
        // A shard pinned by the current group is skipped like any other slot.
        cache.slots.insert(shard, (0, 9));
        cache.eviction_order.insert((50, 9, shard));
        cache.evict_slot(5).unwrap();
        assert!(!cache.slots.contains_key(&full));
        assert!(cache.slots.contains_key(&shard));
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn ranked_eviction_matches_reference_with_shared_expert_formats() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        let mut seed = 17_u32;
        for stamp in 1..=4000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let format = [SlotFormat::Full, SlotFormat::Rank(0), SlotFormat::Rank(1)]
                [(seed >> 16) as usize % 3];
            let key = Key(Backbone(2), (seed >> 8) as usize % 24, format);
            if cache.touch(key, stamp).is_none() {
                cache.record_access(key, None, stamp);
                cache.slots.insert(key, (0, stamp));
                cache.resident_bytes += format.bytes();
            }
            if stamp % 3 == 0 {
                let cutoff = stamp.saturating_sub(8);
                let reference = cache
                    .slots
                    .iter()
                    .filter(|(_, (_, age))| *age <= cutoff)
                    .min_by_key(|(k, (_, age))| {
                        (
                            cache.frequencies.as_ref().unwrap()[frequency_index(**k)],
                            *age,
                        )
                    })
                    .map(|(key, _)| *key);
                assert_eq!(cache.evict_slot(cutoff).is_ok(), reference.is_some());
                if let Some(key) = reference {
                    assert!(!cache.slots.contains_key(&key));
                }
            }
            assert_eq!(cache.slots.len(), cache.eviction_order.len());
        }
    }

    #[test]
    #[ignore = "needs DS4_TEST_CUDA_DEVICE and the EXL3 checkpoint"]
    fn real_checkpoint_eviction_and_reload() -> Result<()> {
        unsafe extern "C" {
            fn ds_set_device(device: i32) -> i32;
        }
        let device = std::env::var("DS4_TEST_CUDA_DEVICE")?.parse()?;
        ensure!(
            unsafe { ds_set_device(device) } == 0,
            "cannot select test device"
        );
        let root = std::env::var("DS4_TEST_PACK")
            .unwrap_or_else(|_| "/mnt/models/dsv41-flash-exl3".into());
        let weights = Weights::open(std::path::Path::new(&root))?;
        let x = (0..HIDDEN)
            .map(|i| (i as f32 * 0.3).sin())
            .collect::<Vec<_>>();
        let run = |cache: &mut DeviceCache, expert| -> Result<Vec<f32>> {
            let slot = cache.acquire(&weights, Backbone(0).full(expert), 2, u64::MAX)?;
            let mut y = vec![0.; HIDDEN];
            let job = Job {
                expert: slot,
                begin: 0,
                count: 1,
            };
            let mut scratch = cache.scratch as *mut c_void;
            let status = unsafe {
                ds_moe_run(
                    &mut scratch,
                    &mut cache.scratch_bytes,
                    &job,
                    1,
                    &slot,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    1,
                )
            };
            cache.scratch = scratch as usize;
            cuda(status)?;
            Ok(y)
        };
        for lfu in [false, true] {
            let mut cache = DeviceCache::new(device)?;
            cache.frequencies = lfu.then(|| vec![0; EXPERT_KEYS].into_boxed_slice());
            let first = run(&mut cache, 0)?;
            let second = run(&mut cache, 1)?;
            let first_slot = cache.slots[&Backbone(0).full(0)].0;
            let second_slot = cache.slots[&Backbone(0).full(1)].0;
            assert_eq!(first, run(&mut cache, 0)?);
            let _ = run(&mut cache, 2)?;
            assert!(!cache.slots.contains_key(&Backbone(0).full(1)));
            assert_eq!(cache.slots[&Backbone(0).full(2)].0, second_slot);
            assert_eq!(second, run(&mut cache, 1)?);
            let expected = if lfu { second_slot } else { first_slot };
            assert_eq!(cache.slots[&Backbone(0).full(1)].0, expected);
            assert!(cache
                .slots
                .contains_key(&Backbone(0).full(if lfu { 0 } else { 2 })));
            assert_eq!(cache.slots.len(), 2);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and both inference GPUs in CUDA_VISIBLE_DEVICES"]
    fn peer_experts_match_single_device_in_both_directions() -> Result<()> {
        ensure!(
            std::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&std::env::var("DS4_TEST_PACK")?),
            [0, 1],
        )?;
        let batch = 3;
        let input: Vec<_> = (0..batch * HIDDEN)
            .map(|i| (i as f32 * 0.057).cos())
            .collect();
        for layer in [Layer::Backbone(0), Layer::Draft(2)] {
            rt.layer(if matches!(layer, Layer::Backbone(_)) {
                0
            } else {
                39
            })?;
            let xs = [rt.to_device(&input[..HIDDEN])?, rt.to_device(&input)?];
            rt.verification = matches!(layer, Layer::Backbone(_));
            let mut baseline = vec![];
            for (parallel, staged) in [(false, false), (true, false), (true, true)] {
                rt.moe_cache = MoeCache::default();
                let cache = rt.moe_cache.device(rt.device)?;
                cache.parallel = parallel;
                cache.parallel_draft = true;
                cache.staged = staged;
                cache.fused = true;
                cache.limit_bytes = 2 * SLOT_BYTES; // force slot reuse while remote kernels hold the old data
                let peer = rt.peer_device();
                rt.moe_cache.device(peer)?.limit_bytes = 2 * SLOT_BYTES;
                for (index, x) in [&xs[0], &xs[1], &xs[1]].into_iter().enumerate() {
                    let batch = x.len() / HIDDEN;
                    let y = match layer {
                        Layer::Backbone(n) => forward_dev(&mut rt, n, x, batch)?,
                        Layer::Draft(n) => draft_forward(&mut rt, n, x, batch)?,
                    };
                    let actual: Vec<_> = rt.to_host(&y)?.into_iter().map(f32::to_bits).collect();
                    if parallel {
                        assert_eq!(actual, baseline[index]);
                    } else {
                        baseline.push(actual);
                    }
                }
                if parallel {
                    for (device, cache) in &rt.moe_cache.devices {
                        assert!(!cache.slots.is_empty());
                        assert!(cache
                            .slots
                            .keys()
                            .all(|&Key(_, e, _)| on_primary(e) == (*device == rt.device)));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and both inference GPUs in CUDA_VISIBLE_DEVICES"]
    fn peer_staging_boundary_preserves_expert_outputs() -> Result<()> {
        let mut rt = Runtime::open(
            std::path::Path::new(&std::env::var("DS4_TEST_PACK")?),
            [0, 1],
        )?;
        let input: Vec<_> = (0..129 * HIDDEN)
            .map(|i| (i as f32 * 0.057).cos())
            .collect();
        for layer in [0, 20] {
            rt.layer(layer)?;
            for (batch, prefill, expect_staged) in
                [(128, true, true), (129, true, false), (129, false, true)]
            {
                rt.target_prefill = prefill;
                let x = rt.to_device(&input[..batch * HIDDEN])?;
                let mut expected = Vec::new();
                for parallel in [false, true] {
                    rt.moe_cache = MoeCache::default();
                    let primary = rt.device;
                    let peer = rt.peer_device();
                    {
                        let cache = rt.moe_cache.device(primary)?;
                        cache.parallel = parallel;
                        cache.staged = true;
                        cache.fused = true;
                    }
                    let y = forward_dev(&mut rt, layer, &x, batch)?;
                    let actual: Vec<_> = rt.to_host(&y)?.into_iter().map(f32::to_bits).collect();
                    if parallel {
                        assert!(!rt.moe_cache.device(peer)?.slots.is_empty());
                        let link = rt.moe_cache.device(primary)?.peer_link;
                        assert!(!link.is_null());
                        assert_eq!(unsafe { ds_moe_peer_capacity(link) } > 0, expect_staged);
                        assert_eq!(actual, expected);
                    } else {
                        expected = actual;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn draft_routes_keep_expert_major_sums_for_each_token() {
        let mut logits = vec![0.; 2 * DRAFT_EXPERTS];
        for (token, picked) in [[24, 78, 40], [78, 11, 91]].iter().enumerate() {
            for (rank, &expert) in picked.iter().enumerate() {
                logits[token * DRAFT_EXPERTS + expert] = 10. - rank as f32;
            }
        }
        let routes =
            routes::<DRAFT_EXPERTS, DRAFT_TOP_K>(&logits, &[0.; DRAFT_EXPERTS], 2, false).unwrap();
        let rows: Vec<_> = routes.iter().map(|r| (r.expert, r.token, r.rank)).collect();
        assert_eq!(
            rows,
            [
                (11, 1, 0),
                (24, 0, 0),
                (40, 0, 1),
                (78, 0, 2),
                (78, 1, 1),
                (91, 1, 2)
            ]
        );
    }

    #[test]
    fn parallel_prefill_router_preserves_every_assignment() {
        let rows = 131;
        let logits: Vec<f32> = (0..rows * EXPERTS)
            .map(|i| ((i * 29 + i / EXPERTS) % 37) as f32 / 5. - 3.)
            .collect();
        let bias: Vec<f32> = (0..EXPERTS).map(|i| (i % 7) as f32 * 0.01).collect();
        let serial = routes::<EXPERTS, TOP_K>(&logits, &bias, rows, false).unwrap();
        assert_eq!(
            serial,
            routes::<EXPERTS, TOP_K>(&logits, &bias, rows, true).unwrap()
        );
    }

    #[test]
    fn wide_router_upper_bounds_preserve_every_expert_and_weight() {
        let table = router_upper_scores();
        for prefix in 0..=u16::MAX {
            for tail in [0, 1, 127, 0x4000, 0x8000, 0xfffe, 0xffff] {
                let x = f32::from_bits((u32::from(prefix) << 16) | tail);
                if x.is_finite() {
                    let score = (x.max(0.) + (-x.abs()).exp().ln_1p()).sqrt();
                    assert!(score <= table[prefix as usize], "bound failed at {x}");
                }
            }
        }
        let mut seed = 19_u32;
        let input: Vec<_> = (0..EXPERTS * 257)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 13 == 0 {
                    0.
                } else {
                    (seed as i32 as f32) / 178329821.
                }
            })
            .collect();
        let bias: Vec<_> = (0..EXPERTS).map(|i| (i % 23) as f32 / 31. - 0.3).collect();
        let reference = route_rows::<EXPERTS, TOP_K>(&input, &bias, 257, false, false).unwrap();
        assert_eq!(
            reference,
            route_rows::<EXPERTS, TOP_K>(&input, &bias, 257, true, true).unwrap()
        );
    }

    #[test]
    fn correction_bias_selects_experts_but_does_not_weight_them() {
        let mut bias = vec![0.0; EXPERTS];
        bias[300] = 2.0;
        let mut logits = vec![0.0; EXPERTS];
        logits[42] = 2.0;
        let selected = routes::<EXPERTS, TOP_K>(&logits, &bias, 1, false).unwrap();
        assert_eq!(
            selected.iter().map(|r| r.expert).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 42, 300]
        );
        assert!((selected.iter().map(|r| r.weight).sum::<f32>() - 1.5).abs() < 1e-6);
        assert_eq!(selected[0].weight, selected[5].weight);
        assert!(selected[4].weight > selected[5].weight);
    }

    /// Eviction choices and slot assignments on a canned decode-like
    /// sequence (hits, misses with evictions under group protection, pinned
    /// keys, and with recipe-prefill rank siblings sharing the expert's
    /// count) follow an independent reference model of the LFU order:
    /// the victim is the evictable resident key with the smallest
    /// (count, stamp, key) whose stamp predates the group. Guards the
    /// `KeyMap` hasher swap and any later restructuring of the order.
    #[test]
    fn lfu_eviction_sequence_matches_reference_model() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        cache.rank_first = false;
        let mut counts = vec![0u64; EXPERT_KEYS];
        let mut model: std::collections::BTreeMap<Key, (usize, u64)> = Default::default();
        let mut pinned = std::collections::BTreeSet::new();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let capacity = 48usize;
        let mut next_slot = 0x1000usize;
        let mut victims = Vec::new();
        let mut model_victims = Vec::new();
        for _ in 0..12 {
            let key = Backbone(next(4) as usize).full(next(64) as usize);
            if pinned.insert(key) {
                cache.pinned.insert(key);
            }
        }
        for step in 0..3000 {
            let layer = Backbone((step % 4) as usize);
            // One group per "layer": a handful of distinct routed experts.
            let mut experts: Vec<usize> = (0..6).map(|_| next(64) as usize).collect();
            experts.sort_unstable();
            experts.dedup();
            let group_start = cache.clock;
            for expert in experts {
                #[cfg(feature = "recipe-prefill")]
                let key = if step % 7 == 3 { Key(layer, expert, SlotFormat::Rank((step % 2) as u8)) } else { layer.full(expert) };
                #[cfg(not(feature = "recipe-prefill"))]
                let key = layer.full(expert);
                cache.clock += 1;
                let stamp = cache.clock;
                let hit = cache.touch(key, stamp);
                let model_hit = model.get_mut(&key).map(|e| {
                    e.1 = stamp;
                    e.0
                });
                assert_eq!(hit, model_hit, "hit/miss and slot of {step}");
                if hit.is_some() {
                    counts[frequency_index(key)] += 1;
                    continue;
                }
                let mut reuse = None;
                while model.len() >= capacity {
                    let victim = model
                        .iter()
                        .filter(|(k, &(_, age))| age <= group_start && !pinned.contains(*k))
                        .min_by_key(|(k, &(_, age))| (counts[frequency_index(**k)], age, **k))
                        .map(|(k, _)| *k);
                    let Some(victim) = victim else { break };
                    model_victims.push(victim);
                    let slot = model.remove(&victim).unwrap().0;
                    reuse.get_or_insert(slot);
                    let (got, _) = cache.evict_slot(group_start).unwrap();
                    assert_eq!(got, slot, "victim of {step}");
                    assert!(!cache.slots.contains_key(&victim), "victim of {step}");
                    victims.push(got);
                }
                // The miss counts once the slot is published.
                counts[frequency_index(key)] += 1;
                let slot = reuse.unwrap_or_else(|| {
                    next_slot += 1;
                    next_slot
                });
                cache
                    .publish_slot(key, slot, stamp, |_, _, _| Ok(()))
                    .unwrap();
                cache.resident_bytes += key.2.bytes();
                model.insert(key, (slot, stamp));
            }
            assert_eq!(cache.slots.len(), model.len());
        }
        assert!(model_victims.len() > 500, "the sequence must evict ({})", model_victims.len());
        // Slots freed by the cache match the model's victims' slots in order.
        assert_eq!(victims.len(), model_victims.len());
        for (key, &(slot, age)) in &model {
            assert_eq!(cache.slots.get(key), Some(&(slot, age)));
        }
        for key in &pinned {
            assert!(!cache.eviction_order.iter().any(|e| e.2 == *key));
        }
        // Fake slot addresses: nothing to free on drop.
        cache.slots.clear();
    }

    #[test]
    fn slot_table_batch_launches_queued_updates_in_order() {
        let mut cache = DeviceCache::new(0).unwrap();
        // Off by default: begin leaves the immediate path selected.
        cache.begin_table_batch();
        assert!(!cache.table_batch);
        let _fake = fake_table::enable(0);
        // Nothing queued: ending a batch launches nothing.
        cache.end_table_batch().unwrap();
        assert!(fake_table::launches().is_empty());
        cache.table_batch = true;
        let updates = [(7, 0x1000u64), (9, 0x2000), (7, 0), (11, 0x1000), (9, 0)];
        for &(index, value) in &updates {
            cache.table_update(index, value).unwrap();
        }
        assert!(fake_table::launches().is_empty(), "queued, not launched");
        cache.end_table_batch().unwrap();
        assert_eq!(fake_table::launches(), vec![updates.to_vec()]);
        assert!(!cache.table_batch && cache.table_pending.is_empty());
    }

    #[test]
    fn slot_table_batch_retries_a_failed_launch_once() {
        let mut cache = DeviceCache::new(0).unwrap();
        let _fake = fake_table::enable(1);
        cache.table_batch = true;
        let updates = [(3, 0x3000u64), (3, 0), (4, 0x3000)];
        for &(index, value) in &updates {
            cache.table_update(index, value).unwrap();
        }
        cache.end_table_batch().unwrap();
        // The failed launch is not logged; the retry carries every update.
        assert_eq!(fake_table::launches(), vec![updates.to_vec()]);
        assert!(cache.table_pending.is_empty());
    }

    #[test]
    fn slot_table_batch_second_failure_is_fatal() {
        let mut cache = DeviceCache::new(0).unwrap();
        let _fake = fake_table::enable(2);
        cache.table_batch = true;
        cache.table_update(5, 0x5000).unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cache.end_table_batch()));
        let message = outcome.expect_err("two failed launches must not return");
        let text = message
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(text.contains("failed twice"), "{text}");
        assert!(fake_table::launches().is_empty());
    }

    /// Device check of `DS4_SLOT_TABLE_BATCH`: after a batched layer that
    /// evicts and uploads, the device table equals the host map (no
    /// mismatches), and before the flush it did not. Run (GPU agent):
    /// DS4_GPU_SLOT_TABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_slot_table_batch_matches_host_map -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device and DS4_GPU_SLOT_TABLE=1"]
    fn cuda_slot_table_batch_matches_host_map() -> Result<()> {
        ensure!(gpu_slot_table(), "set DS4_GPU_SLOT_TABLE=1");
        cuda(unsafe { cudaSetDevice(0) })?;
        let mut cache = DeviceCache::new(0)?;
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        let result = slot_table_batch_on_device(&mut cache);
        // Fake slot addresses must never reach `ds_slot_free` on drop.
        cache.slots.clear();
        result
    }

    fn slot_table_batch_on_device(cache: &mut DeviceCache) -> Result<()> {
        let layer = Backbone(3);
        // Fake slot addresses: the table only stores pointers.
        let slot = |i: usize| 0x7000_0000usize + i * 0x1000;
        for i in 0..8 {
            cache.clock += 1;
            let stamp = cache.clock;
            cache.publish_slot(layer.full(i), slot(i), stamp, DeviceCache::mirror_slot)?;
            cache.resident_bytes += SLOT_BYTES;
        }
        cuda(unsafe { cudaDeviceSynchronize() })?;
        ensure!(cache.slot_table_mismatches()? == (8, 0), "immediate mirror");
        // One batched layer: three evictions (LFU order) and three uploads,
        // one of them into an evicted slot's address.
        cache.table_batch = true;
        let group_start = cache.clock;
        let mut freed = Vec::new();
        for _ in 0..3 {
            freed.push(cache.evict_slot(group_start)?.0);
        }
        for (n, expert) in [20usize, 21, 22].into_iter().enumerate() {
            cache.clock += 1;
            let stamp = cache.clock;
            let address = if n == 0 { freed[0] } else { slot(expert) };
            cache.publish_slot(layer.full(expert), address, stamp, DeviceCache::mirror_slot)?;
            cache.resident_bytes += SLOT_BYTES;
        }
        ensure!(cache.table_pending.len() == 6, "six queued updates");
        cuda(unsafe { cudaDeviceSynchronize() })?;
        let (_, before) = cache.slot_table_mismatches()?;
        ensure!(before > 0, "updates were applied before the flush");
        cache.end_table_batch()?;
        cuda(unsafe { cudaDeviceSynchronize() })?;
        let (resident, mismatched) = cache.slot_table_mismatches()?;
        ensure!((resident, mismatched) == (8, 0), "after flush: {resident} resident, {mismatched} mismatched");
        Ok(())
    }

    /// CPU cost of the resident decode hit path (`acquire` on a resident
    /// key: LFU touch, sibling updates, eviction-order maintenance) and of an
    /// eviction-candidate search, at production-like cache sizes. Run with
    /// `cargo test --release ... acquire_host_bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn acquire_host_bench() {
        let pinned_n: usize = std::env::var("BENCH_PINNED").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let evictable_n: usize = std::env::var("BENCH_EVICTABLE").ok().and_then(|v| v.parse().ok()).unwrap_or(1200);
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        // Deterministic spread of resident keys over the 40 backbone layers.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut resident = Vec::new();
        while resident.len() < pinned_n + evictable_n {
            let key = Backbone((next() % 40) as usize).full((next() % EXPERTS as u64) as usize);
            if cache.slots.contains_key(&key) {
                continue;
            }
            cache.clock += 1;
            let stamp = cache.clock;
            if resident.len() < pinned_n {
                cache.pinned.insert(key);
            }
            cache.publish_slot(key, 0, stamp, |_, _, _| Ok(())).unwrap();
            resident.push(key);
        }
        let steps = 200;
        let per_layer = 60;
        let by_layer: Vec<Vec<Key>> = (0..40)
            .map(|layer| {
                resident
                    .iter()
                    .filter(|k| k.0 == Backbone(layer))
                    .take(per_layer)
                    .copied()
                    .collect()
            })
            .collect();
        let start = std::time::Instant::now();
        let mut touches = 0usize;
        for _ in 0..steps {
            for keys in &by_layer {
                for &key in keys {
                    cache.clock += 1;
                    let stamp = cache.clock;
                    assert!(cache.touch(key, stamp).is_some());
                    touches += 1;
                }
            }
        }
        let touch_ns = start.elapsed().as_nanos() as f64 / touches as f64;
        let start = std::time::Instant::now();
        let searches = 2000;
        let mut found = 0;
        for _ in 0..searches {
            found += usize::from(cache.eviction_candidate(cache.clock / 2).is_some());
        }
        let search_ns = start.elapsed().as_nanos() as f64 / searches as f64;
        // Route bookkeeping of one decode layer at the 404k coding shape
        // (~41 verified rows x top-6): decode, order, split by owner, unique.
        let rows = 41;
        let packed: Vec<f32> = (0..rows * TOP_K)
            .flat_map(|i| [f32::from_bits(((i * 131 + i / 6 * 17) % EXPERTS) as u32), 0.1])
            .collect();
        let layers = 20_000;
        let start = std::time::Instant::now();
        let mut unique_total = 0;
        for _ in 0..layers {
            let routes = routes_from_gpu::<EXPERTS, TOP_K>(std::hint::black_box(&packed), rows).unwrap();
            let (local, remote): (Vec<&Route>, Vec<&Route>) = routes.iter().partition(|r| on_primary(r.expert));
            for part in [&local, &remote] {
                let mut e: Vec<usize> = part.iter().map(|r| r.expert).collect();
                e.sort_unstable();
                e.dedup();
                unique_total += e.len();
            }
        }
        let route_ns = start.elapsed().as_nanos() as f64 / layers as f64;
        eprintln!(
            "acquire_host_bench: pinned {pinned_n} evictable {evictable_n}: touch {touch_ns:.0} ns/hit ({touches} hits), eviction search {search_ns:.0} ns ({found}/{searches} found), order {}; route bookkeeping {route_ns:.0} ns/layer ({} unique experts/layer)",
            cache.eviction_order.len(),
            unique_total / layers
        );
    }
}
