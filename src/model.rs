use crate::{
    attention::AttentionState,
    draft::{self, DraftInput, DraftState},
    engram::Engram,
    prefix::{PrefixCache, PREFIX_BLOCK_TOKENS},
    restore_timing::{timed, Host},
    runtime::{Dev, Runtime},
    swap::{SwapHandle, SwapStore},
};
use anyhow::{bail, ensure, Context, Result};
use rand::{rngs::StdRng, RngCore, SeedableRng};
use std::{path::Path, sync::Arc};
use tokenizers::Tokenizer;

#[path = "batch.rs"]
pub(crate) mod batch;
#[path = "prompt_lookup.rs"]
mod prompt_lookup;
#[path = "residual.rs"]
pub(crate) mod residual;

pub const DIM: usize = 5120;
#[cfg(test)]
#[inline(always)]
pub fn bf(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

struct Target {
    logits: Option<Dev>,
    features: Option<Dev>,
}

pub(crate) fn spec_k() -> Result<usize> {
    let mode = std::env::var("DS4_DRAFTER").unwrap_or_else(|_| "none".into());
    let default = match mode.as_str() {
        "none" => return Ok(0),
        "released" => 5,
        "code" => 7,
        _ => bail!("DS4_DRAFTER must be none, released or code"),
    };
    let width = match std::env::var("DS4_SPEC_K") {
        Ok(v) => v.parse::<usize>().context("invalid DS4_SPEC_K")?,
        Err(std::env::VarError::NotPresent) => default,
        Err(e) => return Err(e.into()),
    };
    ensure!((1..=16).contains(&width), "DS4_SPEC_K must be in 1..=16");
    Ok(width)
}

/// Decode warm-up shape (`DS4_WARMUP_DECODE`): tokens the single boot
/// request decodes with the drafter, the forced lookup-shaped verification
/// widths that follow (each capped at `DS4_LOOKUP_K`), the concurrent wave
/// (6 sessions, of which 4 run longer, clamped to `DS4_MAX_SEQS`), its prompt
/// length (above the indexer's top-512 threshold of both compression ratios
/// with margin), the tokens per wave session and the step cap of each loop.
const WARMUP_SINGLE_TOKENS: usize = 16;
const WARMUP_LOOKUP_WIDTHS: [usize; 3] = [16, 64, 128];
/// Room for the drafter rounds plus every forced width at full length.
const WARMUP_SINGLE_LIMIT: usize = 256;
const WARMUP_WAVE_SESSIONS: usize = 6;
const WARMUP_WAVE_LONG: usize = 4;
const WARMUP_CONCURRENT_PROMPT: usize = 2304;
const WARMUP_WAVE_TOKENS: usize = 8;
const WARMUP_MAX_STEPS: usize = 64;

/// The concurrent warm-up wave under the resident limit (`DS4_MAX_SEQS`):
/// `(sessions, long)`. The `sessions - long` short sessions finish after
/// ~`WARMUP_WAVE_TOKENS` tokens, so the batch shrinks from `sessions` to
/// `long` rows on its own. `None` when only one session fits.
fn warm_up_wave(max_seqs: usize) -> Option<(usize, usize)> {
    let sessions = WARMUP_WAVE_SESSIONS.min(max_seqs);
    (sessions > 1).then(|| (sessions, WARMUP_WAVE_LONG.min(sessions)))
}

/// Deterministic synthetic token IDs for the boot warm-up (xorshift32).
fn warm_up_tokens(seed: u32, len: usize) -> Vec<u32> {
    let mut x = seed.max(1);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            1000 + x % 100_000
        })
        .collect()
}

/// `DS4_POOL_TRIM=1`: trim the transient pools once a large prompt has finished.
fn pool_trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_POOL_TRIM").as_deref() == Ok("1"))
}
/// `DS4_RANK_DROP=1`: free the prompt rank shards once no prompt is in progress.
fn rank_drop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_RANK_DROP").as_deref() == Ok("1"))
}
pub(crate) fn bounded_replay() -> Result<bool> {
    match std::env::var("DS4_PREFILL_BOUNDED_REPLAY").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => bail!("DS4_PREFILL_BOUNDED_REPLAY must be 0 or 1"),
    }
}

// Preserve the encoder batch at every boundary. A following short chunk can
// still read this one when fewer than 129 prompt rows remain.
fn skip_replay_chunk(pos: usize, rows: usize, horizon: usize) -> bool {
    rows > 128 && pos + rows + 128 < horizon
}

// Geometric boundaries bound the number of snapshots on long prefills while
// retaining branches well before the final complete chunk.
fn checkpoints(prompt: usize, chunk: usize) -> Vec<usize> {
    let last_compute = (prompt - 1) / chunk * chunk;
    let last_prefix = (prompt - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    let last = last_compute.min(last_prefix);
    let mut points = Vec::new();
    let mut boundary = chunk;
    while boundary < last {
        if boundary >= 256 && boundary.is_multiple_of(PREFIX_BLOCK_TOKENS) {
            points.push(boundary);
        }
        boundary *= 2;
    }
    if last_compute > 0
        && last_compute.is_multiple_of(PREFIX_BLOCK_TOKENS)
        && points.last() != Some(&last_compute)
    {
        points.push(last_compute);
    }
    if last_prefix > 0 && points.last() != Some(&last_prefix) {
        points.push(last_prefix);
    }
    points.sort_unstable();
    points.dedup();
    points
}

// At most eight RAM checkpoints for an idle replay, even at the full window.
fn idle_checkpoints(start: usize, last: usize) -> Vec<usize> {
    if start >= last {
        return Vec::new();
    }
    let stride = (last - start)
        .div_ceil(8)
        .max(512)
        .div_ceil(PREFIX_BLOCK_TOKENS)
        * PREFIX_BLOCK_TOKENS;
    ((start + stride..last).step_by(stride))
        .chain(std::iter::once(last))
        .collect()
}

fn prefill_rows(pos: usize, prompt: usize, chunk: usize, next_checkpoint: Option<usize>) -> usize {
    let rows = chunk.min(prompt - pos);
    next_checkpoint
        .filter(|&point| point > pos)
        .map_or(rows, |point| rows.min(point - pos))
}

fn cached<T>(result: Result<T>, operation: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            eprintln!("prefix {operation} skipped: {error:#}");
            None
        }
    }
}

/// Opt-in host wall-clock split of concurrent decode steps (`DS4_STEP_TIMING=1`).
/// Prints averages over every 256 steps with at least two decoding requests.
mod step_timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    pub(super) const DRAFT: usize = 0;
    pub(super) const FORWARD: usize = 1;
    pub(super) const FINISH: usize = 2;
    // Phases of the current step, then window totals: draft/forward/finish
    // nanoseconds, steps, sessions, base rows and requested draft width.
    static STEP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static TOTAL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS4_STEP_TIMING").as_deref() == Ok("1"))
    }
    /// Drop the boot warm-up's partial window.
    pub(super) fn reset() {
        for value in STEP.iter().chain(TOTAL.iter()) {
            value.store(0, Relaxed);
        }
    }
    pub(super) fn add(phase: usize, started: std::time::Instant) {
        if enabled() {
            STEP[phase].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    pub(super) fn step(sessions: usize, rows: usize, draft_tokens: usize) {
        if !enabled() {
            return;
        }
        let phases: Vec<u64> = STEP.iter().map(|p| p.swap(0, Relaxed)).collect();
        if sessions < 2 {
            return;
        }
        for (total, value) in TOTAL.iter().zip(phases.into_iter().chain([
            1,
            sessions as u64,
            rows as u64,
            draft_tokens as u64,
        ])) {
            total.fetch_add(value, Relaxed);
        }
        if TOTAL[3].load(Relaxed) == 256 {
            let t: Vec<f64> = TOTAL.iter().map(|v| v.swap(0, Relaxed) as f64).collect();
            eprintln!(
                "step-timing steps=256 sessions={:.2} base_rows={:.1} draft_width={:.1} draft_ms={:.2} forward_ms={:.2} finish_ms={:.2}",
                t[4] / 256.,
                t[5] / 256.,
                t[6] / 256.,
                t[0] / 256e6,
                t[1] / 256e6,
                t[2] / 256e6
            );
        }
    }
}

// The target draws one independent sample for each candidate position on GPU.
// Rejected suffix samples are discarded with the corresponding target state.
struct Scores(Vec<u32>);
impl Scores {
    fn sample(&self, row: usize) -> Result<u32> {
        self.0.get(row).copied().context("missing target sample")
    }
}
// Consume independent target draws only through the first rejection. The next
// anchor is always sampled by the target, including when every proposal agrees.
/// `DS4_TREE_PROBE=1`: how often a depth-1 branch (the drafter's runner-up
/// for the first position) would rescue a round whose first draft is rejected.
fn tree_probe(accepted: usize, proposed: usize, next: u32, runner: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ROUNDS: AtomicU64 = AtomicU64::new(0);
    static FIRST_REJECTED: AtomicU64 = AtomicU64::new(0);
    static RESCUED: AtomicU64 = AtomicU64::new(0);
    static ACCEPTED: AtomicU64 = AtomicU64::new(0);
    let rounds = ROUNDS.fetch_add(1, Relaxed) + 1;
    ACCEPTED.fetch_add(accepted as u64, Relaxed);
    if proposed > 0 && accepted == 0 {
        FIRST_REJECTED.fetch_add(1, Relaxed);
        if next == runner {
            RESCUED.fetch_add(1, Relaxed);
        }
    }
    if rounds % 500 == 0 {
        eprintln!(
            "tree-probe rounds={rounds} accepted={} first_rejected={} rescued_by_runner_up={}",
            ACCEPTED.load(Relaxed),
            FIRST_REJECTED.load(Relaxed),
            RESCUED.load(Relaxed)
        );
    }
}

fn verify_proposals(
    proposals: &[u32],
    mut draw: impl FnMut(usize) -> Result<u32>,
) -> Result<(usize, u32)> {
    for (i, &proposed) in proposals.iter().enumerate() {
        let token = draw(i)?;
        if token != proposed || token == 1 {
            return Ok((i, token));
        }
    }
    Ok((proposals.len(), draw(proposals.len())?))
}

#[derive(PartialEq, Eq, Copy, Clone)]
enum ProposalSource {
    Target,
    Learned,
    Lookup,
}

#[derive(Default)]
struct DraftStats {
    learned: Counts,
    lookup: Counts,
}

#[derive(Default)]
struct Counts {
    rounds: usize,
    proposed: usize,
    accepted: usize,
}

impl DraftStats {
    fn record(&mut self, source: ProposalSource, proposed: usize, accepted: usize) {
        let counts = match source {
            ProposalSource::Target => return,
            ProposalSource::Learned => &mut self.learned,
            ProposalSource::Lookup => &mut self.lookup,
        };
        counts.rounds += 1;
        counts.proposed += proposed;
        counts.accepted += accepted;
    }
}

impl Drop for DraftStats {
    fn drop(&mut self) {
        for (name, count) in [("learned", &self.learned), ("lookup", &self.lookup)] {
            if count.rounds != 0 {
                eprintln!(
                    "speculative source={name} rounds={} proposed={} accepted={}",
                    count.rounds, count.proposed, count.accepted
                );
            }
        }
    }
}

struct ForwardItem<'a> {
    /// The session's home device (None = layer-staged).
    home: Option<i32>,
    cache: &'a mut AttentionState,
    ids: &'a [u32],
    pos: usize,
    rows: usize,
    logit_rows: usize,
    capture_features: bool,
}

/// One request's model state. After the last prefill chunk, ids[pos] is the
/// sampled anchor already delivered to the client and awaiting target KV.
pub(crate) struct Session {
    /// Home device of this session's attention state (None = layer-staged).
    home: Option<i32>,
    ids: Vec<u32>,
    prompt_len: usize,
    pos: usize,
    limit: usize,
    temperature: f32,
    rng: Option<StdRng>,
    suspended: Option<SwapHandle>,
    cache: AttentionState,
    draft: Option<DraftState>,
    lookup: prompt_lookup::PromptLookup,
    stats: DraftStats,
    points: Vec<usize>,
    next_point: usize,
    reused: usize,
    started: std::time::Instant,
    emitted: usize,
    finished: bool,
    /// Boot warm-up only: verify these tokens as a lookup proposal at the
    /// next decode step (consumed by `step_batch`; always empty otherwise).
    warm_proposal: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct Step {
    pub tokens: Vec<u32>,
    pub eos: bool,
    pub finished: bool,
}

/// Borrowed canonical checkpoint candidates while this foreground prompt is resident.
pub(crate) struct PendingPrefix<'a> {
    pub tokens: &'a [u32],
    pub points: &'a [usize],
    pub needs_draft: bool,
}
pub(crate) const PREFIX_WAIT_MIN_ROWS: usize = 8192;
impl PendingPrefix<'_> {
    pub(crate) fn shared_boundary(&self, peer: &Self) -> usize {
        if self.tokens.len().min(128) != peer.tokens.len().min(128) {
            return 0;
        }
        let mut matched = 0;
        for &point in self.points {
            if peer.points.binary_search(&point).is_err() {
                continue;
            }
            if self.tokens[matched..point] != peer.tokens[matched..point] {
                break;
            }
            matched = point;
        }
        matched
    }

    fn publishable_boundary(&self, donor: &Self, draft_from: Option<usize>,
                            can_publish: impl Fn(usize) -> bool) -> Option<usize> {
        let matched = self.shared_boundary(donor);
        self.points.iter().copied().rev().find(|&at| {
            at >= PREFIX_WAIT_MIN_ROWS && at <= matched && donor.points.binary_search(&at).is_ok()
                && (!self.needs_draft || draft_from.is_some_and(|from| at >= from))
                && can_publish(at)
        })
    }
}

impl Session {
    pub(crate) fn pending_prefix(&self) -> PendingPrefix<'_> {
        PendingPrefix {
            tokens: &self.ids[..self.prompt_len],
            points: &self.points[self.next_point..],
            needs_draft: self.draft.is_some(),
        }
    }

    /// Number of committed target input positions currently in this request's KV.
    pub(crate) fn processed_tokens(&self) -> usize {
        self.pos
    }

    pub(crate) fn is_suspended(&self) -> bool {
        self.suspended.is_some()
    }

    fn scores(&mut self, rt: &mut Runtime, target: &Target, rows: usize) -> Result<Scores> {
        let logits = target.logits.as_ref().context("missing target scores")?;
        let seed = self.rng.as_mut().map_or(0, RngCore::next_u64);
        Ok(Scores(rt.sample(logits, rows, self.temperature, seed)?))
    }

    pub(crate) fn is_prefill(&self) -> bool {
        !self.finished && self.pos < self.prompt_len
    }

    fn emit(&mut self, mut tokens: Vec<u32>, next: u32) -> Step {
        self.emitted += tokens.len() + 1;
        let eos = next == 1;
        self.finished = eos || self.emitted == self.limit;
        if !eos {
            tokens.push(next);
            if !self.finished {
                self.ids.push(next);
            }
        }
        Step {
            tokens,
            eos,
            finished: self.finished,
        }
    }
}

struct Proposal {
    source: ProposalSource,
    tokens: Vec<u32>,
    learned_width: usize,
}

fn rotation_payload(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    let (body, footer) = bytes.split_at(bytes.len().saturating_sub(16));
    ensure!(
        footer.len() == 16 && &footer[8..] == b"DS4LIVE1",
        "invalid live session payload"
    );
    let draft_len: usize = u64::from_le_bytes(footer[..8].try_into()?).try_into()?;
    let target_len = body
        .len()
        .checked_sub(draft_len)
        .context("invalid live draft size")?;
    ensure!(target_len >= 16, "missing live target cache");
    Ok(body.split_at(target_len))
}

struct DecodePlan {
    source: ProposalSource,
    rows: usize,
}

struct DecodeWork<'a> {
    index: usize,
    session: &'a mut Session,
    plan: DecodePlan,
}

// Only input IDs cross from a completed decode into this worker. Every KV
// value it publishes is recomputed by the ordinary prompt-prefill kernels.
enum IdleToolPrefill {
    Pending(Vec<u32>, std::time::Instant),
    Running(Box<Session>),
}

pub struct Model {
    gpu_fault: Option<String>,
    idle_tool_prefill: Option<IdleToolPrefill>,
    idle_tool_limit: usize,
    prefix: PrefixCache,
    spec_k: usize,
    lookup: prompt_lookup::Config,
    batch_drafter: bool,
    adaptive_budget: bool,
    adaptive_costs: draft::confidence::CostProfile,
    rt: Runtime,
    engram: Arc<Engram>,
    overlap_prefill_engram: bool,
    prune_prefill_decoder: bool,
    bounded_replay: bool,
    max_ctx: usize,
    chunk: usize,
    /// Set during `warm_up`: the synthetic prompt bypasses the prefix store.
    warming: bool,
    /// A large prompt chunk ran since the transient pools were last trimmed.
    prompt_dirty: bool,
    /// Sessions admitted so far (alternates homes under `DS4_HOMES=2`).
    homes_assigned: usize,
}
impl Model {
    pub fn open(
        pack: &Path,
        tok: &Tokenizer,
        devices: [i32; 2],
        max_ctx: usize,
        chunk: usize,
    ) -> Result<Self> {
        let open_started = std::time::Instant::now();
        let tp2 = crate::moe::tp2_prefill_enabled()?;
        let preload =
            crate::moe::encoder_preload_layers(std::env::var("DS4_TP2_PRELOAD_LAYERS"), tp2)?;
        let max_chunk = if tp2 && crate::runtime::tp_dense() {
            16384
        } else {
            512
        };
        ensure!(
            (1..=max_chunk).contains(&chunk) && (1..=524288).contains(&max_ctx),
            "chunk must be 1..={max_chunk} and context must be 1..=524288"
        );
        let cfg: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(pack.join("config.json"))?)?;
        ensure!(
            cfg["model_type"] == "deepseek_v41"
                && cfg["text_config"]["hidden_size"] == DIM
                && cfg["text_config"]["num_hidden_layers"] == 40
                && cfg["eos_token_id"] == 1,
            "unexpected model configuration"
        );
        let idle_tool_limit = match std::env::var("DS4_IDLE_TOOL_PREFILL_MAX_TOKENS") {
            Ok(value) => value
                .parse::<usize>()
                .context("invalid DS4_IDLE_TOOL_PREFILL_MAX_TOKENS")?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(e) => return Err(e.into()),
        };
        let batch_drafter = match std::env::var("DS4_BATCH_DRAFT").as_deref() {
            Ok("0") => false,
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            _ => bail!("DS4_BATCH_DRAFT must be 0 or 1"),
        };
        let adaptive_budget = match std::env::var("DS4_ADAPTIVE_DRAFT_BUDGET").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            Ok("1") => true,
            _ => bail!("DS4_ADAPTIVE_DRAFT_BUDGET must be 0 or 1"),
        };
        ensure!(
            !adaptive_budget || batch_drafter,
            "DS4_ADAPTIVE_DRAFT_BUDGET requires DS4_BATCH_DRAFT=1"
        );
        let model = Self {
            homes_assigned: 0,
            gpu_fault: None,
            idle_tool_prefill: None,
            idle_tool_limit: idle_tool_limit.min(max_ctx),
            prefix: PrefixCache::new(pack, chunk, max_ctx)?,
            spec_k: spec_k()?,
            lookup: prompt_lookup::configured(tok)?,
            batch_drafter,
            adaptive_budget,
            adaptive_costs: draft::confidence::CostProfile::default(),
            rt: Runtime::open(pack, devices)?,
            engram: Arc::new(Engram::new(tok)?),
            bounded_replay: bounded_replay()?,
            prune_prefill_decoder: match std::env::var("DS4_PREFILL_DECODER_PRUNE").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => false,
                Ok("1") => true,
                _ => anyhow::bail!("DS4_PREFILL_DECODER_PRUNE must be 0 or 1"),
            },
            overlap_prefill_engram: match std::env::var("DS4_OVERLAP_PREFILL_ENGRAM").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => bail!("DS4_OVERLAP_PREFILL_ENGRAM must be 0 or 1"),
            },
            max_ctx,
            chunk,
            warming: false,
            prompt_dirty: false,
        };
        // Pin the token embedding table before serving so the first prompt
        // does not pay for it.
        residual::warm_embed_table(&model.rt)?;
        #[cfg(feature = "recipe-prefill")]
        let mut model = model;
        #[cfg(feature = "recipe-prefill")]
        if preload > 0 {
            let started = std::time::Instant::now();
            let slots = crate::moe::preload_encoder(&mut model.rt, devices, preload)?;
            let bytes = slots.map(|n| n * crate::moe::RANK_SLOT_BYTES);
            eprintln!("tp2_preload requested_layers={preload} devices={devices:?} slots={slots:?} bytes={bytes:?} preload_seconds={:.3} model_open_seconds={:.3}",
                      started.elapsed().as_secs_f64(), open_started.elapsed().as_secs_f64());
        }
        #[cfg(not(feature = "recipe-prefill"))]
        let _ = (preload, open_started);
        Ok(model)
    }
    pub fn max_context(&self) -> usize {
        self.max_ctx
    }
    /// `DS4_WARMUP=1`: before serving, run one synthetic prompt (two full
    /// chunks and a tail) so the first request after a boot does not pay the
    /// first-use cost of the prompt kernels (~1 s at 60k). With
    /// `DS4_WARMUP_DECODE=1` (the default under `DS4_WARMUP`) the same request
    /// keeps the drafter on and decodes ~16 tokens, then forces three wide
    /// lookup-shaped verifications, and one wave of 6 concurrent sessions
    /// (clamped to `max_seqs`) decodes until two of them finish and the batch
    /// shrinks to 4. Every warm-up
    /// prompt bypasses the prefix store and every session is dropped before
    /// serving. Decode warm-up failures are logged and non-fatal unless the
    /// CUDA context is left unusable. See docs/decode-warmup-2026-12-05.md.
    pub fn warm_up(&mut self, max_seqs: usize) -> Result<()> {
        if std::env::var("DS4_WARMUP").as_deref() != Ok("1") {
            return Ok(());
        }
        let decode = match std::env::var("DS4_WARMUP_DECODE").as_deref() {
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            Ok("0") => false,
            _ => bail!("DS4_WARMUP_DECODE must be 0 or 1"),
        };
        let started = std::time::Instant::now();
        let len = (2 * self.chunk + 200).min(self.max_ctx - 8);
        let ids = warm_up_tokens(0x9e37_79b9, len);
        self.warming = true;
        let result = if decode {
            self.warm_up_prompt_and_decode(ids)
        } else {
            // Two tokens: a one-token request takes a much slower prefill path (19 s).
            self.generate(&ids, 2, 0., |_| true).map(|_| true)
        };
        let result = match result {
            Ok(single_ok) if decode => {
                if single_ok {
                    let assigned = self.homes_assigned;
                    let multi = self.warm_up_concurrent_decode(max_seqs);
                    // Under `DS4_HOMES=2` keep the first real request on the
                    // same home as with the prompt-only warm-up.
                    self.homes_assigned = assigned;
                    match multi {
                        Ok(Some(summary)) => eprintln!("warm-up decode: {summary}"),
                        Ok(None) => eprintln!(
                            "warm-up decode: no concurrent wave (DS4_MAX_SEQS={max_seqs})"
                        ),
                        Err(error) => eprintln!(
                            "warm-up concurrent decode failed (continuing without it): {error:#}"
                        ),
                    }
                } else {
                    eprintln!("warm-up decode: concurrent wave skipped after the single-client failure");
                }
                let fault = self.gpu_fault.clone();
                self.rt
                    .debug_sync_force("decode warm-up")
                    .and_then(|()| match fault {
                        Some(fault) => Err(anyhow::anyhow!("engine marked unavailable: {fault}")),
                        None => Ok(()),
                    })
                    .context(
                        "the CUDA context is unusable after the decode warm-up \
                         (set DS4_WARMUP_DECODE=0 to boot with the prompt-only warm-up)",
                    )
            }
            other => other.map(|_| ()),
        };
        self.warming = false;
        // Leave no warm-up trace in state a request or the metrics read.
        self.adaptive_costs = draft::confidence::CostProfile::default();
        batch::reset_target_batch_stats();
        step_timing::reset();
        result.context("boot warm-up")?;
        let freed = if std::env::var("DS4_WARMUP_TRIM").as_deref() != Ok("0") {
            self.rt.trim_pools()
        } else {
            0
        };
        eprintln!(
            "warm-up: {len} tokens in {:.1} s, {:.1} GiB of idle transients released",
            started.elapsed().as_secs_f64(),
            freed as f64 / (1u64 << 30) as f64
        );
        if crate::runtime::decode_full_dense() {
            eprintln!(
                "decode full dense: {:.2} GiB of owner-side copies so far",
                crate::runtime::FULL_DENSE_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64
                    / (1u64 << 30) as f64
            );
        }
        Ok(())
    }

    /// The boot prompt with the drafter on (a limit above two), then a short
    /// single-client decode. Prompt failures are fatal as before; decode
    /// failures are logged, the session is dropped and `Ok(false)` tells the
    /// caller to skip the concurrent wave.
    fn warm_up_prompt_and_decode(&mut self, ids: Vec<u32>) -> Result<bool> {
        let mut session = self.start_request(ids, WARMUP_SINGLE_LIMIT, 0.)?;
        while session.is_prefill() {
            self.step_batch(&mut [&mut session]).pop().unwrap()?;
        }
        let started = std::time::Instant::now();
        match self.warm_up_single_decode(&mut session) {
            Ok(steps) => {
                eprintln!(
                    "warm-up decode: 1 session at {} tokens, {} tokens in {steps} steps, {:.2} s",
                    session.prompt_len,
                    session.emitted,
                    started.elapsed().as_secs_f64()
                );
                Ok(true)
            }
            Err(error) => {
                eprintln!("warm-up single-client decode failed (continuing without it): {error:#}");
                Ok(false)
            }
        }
    }

    fn warm_up_single_decode(&mut self, session: &mut Session) -> Result<usize> {
        let mut steps = 0;
        // Drafter (or prompt lookup) rounds with verification rows 1..=k+1.
        while !session.finished
            && session.emitted <= WARMUP_SINGLE_TOKENS
            && steps < WARMUP_MAX_STEPS
        {
            self.step_batch(&mut [&mut *session]).pop().unwrap()?;
            steps += 1;
        }
        // Lookup-sized verifications (adaptive lookup widths 16, 64 and the
        // `DS4_LOOKUP_K` maximum): the first coding request verifies such
        // spans, which random warm-up text never proposes by itself. Widths
        // are clamped to the configured lookup; none without prompt lookup.
        let mut widths: Vec<usize> = WARMUP_LOOKUP_WIDTHS
            .iter()
            .map(|&w| w.min(self.lookup.max_width()))
            .filter(|&w| w > 0)
            .collect();
        widths.dedup();
        for (n, width) in widths.into_iter().enumerate() {
            if session.finished {
                break;
            }
            session.warm_proposal = warm_up_tokens(0x5bd1_e995 ^ n as u32, width);
            self.step_batch(&mut [&mut *session]).pop().unwrap()?;
            steps += 1;
        }
        Ok(steps)
    }

    /// One wave of 6 concurrent sessions (at most `max_seqs`): one joint
    /// prompt step, one forced lookup verification on every session (16
    /// tokens on the long sessions, 8 on the short ones; none without prompt
    /// lookup), then drafter rounds. The short sessions reach their limit
    /// after ~8 tokens and the batch continues with 4 rows for ~8 more, so
    /// both the 6- and the 4-session shapes run with six prompts. `None` when
    /// `max_seqs` leaves no room for a wave.
    fn warm_up_concurrent_decode(&mut self, max_seqs: usize) -> Result<Option<String>> {
        let prompt = WARMUP_CONCURRENT_PROMPT.min(self.max_ctx.saturating_sub(64));
        let Some((n, long)) = warm_up_wave(max_seqs).filter(|_| prompt > 256) else {
            return Ok(None);
        };
        let started = std::time::Instant::now();
        // Limits: the anchor from the prompt step, the forced block's anchor
        // and WARMUP_WAVE_TOKENS more; long sessions decode as many again.
        let short_limit = 2 + WARMUP_WAVE_TOKENS;
        let long_limit = short_limit + WARMUP_WAVE_TOKENS;
        let mut sessions = (0..n)
            .map(|i| {
                let ids = warm_up_tokens(0x2545_f491 ^ ((n * 8 + i) as u32), prompt);
                self.start_request(ids, if i < long { long_limit } else { short_limit }, 0.)
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut steps, mut forced, mut widest) = (0, false, 0);
        while steps < WARMUP_MAX_STEPS && sessions.iter().any(|s| !s.finished) {
            if !forced && sessions.iter().all(|s| s.finished || !s.is_prefill()) {
                // `step_batch` trims each block to the session's remaining limit.
                let width = WARMUP_LOOKUP_WIDTHS[0].min(self.lookup.max_width());
                for (i, s) in sessions.iter_mut().enumerate() {
                    s.warm_proposal = warm_up_tokens(0x68e3_1da4 ^ i as u32, width);
                }
                forced = true;
            }
            let mut live: Vec<&mut Session> =
                sessions.iter_mut().filter(|s| !s.finished).collect();
            widest = widest.max(live.len());
            for result in self.step_batch(&mut live) {
                result?;
            }
            steps += 1;
        }
        let tokens = sessions.iter().map(|s| s.emitted).sum::<usize>();
        Ok(Some(format!(
            "{n} sessions ({long} long) at {prompt} tokens, up to {widest} per step, \
             {tokens} tokens in {steps} steps, {:.2} s",
            started.elapsed().as_secs_f64()
        )))
    }
    pub fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        temperature: f32,
        emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.generate_cancellable(input, limit, temperature, || false, emit)
    }
    pub fn generate_cancellable(
        &mut self,
        input: &[u32],
        limit: usize,
        temperature: f32,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        let mut session = self.start_request(input.to_vec(), limit, temperature)?;
        let mut delivered = 0;
        while !session.finished {
            ensure!(!cancelled(), "request cancelled");
            let step = self.step_batch(&mut [&mut session]).pop().unwrap()?;
            for token in step.tokens {
                ensure!(!cancelled(), "request cancelled");
                delivered += 1;
                if !emit(token) {
                    return Ok(delivered);
                }
            }
            if step.eos {
                ensure!(!cancelled(), "request cancelled");
                delivered += 1;
            }
        }
        Ok(delivered)
    }

    fn foreground_points(&self, len: usize, limit: usize) -> Vec<usize> {
        if len > 0 && limit > 0 && self.prefix.enabled() && !self.warming {
            checkpoints(len, self.chunk)
        } else {
            Vec::new()
        }
    }

    pub(crate) fn pending_shared_rows(&self, ids: &[u32], limit: usize, donor: &Session) -> usize {
        let limit = limit.min(self.max_ctx.saturating_sub(ids.len()));
        let needs_draft = self.spec_k > 0 && limit > 2;
        let points = self.foreground_points(ids.len(), limit);
        let entrant = PendingPrefix { tokens: ids, points: &points, needs_draft };
        // A cold draft needs a complete attention window at the boundary.
        // A donor restored with its sidecar can also publish a nearer point.
        let draft_from = donor.draft.as_ref().map(|draft| {
            if draft.ready(donor.pos) { donor.pos } else { donor.pos + 128 }
        });
        let Some(boundary) = entrant.publishable_boundary(&donor.pending_prefix(), draft_from,
            |at| self.prefix.can_publish(at, needs_draft)) else { return 0 };
        self.prefix.best_present(ids, &points, ids.len().min(128))
            .map_or(0, |present| boundary.saturating_sub(present))
    }

    pub(crate) fn start_request(
        &mut self,
        ids: Vec<u32>,
        limit: usize,
        temperature: f32,
    ) -> Result<Session> {
        ensure!(
            self.gpu_fault.is_none(),
            "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {}",
            self.gpu_fault.as_deref().unwrap_or_default()
        );
        let prompt_len = ids.len();
        ensure!(
            prompt_len > 0 && prompt_len <= self.max_ctx && ids.iter().all(|t| *t < 129280),
            "invalid prompt length or token ID"
        );
        ensure!(
            temperature.is_finite() && temperature >= 0.,
            "invalid temperature"
        );
        let limit = limit.min(self.max_ctx - prompt_len);
        let points = self.foreground_points(prompt_len, limit);
        let span = prompt_len.min(128);
        let home = self.rt.home_for(self.homes_assigned);
        self.homes_assigned += 1;
        self.rt.set_home(home);
        let (pos, mut cache, mut timing) = (!points.is_empty())
            .then(|| cached(self.prefix.restore_at(&ids, &points, span), "restore").flatten())
            .flatten()
            .unwrap_or_default();
        let mut draft = (self.spec_k > 0 && limit > 2).then(DraftState::new);
        if pos > 0 && draft.is_some() {
            let (sidecar, read_time) =
                timed(timing.is_some(), || self.prefix.read_draft(&ids, pos, span));
            if let Some(profile) = &mut timing {
                profile.draft_read(read_time);
            }
            if let Some((tier, bytes)) = cached(sidecar, "DSpark restore").flatten() {
                let (restored, elapsed) = timed(timing.is_some(), || {
                    DraftState::restore(&mut self.rt, pos, &bytes)
                });
                if let Some(profile) = &mut timing {
                    profile.draft_restore(tier, bytes.len(), elapsed, restored.is_ok());
                }
                match restored {
                    Ok(state) => {
                        eprintln!("prefix DSpark tokens={pos}");
                        draft = Some(state);
                    }
                    Err(error) => {
                        let message = format!("{error:#}");
                        self.gpu_fault = Some(message.clone());
                        return Err(error).context(format!(
                            "restoring cached DSpark state at {pos} tokens; engine marked unavailable"
                        ));
                    }
                }
            }
        }
        let next_point = points.partition_point(|&at| at <= pos);
        let lookup = prompt_lookup::PromptLookup::new(&ids, self.lookup.clone());
        cache.begin_prefill_with_limit(prompt_len, prompt_len + limit);
        if let Some(profile) = timing {
            cache.profile_restore(profile.probe(pos));
        }
        Ok(Session {
            home,
            ids,
            prompt_len,
            pos,
            limit,
            temperature,
            rng: (temperature > 0.).then(StdRng::from_entropy),
            suspended: None,
            cache,
            draft,
            lookup,
            stats: DraftStats::default(),
            points,
            next_point,
            reused: pos,
            started: std::time::Instant::now(),
            emitted: 0,
            finished: limit == 0,
            warm_proposal: Vec::new(),
        })
    }

    pub(crate) fn finished_tool(&mut self, mut session: Session) {
        self.rt.set_home(session.home);
        if session.pos > self.idle_tool_limit
            || !self.prefix.can_warm(session.pos)
            || !session.finished
            || session.emitted >= session.limit
            || session.pos.saturating_sub(session.prompt_len) < 512
        {
            return;
        }
        session.ids.truncate(session.pos);
        self.idle_tool_prefill = Some(IdleToolPrefill::Pending(
            session.ids,
            std::time::Instant::now(),
        ));
    }

    pub(crate) fn idle_tool_delay(&self) -> Option<std::time::Duration> {
        let IdleToolPrefill::Pending(_, since) = self.idle_tool_prefill.as_ref()? else {
            return None;
        };
        // Most local reads and edits submit the next request immediately.
        std::time::Duration::from_millis(200).checked_sub(since.elapsed())
    }

    pub(crate) fn interrupt_tool_prefill(&mut self) {
        // Foreground admission must never perform a speculative snapshot write.
        self.idle_tool_prefill = None;
    }

    pub(crate) fn idle_tool_step(&mut self) -> Result<usize> {
        ensure!(
            self.gpu_fault.is_none(),
            "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {}",
            self.gpu_fault.as_deref().unwrap_or_default()
        );
        let Some(work) = self.idle_tool_prefill.take() else {
            return Ok(0);
        };
        let mut warm = match work {
            IdleToolPrefill::Pending(ids, _) => {
                // Reserve three output positions to enable the normal drafter.
                // No token is sampled: stop at the last full input checkpoint.
                let mut w = self.start_request(ids, 3, 0.)?;
                if !w.is_prefill() {
                    return Ok(0);
                }
                let last = (w.prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
                w.points = idle_checkpoints(w.pos, last);
                w.next_point = 0;
                Box::new(w)
            }
            IdleToolPrefill::Running(warm) => warm,
        };
        let before = warm.pos;
        let last = (warm.prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        if before >= last {
            if before > warm.reused {
                self.store_prefill(&warm, true)?;
            }
            return Ok(0);
        }
        self.prefill_step(&mut warm, true)?;
        let rows = warm.pos - before;
        self.idle_tool_prefill = Some(IdleToolPrefill::Running(warm));
        Ok(rows)
    }

    /// Persist committed state before releasing either GPU cache. A failed
    /// backing allocation leaves this request runnable in its original slot.
    pub(crate) fn suspend(&mut self, session: &mut Session, backing: &SwapStore) -> Result<()> {
        self.rt.set_home(session.home);
        ensure!(!session.finished, "cannot suspend a finished request");
        if session.is_suspended() {
            return Ok(());
        }
        let draft = session
            .draft
            .as_ref()
            .map(|d| d.rotation_snapshot(&mut self.rt, session.pos))
            .transpose()?;
        let draft = draft.as_deref().unwrap_or_default();
        let tail = draft.len() + 16;
        let bytes = AttentionState::snapshot_bytes(session.pos)?
            .checked_add(tail)
            .context("live KV image size overflow")?;
        let handle = backing.put_with(bytes, || {
            let mut payload = session.cache.encode_snapshot_with_tail(session.pos, tail)?;
            payload.extend_from_slice(draft);
            payload.extend_from_slice(&(draft.len() as u64).to_le_bytes());
            payload.extend_from_slice(b"DS4LIVE1");
            Ok(payload)
        })?;
        session.suspended = Some(handle);
        session.cache = AttentionState::default();
        if let Some(draft) = session.draft.take() {
            draft.release_device();
        }
        Ok(())
    }

    /// Rebuild both caches at the recorded position without generating or
    /// sampling. Keep the handle until both caches are ready to commit.
    pub(crate) fn resume(&mut self, session: &mut Session) -> Result<()> {
        self.rt.set_home(session.home);
        let Some(handle) = session.suspended.as_ref() else {
            return Ok(());
        };
        let mut timing = Host::start("live");
        let bytes = handle.read()?;
        if let Some(profile) = &mut timing {
            profile.backing_read(handle.tier());
        }
        let (decoded, elapsed) = timed(timing.is_some(), || -> Result<_> {
            let (target, draft) = rotation_payload(&bytes)?;
            let cache = AttentionState::restore_rotation(
                target,
                session.pos,
                session.prompt_len,
                session.prompt_len + session.limit,
            )?;
            Ok((cache, target.len(), draft))
        });
        let (mut cache, target_bytes, draft) = decoded?;
        if let Some(profile) = &mut timing {
            profile.decoded(target_bytes, elapsed);
        }
        let draft = if draft.is_empty() {
            None
        } else {
            let (restored, elapsed) = timed(timing.is_some(), || {
                DraftState::restore_rotation(&mut self.rt, session.pos, draft)
            });
            let state = restored?;
            if let Some(profile) = &mut timing {
                profile.draft_restore(handle.tier(), draft.len(), elapsed, true);
            }
            Some(state)
        };
        if let Some(profile) = timing {
            cache.profile_restore(profile.probe(session.pos));
        }
        session.cache = cache;
        session.draft = draft;
        session.suspended = None;
        Ok(())
    }

    /// Advance each admitted request by one prefill chunk or one verification
    /// round. Each result corresponds to its input slot. Drop failed sessions.
    pub(crate) fn step_batch(&mut self, sessions: &mut [&mut Session]) -> Vec<Result<Step>> {
        if let Some(fault) = &self.gpu_fault {
            let message = format!(
                "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {fault}"
            );
            return (0..sessions.len())
                .map(|_| Err(anyhow::anyhow!(message.clone())))
                .collect();
        }
        let mut results: Vec<_> = (0..sessions.len()).map(|_| None).collect();
        let single_client = sessions
            .iter()
            .filter(|s| !s.is_suspended() && !s.finished && !s.is_prefill())
            .take(2)
            .count()
            == 1;
        self.rt.moe_cache.set_decoders_active(
            sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && !s.is_prefill()),
        );
        #[cfg(feature = "recipe-prefill")]
        if rank_drop()
            && !sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && s.is_prefill())
        {
            let freed = self.rt.moe_cache.drop_rank_slots();
            if freed > 0 {
                eprintln!("rank shards dropped: {:.1} GiB", freed as f64 / (1u64 << 30) as f64);
            }
        }
        // `DS4_POOL_TRIM=1`: once no prompt is in progress after a large one,
        // free the transient pools' idle prompt-sized buffers so decode can
        // pool its own (a full pool made every decode transient cudaMalloc +
        // cudaFree, ~13 % of host time at 400k contexts).
        if pool_trim()
            && self.prompt_dirty
            && !sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && s.is_prefill())
        {
            self.prompt_dirty = false;
            let freed = self.rt.trim_pools();
            if freed > (1 << 30) {
                eprintln!("transient pools trimmed: {:.1} GiB", freed as f64 / (1u64 << 30) as f64);
            }
        }
        let mut decoding = Vec::new();
        for (index, session) in sessions.iter_mut().enumerate() {
            if session.is_suspended() {
                results[index] = Some(Err(anyhow::anyhow!(
                    "suspended request must resume before execution"
                )));
            } else if session.finished {
                results[index] = Some(Ok(Step {
                    finished: true,
                    ..Step::default()
                }));
            } else if session.is_prefill() {
                results[index] = Some(self.prefill_step(session, false));
                if self.gpu_fault.is_some() {
                    let fault = self.gpu_fault.as_deref().unwrap_or_default();
                    let message = format!(
                        "CUDA runtime is unavailable after a cache snapshot/restore failure: {fault}"
                    );
                    return (0..sessions.len())
                        .map(|_| Err(anyhow::anyhow!(message.clone())))
                        .collect();
                }
            } else {
                let remaining = session.limit - session.emitted - 1;
                let width = self.spec_k.min(remaining);
                let learned =
                    width > 0 && session.draft.as_ref().is_some_and(|d| d.ready(session.pos));
                let forced = std::mem::take(&mut session.warm_proposal);
                let tokens = if forced.is_empty() {
                    session
                        .lookup
                        .propose(&session.ids, remaining, learned, single_client)
                } else {
                    forced.into_iter().take(remaining).collect()
                };
                let source = if !tokens.is_empty() {
                    ProposalSource::Lookup
                } else if learned {
                    ProposalSource::Learned
                } else {
                    ProposalSource::Target
                };
                decoding.push((
                    index,
                    &mut **session,
                    Proposal {
                        source,
                        tokens,
                        learned_width: width,
                    },
                ));
            }
        }
        let mut inputs = Vec::new();
        let mut slots = Vec::new();
        let concurrent_sessions = decoding.len();
        let base_rows = decoding
            .iter()
            .map(|(_, _, plan)| 1 + plan.tokens.len())
            .sum::<usize>();
        let adaptive_eligible = decoding.iter().all(|(_, _, plan)| plan.tokens.is_empty());
        let sampling_requests = decoding.len();
        let context_bucket = if decoding.is_empty() {
            0
        } else {
            decoding.iter().map(|(_, s, _)| s.pos).sum::<usize>() / decoding.len() / 8192
        };
        for (slot, (_, s, plan)) in decoding.iter_mut().enumerate() {
            if plan.source == ProposalSource::Learned {
                slots.push(slot);
                inputs.push(DraftInput {
                    home: s.home,
                    state: s.draft.as_mut().unwrap(),
                    pos: s.pos,
                    seed: s.ids[s.pos],
                    width: plan.learned_width,
                });
            }
        }
        let draft_count = inputs.len();
        let draft_tokens = inputs.iter().map(|input| input.width).sum::<usize>();
        let adaptive_cost = (self.adaptive_budget && adaptive_eligible && draft_count > 1)
            .then(|| {
                self.adaptive_costs.curve(
                    context_bucket,
                    draft_count,
                    sampling_requests,
                    draft_tokens,
                    base_rows,
                    sampling_requests,
                )
            })
            .flatten();
        // `DS4_DECODE_ARENA=1`: drafting and the target passes below take their
        // transients from the decode arena (prompt chunks above did not).
        self.rt.set_decode_arena_scope(concurrent_sessions > 0);
        let draft_started = std::time::Instant::now();
        let (drafts, grouped_draft) =
            self.learned_proposals(&mut inputs, concurrent_sessions, adaptive_cost);
        step_timing::add(step_timing::DRAFT, draft_started);
        if self.adaptive_budget
            && adaptive_eligible
            && draft_count > 1
            && grouped_draft
            && drafts.iter().all(Result::is_ok)
        {
            self.adaptive_costs.observe_draft(
                context_bucket,
                draft_count,
                draft_tokens,
                draft_started.elapsed().as_secs_f64() * 1e9,
            );
        }
        for (slot, proposed) in slots.into_iter().zip(drafts) {
            match proposed {
                Ok(tokens) => decoding[slot].2.tokens = tokens,
                Err(e) => results[decoding[slot].0] = Some(Err(e)),
            }
        }
        let mut work = Vec::new();
        let mut rows = 0;
        for (index, session, proposal) in decoding {
            if results[index].is_some() {
                continue;
            }
            match Self::plan_decode(session, proposal) {
                Ok(plan) => {
                    if rows + plan.rows > 512 {
                        self.decode_group(&mut work, &mut results);
                        work.clear();
                        rows = 0;
                    }
                    rows += plan.rows;
                    work.push(DecodeWork {
                        index,
                        session,
                        plan,
                    });
                }
                Err(e) => results[index] = Some(Err(e)),
            }
        }
        if !work.is_empty() {
            self.decode_group(&mut work, &mut results);
        }
        self.rt.set_decode_arena_scope(false);
        if concurrent_sessions > 0 {
            step_timing::step(concurrent_sessions, base_rows, draft_tokens);
        }
        results.into_iter().map(Option::unwrap).collect()
    }

    fn store_prefill(&mut self, session: &Session, ram_only: bool) -> Result<()> {
        self.rt.set_home(session.home);
        let pos = session.pos;
        let prompt = &session.ids[..session.prompt_len];
        let span = prompt.len().min(128);
        if cached(
            self.prefix
                .store(prompt, pos, span, &session.cache, ram_only),
            "store",
        )
        .is_some()
        {
            if let Some(draft) = session.draft.as_ref().filter(|d| d.ready(pos)) {
                let data = match draft.snapshot(&mut self.rt, pos) {
                    Ok(data) => data,
                    Err(error) => {
                        let message = format!("{error:#}");
                        self.gpu_fault = Some(message);
                        return Err(error).context(
                            "snapshotting cached DSpark state; engine marked unavailable",
                        );
                    }
                };
                cached(
                    self.prefix.write_draft(prompt, pos, span, &data, ram_only),
                    "DSpark store",
                );
            }
        }
        Ok(())
    }

    fn prefill_step(&mut self, session: &mut Session, interruptible: bool) -> Result<Step> {
        self.rt.set_home(session.home);
        let pos = session.pos;
        let prompt = &session.ids[..session.prompt_len];
        if session.points.get(session.next_point) == Some(&pos) {
            self.rt.debug_sync("before prefix store")?;
            self.store_prefill(session, interruptible)?;
            self.rt.debug_sync(&format!("prefix store at {pos}"))?;
            session.next_point += 1;
        }
        let horizon = session
            .points
            .get(session.next_point)
            .copied()
            .unwrap_or(prompt.len());
        let point = session.points.get(session.next_point).copied();
        let mut n = prefill_rows(pos, prompt.len(), self.chunk, point);
        let replay = self.bounded_replay && self.chunk > 128;
        // Two chunks per step (`DS4_PIPELINE_PREFILL`) when the pair is a plain
        // bounded-replay pair: not the final rows the drafter observes and not
        // an interruptible agent turn.
        if batch::pipeline_prefill() && replay && !interruptible && n == self.chunk {
            let n2 = prefill_rows(pos, prompt.len(), 2 * self.chunk, point);
            let skip2 = skip_replay_chunk(pos, n2, horizon);
            let observe2 =
                session.draft.is_some() && !skip2 && pos + n2 > horizon.saturating_sub(128);
            if n2 == 2 * self.chunk && !observe2 {
                n = n2;
            }
        }
        let last = pos + n == prompt.len();
        let skip_replay = replay && skip_replay_chunk(pos, n, horizon);
        let observe = session.draft.is_some()
            && !skip_replay
            && (interruptible || pos + n > horizon.saturating_sub(128));
        self.rt.moe_cache.set_prompt_remaining(prompt.len() - pos);
        if n >= 4096 {
            self.prompt_dirty = true;
        }
        self.rt
            .moe_cache
            .set_prompt_full_path(prompt.len() - session.reused);
        crate::runtime::phase::reset();
        crate::runtime::phase::mark_chunk_start();
        let chunk_timer = crate::runtime::phase::start();
        self.rt.target_prefill = true;
        let skip_decoder = skip_replay
            || (!replay
                && self.prune_prefill_decoder
                && !interruptible
                && !observe
                && !last
                && !session.cache.decoder_restore_pending()
                && crate::attention::can_defer_decoder(pos + n, horizon, self.chunk));
        let target = self.forward_prefill(
            ForwardItem {
                home: session.home,
                cache: &mut session.cache,
                ids: prompt,
                pos,
                rows: n,
                logit_rows: usize::from(last),
                capture_features: observe,
            },
            skip_decoder,
        );
        self.rt.target_prefill = false;
        session.cache.replay_fresh_window = false;
        crate::runtime::phase::report(
            chunk_timer,
            &format!("pos={pos} rows={n} skip_decoder={skip_decoder}"),
        );
        crate::runtime::phase::mark_chunk_end();
        let target = target?;
        self.rt.debug_sync(&format!(
            "prefill chunk pos {pos} rows {n} skip_decoder {skip_decoder}"
        ))?;
        if let Some(draft) = session.draft.as_mut().filter(|_| observe) {
            let features = target
                .features
                .as_ref()
                .context("missing DSpark prefill features")?;
            let retained = if replay { n.min(128) } else { n };
            draft.observe(&mut self.rt, features, pos + n - retained, retained)?;
            self.rt.debug_sync("prefill DSpark observe")?;
        }
        session.pos += n;
        if !last {
            return Ok(Step::default());
        }
        let token = session.scores(&mut self.rt, &target, 1)?.sample(0)?;
        eprintln!(
            "prefill tokens={} reused={} seconds={:.3}",
            session.prompt_len,
            session.reused,
            session.started.elapsed().as_secs_f64()
        );
        Ok(session.emit(Vec::new(), token))
    }

    fn learned_proposals(
        &mut self,
        inputs: &mut [DraftInput<'_>],
        concurrent_sessions: usize,
        adaptive_cost: Option<draft::confidence::CostCurve>,
    ) -> (Vec<Result<Vec<u32>>>, bool) {
        if inputs.is_empty() {
            return (Vec::new(), false);
        }
        // Drafts of sessions on different homes run on different devices:
        // propose them one at a time under each session's home.
        if inputs.iter().any(|i| i.home != inputs[0].home) {
            let mut out = Vec::with_capacity(inputs.len());
            for r in inputs.iter_mut() {
                self.rt.set_home(r.home);
                out.push(match self.rt.layer(39) {
                    Ok(()) => r
                        .state
                        .propose(&mut self.rt, r.pos, r.seed, r.width, concurrent_sessions),
                    Err(e) => Err(anyhow::anyhow!("{e:#}")),
                });
            }
            return (out, false);
        }
        self.rt.set_home(inputs[0].home);
        if let Err(e) = self.rt.layer(39) {
            return (
                inputs
                    .iter()
                    .map(|_| Err(anyhow::anyhow!("{e:#}")))
                    .collect(),
                false,
            );
        }
        if self.batch_drafter && inputs.len() > 1 {
            match draft::propose_many(&mut self.rt, inputs, concurrent_sessions, adaptive_cost) {
                Ok(proposals) => return (proposals.into_iter().map(Ok).collect(), true),
                // No target or draft KV has been modified. Retry on the smaller
                // per-request workspace, isolating a malformed individual ring.
                Err(e) => eprintln!("grouped DSpark proposal failed: {e:#}; retrying separately"),
            }
        }
        (
            inputs
                .iter_mut()
                .map(|r| {
                    r.state
                        .propose(&mut self.rt, r.pos, r.seed, r.width, concurrent_sessions)
                })
                .collect(),
            false,
        )
    }

    fn plan_decode(session: &mut Session, proposal: Proposal) -> Result<DecodePlan> {
        if proposal.source == ProposalSource::Learned {
            ensure!(
                proposal.tokens.len() <= proposal.learned_width
                    && proposal.tokens.iter().all(|&t| t < 129280),
                "invalid DSpark proposal"
            );
        }
        let rows = proposal.tokens.len() + 1;
        if rows > 1 {
            session.cache.begin_verify(session.pos, rows)?;
        }
        session.ids.extend_from_slice(&proposal.tokens);
        Ok(DecodePlan {
            source: proposal.source,
            rows,
        })
    }

    fn decode_group(&mut self, work: &mut [DecodeWork<'_>], results: &mut [Option<Result<Step>>]) {
        let started = std::time::Instant::now();
        let target_requests = work.len();
        let target_rows = work.iter().map(|w| w.plan.rows).sum::<usize>();
        let cost_profile_eligible = work.iter().all(|w| w.plan.source != ProposalSource::Lookup);
        let context_bucket =
            work.iter().map(|w| w.session.pos).sum::<usize>() / work.len().max(1) / 8192;
        let mut items: Vec<_> = work
            .iter_mut()
            .map(|w| ForwardItem {
                home: w.session.home,
                cache: &mut w.session.cache,
                ids: &w.session.ids,
                pos: w.session.pos,
                rows: w.plan.rows,
                logit_rows: w.plan.rows,
                capture_features: w.session.draft.is_some(),
            })
            .collect();
        self.rt.verification = items.len() > 1 || items[0].rows > 1;
        let forward_started = std::time::Instant::now();
        let targets = self.forward_batch(&mut items);
        self.rt.verification = false;
        if crate::moe::slot_table_verify() {
            if let Err(e) = self.rt.moe_cache.verify_slot_tables() {
                eprintln!("slot table verify failed: {e:#}");
            }
        }
        step_timing::add(step_timing::FORWARD, forward_started);
        let finish_started = std::time::Instant::now();
        let observed = matches!(&targets, Ok(targets) if targets.len() == work.len());
        match targets {
            Ok(targets) if targets.len() == work.len() => {
                for (one, target) in work.iter_mut().zip(targets) {
                    results[one.index] =
                        Some(target.and_then(|t| self.finish_decode(one.session, &one.plan, t)));
                }
            }
            other => {
                let message = other.err().map_or_else(
                    || "wrong number of target outputs".to_string(),
                    |e| format!("{e:#}"),
                );
                for one in work {
                    results[one.index] =
                        Some(Err(anyhow::anyhow!("target forward failed: {message}")));
                }
            }
        }
        step_timing::add(step_timing::FINISH, finish_started);
        if self.adaptive_budget && observed && cost_profile_eligible {
            self.adaptive_costs.observe_verify(
                context_bucket,
                target_requests,
                target_rows,
                started.elapsed().as_secs_f64() * 1e9,
            );
        }
    }

    fn finish_decode(
        &mut self,
        session: &mut Session,
        plan: &DecodePlan,
        target: Target,
    ) -> Result<Step> {
        self.rt.set_home(session.home);
        if crate::runtime::Runtime::home_trace() {
            eprintln!(
                "home-trace: finish_decode home {:?} device {} pos {} rows {}",
                session.home, self.rt.device, session.pos, plan.rows
            );
        }
        let pos = session.pos;
        let scores = session.scores(&mut self.rt, &target, plan.rows)?;
        let proposed = &session.ids[pos + 1..];
        let (accepted, next) = verify_proposals(proposed, |row| scores.sample(row))?;
        if plan.source == ProposalSource::Learned {
            if let Some(runner) = session.draft.as_mut().and_then(|d| d.runner_up.take()) {
                tree_probe(accepted, proposed.len(), next, runner);
            }
        }
        let committed = accepted + 1;
        if plan.rows > 1 {
            session.cache.finish_verify(committed)?;
        }
        session.stats.record(plan.source, proposed.len(), accepted);
        if let Some(draft) = session.draft.as_mut() {
            if plan.source == ProposalSource::Learned {
                draft.report_confidence(proposed.len(), accepted);
            }
            draft.observe(
                &mut self.rt,
                target
                    .features
                    .as_ref()
                    .context("missing DSpark verification features")?,
                pos,
                committed,
            )?;
        }
        let tokens = proposed[..accepted].to_vec();
        session.pos += committed;
        session.ids.truncate(session.pos);
        Ok(session.emit(tokens, next))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prefix_wait_requires_a_pending_publishable_target_and_draft_boundary() {
        let ids = vec![5; 32769];
        let points = [8192, 16384, 32768];
        let candidate = super::PendingPrefix { tokens: &ids, points: &points, needs_draft: true };
        let donor = super::PendingPrefix { tokens: &ids, points: &points[1..], needs_draft: true };
        assert_eq!(candidate.publishable_boundary(&donor, None, |_| true), None);
        assert_eq!(candidate.publishable_boundary(&donor, Some(16385), |at| at <= 16384), None);
        assert_eq!(candidate.publishable_boundary(&donor, Some(16384), |at| at <= 16384), Some(16384));
        assert_eq!(candidate.publishable_boundary(&donor, Some(16512), |_| true), Some(32768));
        let target_only = super::PendingPrefix { needs_draft: false, ..candidate };
        assert_eq!(target_only.publishable_boundary(&donor, None, |at| at <= 8192), None);
        assert_eq!(target_only.publishable_boundary(&donor, None, |_| true), Some(32768));
    }
    use super::*;

    #[test]
    fn replay_preserves_encoder_chunks_and_short_final_dependencies() {
        for tail in 1..=128 {
            assert!(!skip_replay_chunk(0, 8192, 8192 + tail));
        }
        assert!(skip_replay_chunk(0, 8192, 8192 + 129));
        assert!(!skip_replay_chunk(8192, 8, 8200));
        assert!(!skip_replay_chunk(0, 128, 10000));
    }

    #[test]
    fn decoder_history_rounds_every_local_dependency_to_a_clean_chunk() {
        for chunk in [1, 48, 64, 127, 129, 512] {
            let end = 4096;
            let history =
                19 * 127_usize.next_multiple_of(chunk) + 128_usize.next_multiple_of(chunk);
            assert!(!crate::attention::can_defer_decoder(
                end,
                end + history - 1,
                chunk
            ));
            assert!(crate::attention::can_defer_decoder(
                end,
                end + history,
                chunk
            ));
            assert!(crate::attention::can_defer_decoder(
                end,
                end + history + 1,
                chunk
            ));
        }
    }

    #[test]
    #[ignore = "requires both inference GPUs, bounded replay and a private RAM prefix tier"]
    fn replay_prefix_matches_independent_physical_chunks() -> Result<()> {
        let pack = std::path::PathBuf::from(std::env::var("DS4_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = (0..2311).map(|i| 1000 + (i * 37 % 7800) as u32).collect();
        let mut model = Model::open(&pack, &tok, [0, 1], 4096, 512)?;
        assert!(model.bounded_replay && model.prefix.enabled());
        let mut idle = model.start_request(ids[..1701].to_vec(), 4, 0.)?;
        let mut cold = model.start_request(ids.clone(), 4, 0.)?;
        let mut short = model.start_request(ids[..1701].to_vec(), 4, 0.)?;
        assert_eq!((idle.pos, cold.pos, short.pos), (0, 0, 0));
        // 1536 is a final, non-geometric reusable checkpoint for the short
        // request. Process it independently through the idle entry point.
        idle.points = vec![1536];
        while idle.pos < 1536 {
            model.prefill_step(&mut idle, true)?;
        }
        while short.pos < 1536 {
            model.prefill_step(&mut short, false)?;
        }
        assert_eq!(
            idle.cache.encode_snapshot(1536)?,
            short.cache.encode_snapshot(1536)?
        );
        assert_eq!(
            idle.draft.as_ref().unwrap().snapshot(&mut model.rt, 1536)?,
            short
                .draft
                .as_ref()
                .unwrap()
                .snapshot(&mut model.rt, 1536)?
        );
        model.store_prefill(&idle, true)?;
        let mut branch = model.start_request(ids, 4, 0.)?;
        assert_eq!(branch.pos, 1536);
        let mut samples = Vec::new();
        for session in [&mut cold, &mut branch] {
            let mut out = Vec::new();
            while !session.finished {
                out.extend(model.step_batch(&mut [session]).pop().unwrap()?.tokens);
            }
            samples.push((out, session.cache.encode_snapshot(session.pos)?));
        }
        assert_eq!(samples[0].0, samples[1].0);
        ensure!(
            samples[0].1 == samples[1].1,
            "restored continuation diverged"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK, DS4_DRAFTER=code, independent prefix tiers and both inference GPUs"]
    fn deferred_decoder_rebuilds_every_target_and_draft_checkpoint() -> Result<()> {
        let pack = std::path::PathBuf::from(std::env::var("DS4_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let text: String = (0..1400)
            .map(|i| {
                format!(
                    "def checksum_{i}(x):\n    return (x * {} + {}) % 65519\n",
                    2 * i + 1,
                    i * 31
                )
            })
            .collect();
        let prompt = tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = &prompt.get_ids()[..9607];
        let extended = [ids, &prompt.get_ids()[9607..9615]].concat();
        for chunk in [64, 127] {
            let mut model = Model::open(&pack, &tok, [0, 1], 16384, chunk)?;
            assert!(model.prefix.enabled() && model.spec_k > 0);
            let mut control = model.start_request(ids.to_vec(), 12, 0.)?;
            let mut trial = model.start_request(ids.to_vec(), 12, 0.)?;
            let mut uncached = model.start_request(extended.clone(), 12, 0.)?;
            assert_eq!((control.pos, trial.pos, uncached.pos), (0, 0, 0));
            let ram = SwapStore::new(512 << 20, 0, None)?;
            let mut control_prefix = PrefixCache::new(&pack, chunk, 16384)?;
            let mut rotated = false;
            let mut compared = 0;
            while !control.finished {
                model.prune_prefill_decoder = false;
                std::mem::swap(&mut model.prefix, &mut control_prefix);
                let a = model.step_batch(&mut [&mut control]).pop().unwrap()?;
                std::mem::swap(&mut model.prefix, &mut control_prefix);
                model.prune_prefill_decoder = true;
                let b = model.step_batch(&mut [&mut trial]).pop().unwrap()?;
                assert_eq!((a.tokens, a.eos, a.finished), (b.tokens, b.eos, b.finished));
                assert_eq!(control.pos, trial.pos);
                let pos = trial.pos;
                if trial.is_prefill() && trial.cache.has_deferred_decoder_window() && !rotated {
                    model.suspend(&mut trial, &ram)?;
                    model.resume(&mut trial)?;
                    rotated = true;
                }
                if trial.points.contains(&pos) {
                    let expected = control.cache.encode_snapshot(pos)?;
                    let actual = trial.cache.encode_snapshot(pos)?;
                    ensure!(
                        actual == expected,
                        "target checkpoint mismatch at {pos}, chunk {chunk}"
                    );
                    let expected = control
                        .draft
                        .as_ref()
                        .unwrap()
                        .snapshot(&mut model.rt, pos)?;
                    let actual = trial.draft.as_ref().unwrap().snapshot(&mut model.rt, pos)?;
                    ensure!(
                        actual == expected,
                        "draft checkpoint mismatch at {pos}, chunk {chunk}"
                    );
                    compared += 1;
                }
            }
            assert!(rotated && compared == trial.points.len());
            let mut cached = model.start_request(extended.clone(), 12, 0.)?;
            assert_eq!(cached.pos, (ids.len() - 1) / chunk * chunk);
            let mut outputs = Vec::new();
            for (session, prune) in [(&mut uncached, false), (&mut cached, true)] {
                model.prune_prefill_decoder = prune;
                let mut out = Vec::new();
                while !session.finished {
                    out.extend(model.step_batch(&mut [session]).pop().unwrap()?.tokens);
                }
                outputs.push(out);
            }
            assert_eq!(outputs[0], outputs[1]);
        }
        Ok(())
    }

    #[test]
    fn idle_checkpoints_are_aligned_bounded_and_include_the_last_reusable_token_block() {
        for (start, last) in [(0, 524224), (2752, 6848), (0, 512), (64, 128), (128, 128)] {
            let points = idle_checkpoints(start, last);
            assert!(points.len() <= 8);
            assert!(points
                .iter()
                .all(|&p| p > start && p <= last && p % PREFIX_BLOCK_TOKENS == 0));
            assert!(points.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(points.last().copied(), (start < last).then_some(last));
        }
    }

    #[test]
    fn live_payload_checks_trailer_and_lengths() {
        let target = [42; 16];
        let mut bytes = target.to_vec();
        bytes.extend_from_slice(b"draft");
        bytes.extend_from_slice(&5u64.to_le_bytes());
        bytes.extend_from_slice(b"DS4LIVE1");
        assert_eq!(
            rotation_payload(&bytes).unwrap(),
            (&target[..], &b"draft"[..])
        );
        for short in [
            &bytes[..0],
            &bytes[..8],
            &bytes[1..],
            &bytes[..bytes.len() - 1],
        ] {
            assert!(rotation_payload(short).is_err());
        }
        let len = bytes.len();
        bytes[len - 16..len - 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(rotation_payload(&bytes).is_err());
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_live_session_rotates_before_prefill_mid_prompt_and_during_sampled_decode() -> Result<()>
    {
        ensure!(
            std::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(std::env::var("DS4_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let req = serde_json::json!({
            "messages":[{"role":"user","content": format!(
                "Transcript {}. Print the numbers from one through one hundred, one number per line. Start immediately with one.", rand::random::<u64>()
            )}],"reasoning_effort":"none"});
        let (chat, _, _) = crate::chat::render(&req)?;
        let ids = chat.encode(&tok, &plain, None)?;
        let mut model = Model::open(&pack, &tok, [0, 1], 256, 8)?;
        model.spec_k = 4; // The base pack also ships its three learned MTP stages.
        let mut reference = model.start_request(ids.clone(), 16, 0.5)?;
        let mut rotated = model.start_request(ids, 16, 0.5)?;
        reference.rng = Some(StdRng::seed_from_u64(194));
        rotated.rng = reference.rng.clone();
        let dir = tempfile::tempdir()?;
        let ram = SwapStore::new(32 << 20, 0, None)?;
        let disk = SwapStore::new(0, 32 << 20, Some(dir.path().to_owned()))?;
        let tiny = SwapStore::new(1, 0, None)?;
        let (mut before, mut mid, mut decoding) = (false, false, false);
        let mut ticks = 0;
        while !reference.finished {
            let pos = rotated.pos;
            before |= pos == 0;
            mid |= pos > 0 && rotated.is_prefill();
            decoding |= !rotated.is_prefill();
            let target = rotated.cache.encode_snapshot(pos)?;
            let draft = rotated
                .draft
                .as_ref()
                .unwrap()
                .rotation_snapshot(&mut model.rt, pos)?;
            if ticks < 2 {
                assert!(model.suspend(&mut rotated, &tiny).is_err());
                assert!(!rotated.is_suspended() && rotated.draft.is_some());
            }
            let store = if ticks % 2 == 0 { &ram } else { &disk };
            model.suspend(&mut rotated, store)?;
            assert!(rotated.is_suspended() && rotated.draft.is_none());
            assert_eq!(
                rotated.cache.encode_snapshot(0)?,
                AttentionState::default().encode_snapshot(0)?
            );
            if ticks == 0 {
                // A malformed drafter can fail after decoding a valid target.
                // Preserve the failed handle and keep all state unpublished.
                let saved = rotated.suspended.take().unwrap();
                let mut broken = saved.read()?.to_vec();
                broken[target.len()] ^= 1;
                rotated.suspended = Some(store.put(broken)?);
                assert!(model.resume(&mut rotated).is_err());
                assert!(rotated.is_suspended() && rotated.draft.is_none());
                assert_eq!(
                    rotated.cache.encode_snapshot(0)?,
                    AttentionState::default().encode_snapshot(0)?
                );
                rotated.suspended = Some(saved);
            }
            let mut both = model
                .step_batch(&mut [&mut rotated, &mut reference])
                .into_iter();
            assert!(both.next().unwrap().is_err());
            let expected = both.next().unwrap()?;
            assert_eq!(rotated.processed_tokens(), pos);
            model.resume(&mut rotated)?;
            assert_eq!(rotated.cache.encode_snapshot(pos)?, target);
            assert_eq!(
                rotated
                    .draft
                    .as_ref()
                    .unwrap()
                    .rotation_snapshot(&mut model.rt, pos)?,
                draft
            );
            assert_eq!(store.stats().ram_bytes + store.stats().disk_bytes, 0);
            let got = model.step_batch(&mut [&mut rotated]).pop().unwrap()?;
            assert_eq!(
                (got.tokens, got.eos, got.finished),
                (expected.tokens, expected.eos, expected.finished)
            );
            assert_eq!(
                (rotated.pos, rotated.emitted, &rotated.ids),
                (reference.pos, reference.emitted, &reference.ids)
            );
            ticks += 1;
        }
        assert!(before && mid && decoding);
        assert!(ram.stats().ram_reads > 0 && disk.stats().disk_reads > 0);
        Ok(())
    }

    #[test]
    fn decode_warm_up_wave_respects_the_resident_limit() {
        assert_eq!(warm_up_wave(6), Some((6, 4)));
        assert_eq!(warm_up_wave(5), Some((5, 4)));
        assert_eq!(warm_up_wave(4), Some((4, 4)));
        assert_eq!(warm_up_wave(3), Some((3, 3)));
        assert_eq!(warm_up_wave(2), Some((2, 2)));
        assert_eq!(warm_up_wave(1), None);
    }

    #[test]
    fn warm_up_prompt_matches_the_prompt_only_generator() {
        // The prompt-only warm-up generated its prompt inline; keep it identical.
        let mut x = 0x9e37_79b9u32;
        let inline: Vec<u32> = (0..24776)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                1000 + x % 100_000
            })
            .collect();
        assert_eq!(warm_up_tokens(0x9e37_79b9, 24776), inline);
        assert!(warm_up_tokens(0, 64).iter().all(|&t| (1000..101_000).contains(&t)));
    }

    #[test]
    fn independent_sessions_emit_verified_tokens_and_count_eos_once() {
        fn sequence(limit: usize) -> Session {
            let ids = vec![5, 6, 7];
            Session {
                home: None,
                prompt_len: ids.len(),
                pos: ids.len(),
                limit,
                temperature: 0.,
                rng: None,
                suspended: None,
                cache: AttentionState::default(),
                draft: None,
                lookup: prompt_lookup::PromptLookup::new(&ids, Default::default()),
                stats: DraftStats::default(),
                points: vec![],
                next_point: 0,
                reused: 0,
                started: std::time::Instant::now(),
                emitted: 0,
                finished: false,
                warm_proposal: vec![],
                ids,
            }
        }
        let mut length = sequence(3);
        let mut stop = sequence(12);
        let first = length.emit(vec![], 20);
        assert_eq!(first.tokens, [20]);
        assert!(!first.finished && !first.eos);
        assert_eq!(length.ids[length.pos], 20);
        let last = length.emit(vec![30], 40);
        assert_eq!(last.tokens, [30, 40]);
        assert!(last.finished && !last.eos);
        assert_eq!(length.emitted, 3);
        assert_eq!(stop.emitted, 0);
        let first = stop.emit(vec![], 22);
        assert_eq!(first.tokens, [22]);
        let last = stop.emit(vec![90, 91], 1);
        assert_eq!(last.tokens, [90, 91]);
        assert!(last.finished && last.eos);
        assert_eq!(stop.emitted, 4);
    }

    #[test]
    fn prefix_boundaries_and_draft_observations_cover_each_live_window() {
        assert_eq!(checkpoints(1025, 64), [256, 512, 1024]);
        assert_eq!(checkpoints(1050, 48), [384, 768, 1024]);
        assert!(checkpoints(33, 32).is_empty());
        assert!(checkpoints(32, 32).is_empty());
        assert_eq!(checkpoints(25_625, 8192), [8192, 16384, 24576, 25600]);
        assert_eq!(checkpoints(505_082, 8192).last(), Some(&505_024));
        assert_eq!(prefill_rows(24576, 25625, 8192, Some(25600)), 1024);
        assert_eq!(prefill_rows(25600, 25625, 8192, Some(25600)), 25);
        assert_eq!(prefill_rows(0, 25625, 8192, Some(8192)), 8192);
        // For each saved point and the final decode, every live row lies in
        // an observed chunk even for widths that do not divide 128.
        for chunk in [1, 3, 48, 64, 127, 255, 512, 8192] {
            let prompt: usize = 1803;
            let mut observed = vec![false; prompt];
            let mut horizons = checkpoints(prompt, chunk);
            horizons.push(prompt);
            for pos in (0..prompt).step_by(chunk) {
                let end = (pos + chunk).min(prompt);
                let next = horizons.iter().copied().find(|&h| h > pos).unwrap();
                if end > next.saturating_sub(128) {
                    observed[pos..end].fill(true);
                }
            }
            for h in horizons {
                assert!(observed[h.saturating_sub(128)..h].iter().all(|&v| v));
            }
        }
    }

    #[test]
    fn learned_attempt_with_zero_confident_rows_counts_as_a_draft_round() {
        let mut stats = DraftStats::default();
        stats.record(ProposalSource::Learned, 0, 0);
        stats.record(ProposalSource::Learned, 5, 3);
        stats.record(ProposalSource::Lookup, 8, 4);
        stats.record(ProposalSource::Target, 0, 0);
        assert_eq!(
            (
                stats.learned.rounds,
                stats.learned.proposed,
                stats.learned.accepted
            ),
            (2, 5, 3)
        );
        assert_eq!(
            (
                stats.lookup.rounds,
                stats.lookup.proposed,
                stats.lookup.accepted
            ),
            (1, 8, 4)
        );
    }

    #[test]
    fn speculative_acceptance_draws_once_per_position_until_mismatch_or_eos() -> Result<()> {
        let proposed = [3, 5, 7];
        for (draws, expected) in [
            (vec![2], (0, 2)),
            (vec![3, 2], (1, 2)),
            (vec![3, 5, 8], (2, 8)),
            (vec![3, 5, 7, 9], (3, 9)),
            (vec![3, 1], (1, 1)),
        ] {
            let mut seen = Vec::new();
            assert_eq!(
                verify_proposals(&proposed, |row| {
                    seen.push(row);
                    Ok(draws[row])
                })?,
                expected
            );
            assert_eq!(seen, (0..draws.len()).collect::<Vec<_>>());
        }
        assert_eq!(verify_proposals(&[3, 1], |row| Ok([3, 1][row]))?, (1, 1));
        assert_eq!(verify_proposals(&[], |_| Ok(0))?, (0, 0));
        Ok(())
    }
}
