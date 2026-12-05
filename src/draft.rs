//! DSpark's noise block is refined by three MTP layers, then a rank-256
//! Markov head conditions each proposed token on the one proposed before it.
use crate::{
    draft_attention::DraftAttention,
    model::residual,
    moe,
    runtime::{Dev, Runtime},
};
use anyhow::{ensure, Context, Result};

#[path = "confidence.rs"]
pub(crate) mod confidence;

pub struct DraftState {
    attention: DraftAttention,
    trace: Option<Vec<f32>>,
    /// `DS4_TREE_PROBE=1`: the drafter's runner-up at the first position.
    pub(crate) runner_up: Option<u32>,
}
impl DraftState {
    pub fn new() -> Self {
        Self {
            attention: DraftAttention::default(),
            trace: None,
            runner_up: None,
        }
    }
    pub fn ready(&self, pos: usize) -> bool {
        self.attention.ready(pos)
    }
    pub fn snapshot(&self, rt: &mut Runtime, pos: usize) -> Result<Vec<u8>> {
        self.attention.snapshot(rt, pos)
    }
    pub fn restore(rt: &mut Runtime, pos: usize, bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            attention: DraftAttention::restore(rt, pos, bytes)?,
            trace: None,
            runner_up: None,
        })
    }
    pub(crate) fn rotation_snapshot(&self, rt: &mut Runtime, pos: usize) -> Result<Vec<u8>> {
        self.attention
            .encode_rotation(rt, pos, self.trace.as_deref())
    }
    pub(crate) fn restore_rotation(rt: &mut Runtime, pos: usize, bytes: &[u8]) -> Result<Self> {
        let (attention, trace) = DraftAttention::decode_rotation(rt, pos, bytes)?;
        Ok(Self { attention, trace, runner_up: None })
    }
    pub(crate) fn release_device(self) {
        self.attention.release_device();
    }
    pub fn observe(
        &mut self,
        rt: &mut Runtime,
        features: &Dev,
        pos: usize,
        committed_rows: usize,
    ) -> Result<()> {
        self.attention.observe(rt, features, pos, committed_rows)
    }
    pub fn report_confidence(&mut self, kept: usize, accepted: usize) {
        if let Some(scores) = self.trace.take() {
            if std::env::var("DS4_CONFIDENCE_TRACE").as_deref() == Ok("1") {
                eprintln!("draft-confidence kept={kept} accepted={accepted} scores={scores:?}");
            }
        }
    }
    pub fn propose(
        &mut self,
        rt: &mut Runtime,
        pos: usize,
        seed: u32,
        width: usize,
        concurrent_sessions: usize,
    ) -> Result<Vec<u32>> {
        propose_many(
            rt,
            &mut [DraftInput {
                home: None,
                state: self,
                pos,
                seed,
                width,
            }],
            concurrent_sessions,
            None,
        )?
        .pop()
        .context("missing draft result")
    }
}

pub(crate) struct DraftInput<'a> {
    pub state: &'a mut DraftState,
    /// The session's home device (see `Runtime::set_home`).
    pub home: Option<i32>,
    pub pos: usize,
    pub seed: u32,
    pub width: usize,
}

// Sharing the feed-forward and head weights saves a traversal per additional
// request. Noise seeds, attention rings, Markov chains, and confidence decisions
// belong to the originating sequence. Proposing never commits any KV.
pub(crate) fn propose_many(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    concurrent_sessions: usize,
    adaptive_cost: Option<confidence::CostCurve>,
) -> Result<Vec<Vec<u32>>> {
    ensure!(!requests.is_empty(), "empty draft batch");
    ensure!(
        concurrent_sessions >= requests.len(),
        "draft batch exceeds active sessions"
    );
    let mut noise = Vec::new();
    for r in requests.iter() {
        ensure!(
            (1..=16).contains(&r.width),
            "DSpark proposal length out of range"
        );
        noise.push(r.seed);
        noise.resize(noise.len() + r.width - 1, 128799);
    }
    let rows = noise.len();
    let mut h = residual::embed(rt, &noise)?;
    let mut mix = residual::initial_mix(rt, rows)?;
    for stage in 0..3 {
        let stem = format!("mtp.{stage}");
        let x = residual::prepare(rt, &stem, "attn", &h, &mut mix, rows)?;
        let y = if let [r] = requests {
            r.state.attention.forward(rt, stage, &x, r.pos, r.width)?
        } else {
            let mut all = rt.buffer(x.len())?;
            let mut offset = 0;
            for r in requests.iter_mut() {
                let part = rt.slice(&x, offset, r.width * crate::model::DIM)?;
                let y = r
                    .state
                    .attention
                    .forward(rt, stage, &part, r.pos, r.width)?;
                rt.copy_into(&mut all, offset, &y)?;
                offset += y.len();
            }
            all
        };
        residual::expand(rt, &mut h, &y, &mix, rows)?;
        drop((x, y));
        let x = residual::prepare(rt, &stem, "ffn", &h, &mut mix, rows)?;
        let x = moe::draft_forward(rt, stage, &x, rows)?;
        residual::expand(rt, &mut h, &x, &mix, rows)?;
    }
    let x = residual::readout(rt, &h, &mut mix, "mtp.2.norm.weight", 0, rows)?;
    let logits = rt.linear_dev("head.weight", &x, rows, 1)?;
    let gate = confidence::Gate::configured(concurrent_sessions, requests.len())?;
    let batch_budget = gate
        .as_ref()
        .filter(|_| requests.len() > 1)
        .and_then(confidence::Gate::batch_budget_per_request)
        .map(|n| n.saturating_mul(requests.len()));
    let probe = std::env::var("DS4_TREE_PROBE").as_deref() == Ok("1");
    if !probe && batch_select() {
        let proposals = select_batched(rt, requests, gate.as_ref(), &logits, &h, &mix, rows)?;
        if requests.len() == 1 {
            return Ok(proposals);
        }
        return allocate_budgets(requests, proposals, gate.as_ref(), batch_budget, adaptive_cost);
    }
    if let [r] = requests {
        let ids = if probe {
            let (ids, runner) = rt.markov_probe(&logits, r.seed, r.width)?;
            r.state.runner_up = Some(runner);
            ids
        } else {
            rt.markov(&logits, r.seed, r.width)?
        };
        return Ok(vec![finish_proposal(rt, r, gate.as_ref(), &h, &mix, &ids)?]);
    }
    let mut proposals = Vec::with_capacity(requests.len());
    let mut offset = 0;
    for r in requests.iter_mut() {
        let logits = rt.slice(&logits, offset * 129280, r.width * 129280)?;
        let ids = if probe {
            let (ids, runner) = rt.markov_probe(&logits, r.seed, r.width)?;
            r.state.runner_up = Some(runner);
            ids
        } else {
            rt.markov(&logits, r.seed, r.width)?
        };
        let result = if gate.is_some() {
            let hc = h.len() / rows;
            let mc = mix.len() / rows;
            let hidden = rt.slice(&h, offset * hc, r.width * hc)?;
            let mixture = rt.slice(&mix, offset * mc, r.width * mc)?;
            finish_proposal(rt, r, gate.as_ref(), &hidden, &mixture, &ids)?
        } else {
            rt.token_ids(&ids)?
        };
        proposals.push(result);
        offset += r.width;
    }
    allocate_budgets(requests, proposals, gate.as_ref(), batch_budget, adaptive_cost)
}

/// Shared-budget and adaptive truncation of grouped proposals (unchanged
/// from the per-request selection path; only moved so both paths use it).
fn allocate_budgets(
    requests: &mut [DraftInput<'_>],
    mut proposals: Vec<Vec<u32>>,
    gate: Option<&confidence::Gate>,
    batch_budget: Option<usize>,
    adaptive_cost: Option<confidence::CostCurve>,
) -> Result<Vec<Vec<u32>>> {
    if let Some(budget) = batch_budget {
        let curves = requests
            .iter_mut()
            .map(|r| {
                r.state
                    .trace
                    .take()
                    .context("missing DSpark confidence curve for batch allocation")
            })
            .collect::<Result<Vec<_>>>()?;
        let kept = confidence::allocate_batch_budget(&curves, budget)?;
        for (proposal, keep) in proposals.iter_mut().zip(kept) {
            proposal.truncate(keep);
        }
    } else if gate.is_some_and(confidence::Gate::adaptive_budget) {
        let curves = requests
            .iter_mut()
            .map(|r| {
                r.state
                    .trace
                    .take()
                    .context("missing DSpark confidence curve for adaptive allocation")
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(cost) = adaptive_cost {
            let kept = confidence::allocate_cost_aware(&curves, &cost)?;
            let fallback_threshold = gate
                .expect("adaptive gate exists")
                .fallback_threshold();
            let fallback_budget = curves
                .iter()
                .map(|curve| {
                    curve
                        .iter()
                        .position(|&p| p < fallback_threshold)
                        .unwrap_or(curve.len())
                })
                .sum();
            trace_budget(
                "adaptive",
                kept.iter().sum(),
                curves.iter().map(Vec::len).sum(),
                Some(fallback_budget),
                Some(&cost),
            );
            for (proposal, keep) in proposals.iter_mut().zip(kept) {
                proposal.truncate(keep);
            }
        } else {
            let threshold = gate
                .expect("adaptive gate exists")
                .fallback_threshold();
            for (proposal, curve) in proposals.iter_mut().zip(curves) {
                let keep = curve
                    .iter()
                    .position(|&p| p < threshold)
                    .unwrap_or(curve.len());
                proposal.truncate(keep);
            }
            trace_budget(
                "confidence-fallback",
                proposals.iter().map(Vec::len).sum(),
                0,
                None,
                None,
            );
        }
    }
    Ok(proposals)
}

fn trace_budget(
    kind: &str,
    selected: usize,
    available: usize,
    fallback: Option<usize>,
    cost: Option<&confidence::CostCurve>,
) {
    if std::env::var("DS4_ADAPTIVE_DRAFT_BUDGET_TRACE").as_deref() != Ok("1") {
        return;
    }
    static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let step = STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if step % 32 == 0 {
        if let Some(cost) = cost {
            eprintln!("adaptive-draft-budget mode={kind} selected={selected}/{available} confidence_budget={} base_rows={} sampling_requests={} cost_shapes={} draft_us={:.1} verify_points={:?}",
                      fallback.unwrap_or_default(), cost.base_rows, cost.sampling_requests, cost.verify_points.len(), cost.draft_ns / 1000.,
                      cost.verify_points.iter().map(|(rows, ns)| (*rows, (*ns / 1000.).round())).collect::<Vec<_>>());
        } else {
            eprintln!("adaptive-draft-budget mode={kind} selected={selected}");
        }
    }
}

fn finish_proposal(
    rt: &mut Runtime,
    r: &mut DraftInput<'_>,
    gate: Option<&confidence::Gate>,
    h: &Dev,
    mix: &Dev,
    ids: &Dev,
) -> Result<Vec<u32>> {
    if let Some(gate) = gate {
        let (proposals, trace) = gate.evaluate(rt, h, mix, r.seed, ids)?;
        r.state.trace = trace;
        Ok(proposals)
    } else {
        rt.token_ids(ids)
    }
}

const VOCAB: usize = 129280;

unsafe extern "C" {
    fn ds4_markov(
        device: i32,
        emb: *const std::ffi::c_void,
        head: *const std::ffi::c_void,
        base: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
    ) -> i32;
}

/// `DS4_DRAFT_BATCH_SELECT=1`: enqueue every request's Markov chain and
/// confidence head, then read all ids and confidence logits back in one
/// synchronous copy. The per-request path slices the head logits, hidden
/// and mixing rows into new buffers (device copies) and waits on two
/// read-backs per request, so the GPU idles while the host issues the next
/// request. Same kernels, same inputs and the same per-request host checks:
/// proposals and confidence curves are identical.
fn batch_select() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DRAFT_BATCH_SELECT").as_deref() == Ok("1"))
}

/// Row offset of each request in the grouped draft block, and the total.
fn selection_offsets(widths: impl IntoIterator<Item = usize>) -> (Vec<usize>, usize) {
    let mut offsets = Vec::new();
    let mut total = 0;
    for width in widths {
        offsets.push(total);
        total += width;
    }
    (offsets, total)
}

/// Per-request results from the combined read-back: ids in `host[..total]`,
/// confidence logits (with a gate) in `host[total..2 * total]`. Requests are
/// checked in order, ids before confidence, as the per-request path does.
fn split_selection(
    host: &[f32],
    widths: &[usize],
    gate: Option<&confidence::Gate>,
) -> Result<Vec<(Vec<u32>, Option<Vec<f32>>)>> {
    let (offsets, total) = selection_offsets(widths.iter().copied());
    ensure!(
        host.len() == if gate.is_some() { 2 * total } else { total },
        "invalid DSpark selection read-back"
    );
    widths
        .iter()
        .zip(offsets)
        .map(|(&width, offset)| {
            let ids = &host[offset..offset + width];
            match gate {
                Some(gate) => gate.finish_host(ids, &host[total + offset..total + offset + width]),
                None => Ok((confidence::ids_from_host(ids)?, None)),
            }
        })
        .collect()
}

fn select_batched(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    gate: Option<&confidence::Gate>,
    logits: &Dev,
    h: &Dev,
    mix: &Dev,
    rows: usize,
) -> Result<Vec<Vec<u32>>> {
    let widths: Vec<usize> = requests.iter().map(|r| r.width).collect();
    let (offsets, total) = selection_offsets(widths.iter().copied());
    let hc = h.len() / rows.max(1);
    let mc = mix.len() / rows.max(1);
    ensure!(
        total == rows
            && logits.len() == rows * VOCAB
            && logits.device() == rt.device
            && (gate.is_none()
                || (h.len() == rows * 4 * crate::model::DIM && mix.len() == rows * 24)),
        "invalid DSpark selection input"
    );
    let emb = rt.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
    let head = rt.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
    // Each Markov position fully rewrites the scratch before reading it, and
    // the launches are ordered on one stream, so one scratch serves all.
    let mut tmp = rt.buffer(VOCAB.div_ceil(64) * 2)?;
    let mut out = rt.buffer(if gate.is_some() { 2 * total } else { total })?;
    for (r, &offset) in requests.iter().zip(&offsets) {
        ensure!(
            r.seed < VOCAB as u32 && (1..=16).contains(&r.width),
            "invalid Markov input"
        );
        let ids = unsafe { out.as_mut_ptr().add(offset) };
        let e = unsafe {
            ds4_markov(
                rt.device,
                emb,
                head,
                logits.as_ptr().add(offset * VOCAB),
                tmp.as_mut_ptr(),
                ids,
                r.seed as i32,
                r.width as i32,
                VOCAB as i32,
            )
        };
        ensure!(e == 0, "CUDA Markov selection failed ({e})");
        if gate.is_some() {
            let scores = unsafe { out.as_mut_ptr().add(total + offset) };
            confidence::launch(
                rt,
                unsafe { h.as_ptr().add(offset * hc) },
                unsafe { mix.as_ptr().add(offset * mc) },
                ids,
                r.seed,
                scores,
                r.width,
            )?;
        }
    }
    let host = rt.to_host(&out)?;
    drop((tmp, out));
    let selected = split_selection(&host, &widths, gate)?;
    Ok(requests
        .iter_mut()
        .zip(selected)
        .map(|(r, (proposal, trace))| {
            if gate.is_some() {
                r.state.trace = trace;
            }
            proposal
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-request path's host steps, copied from `Runtime::token_ids`
    /// and `Gate::evaluate` + `confidence::select` before the batched
    /// selection existed: ids first, then the confidence gate.
    fn legacy(
        ids: &[f32],
        scores: Option<&[f32]>,
        threshold: f32,
        adaptive: bool,
        trace: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        let mut proposed = ids
            .iter()
            .map(|&x| {
                ensure!(
                    (0.0..129280.0).contains(&x),
                    "invalid or nonfinite logits during token selection"
                );
                Ok(x as u32)
            })
            .collect::<Result<Vec<u32>>>()?;
        let Some(logits) = scores else {
            return Ok((proposed, None));
        };
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "nonfinite DSpark confidence logit"
        );
        let scores: Vec<f32> = logits.iter().map(|v| 1. / (1. + (-v).exp())).collect();
        let keep = scores
            .iter()
            .position(|&v| v < threshold)
            .unwrap_or(scores.len());
        if !adaptive {
            proposed.truncate(keep);
        }
        Ok((proposed, trace.then_some(scores)))
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn id(&mut self) -> f32 {
            (self.next() % 129280) as f32
        }
        fn logit(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 1000. - 10.
        }
    }

    type Selected = Result<Vec<(Vec<u32>, Option<Vec<f32>>)>>;

    fn same(a: &Selected, b: &Selected) -> bool {
        match (a, b) {
            (Ok(a), Ok(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|((ia, ta), (ib, tb))| {
                        ia == ib
                            && match (ta, tb) {
                                (None, None) => true,
                                (Some(x), Some(y)) => {
                                    x.len() == y.len()
                                        && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
                                }
                                _ => false,
                            }
                    })
            }
            (Err(a), Err(b)) => a.to_string() == b.to_string(),
            _ => false,
        }
    }

    /// Batched layout: every request's ids, then every request's logits.
    fn run_both(
        widths: &[usize],
        ids: &[Vec<f32>],
        logits: &[Vec<f32>],
        gate: Option<(f32, bool, bool)>,
    ) -> (Selected, Selected) {
        let mut host: Vec<f32> = ids.concat();
        if gate.is_some() {
            host.extend(logits.concat());
        }
        let g = gate.map(|(t, a, tr)| confidence::Gate::for_test(t, a, tr));
        let batched = split_selection(&host, widths, g.as_ref());
        let reference = ids
            .iter()
            .zip(logits)
            .map(|(i, l)| match gate {
                Some((t, a, tr)) => legacy(i, Some(l), t, a, tr),
                None => legacy(i, None, 0., false, false),
            })
            .collect();
        (batched, reference)
    }

    #[test]
    fn batched_selection_matches_per_request_selection() {
        let mut rng = Lcg(0x5eed);
        let shapes: [&[usize]; 6] = [
            &[7, 7, 7, 7, 7, 7],
            &[7],
            &[1],
            &[3, 16, 2],
            &[7, 1, 7, 5, 7],
            &[16; 6],
        ];
        let gates = [
            None,
            Some((0., false, false)),
            Some((0.4, false, false)),
            Some((0.5, false, true)),
            Some((0.9, false, false)),
            Some((1.0, false, true)),
            Some((0., true, true)),
            Some((0.5, true, true)),
        ];
        let mut cases = 0;
        for round in 0..200 {
            for widths in shapes {
                for gate in gates {
                    let ids: Vec<Vec<f32>> =
                        widths.iter().map(|&w| (0..w).map(|_| rng.id()).collect()).collect();
                    let mut logits: Vec<Vec<f32>> =
                        widths.iter().map(|&w| (0..w).map(|_| rng.logit()).collect()).collect();
                    if round % 50 == 7 {
                        logits[widths.len() - 1][0] = f32::NAN;
                    }
                    let (a, b) = run_both(widths, &ids, &logits, gate);
                    assert!(same(&a, &b), "widths {widths:?} gate {gate:?} round {round}");
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 200 * 6 * 8);
    }

    #[test]
    fn batched_selection_fails_on_the_same_invalid_values() {
        let widths = [3, 4, 2];
        let ids = vec![vec![5., 6., 7.], vec![1., 2., 3., 4.], vec![9., 10.]];
        let logits = vec![vec![1.; 3], vec![1.; 4], vec![1.; 2]];
        for bad in [129280., -1., f32::NAN, f32::INFINITY] {
            for request in 0..3 {
                let mut ids = ids.clone();
                ids[request][0] = bad;
                for gate in [None, Some((0.4, false, true))] {
                    let (a, b) = run_both(&widths, &ids, &logits, gate);
                    assert!(a.is_err() && same(&a, &b), "bad id {bad} in {request}");
                }
            }
        }
        // An invalid id is reported before a nonfinite logit of the same request.
        let mut bad_ids = ids.clone();
        bad_ids[1][2] = -3.;
        let mut bad_logits = logits.clone();
        bad_logits[1][0] = f32::NAN;
        let (a, b) = run_both(&widths, &bad_ids, &bad_logits, Some((0.4, false, false)));
        assert!(a.is_err() && same(&a, &b));
        let (a, b) = run_both(&widths, &ids, &bad_logits, Some((0.4, false, false)));
        assert!(a.is_err() && same(&a, &b));
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn cuda_batched_selection_matches_per_request_kernels() -> Result<()> {
        use std::path::PathBuf;
        ensure!(
            std::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(std::env::var("DS4_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let widths = [7, 3, 7, 1, 7, 5];
        let rows: usize = widths.iter().sum();
        let mut rng = Lcg(17);
        let logits: Vec<f32> = (0..rows * VOCAB).map(|_| rng.logit()).collect();
        let h: Vec<f32> = (0..rows * 4 * crate::model::DIM).map(|_| rng.logit() / 10.).collect();
        let mix: Vec<f32> = (0..rows * 24).map(|_| rng.logit() / 10.).collect();
        let (logits, h, mix) = (rt.to_device(&logits)?, rt.to_device(&h)?, rt.to_device(&mix)?);
        let seeds: Vec<u32> = widths.iter().map(|_| rng.id() as u32).collect();
        for gate in [None, Some(confidence::Gate::for_test(0.4, false, true))] {
            let mut states: Vec<DraftState> = widths.iter().map(|_| DraftState::new()).collect();
            let mut inputs: Vec<DraftInput<'_>> = states
                .iter_mut()
                .zip(widths.iter().zip(&seeds))
                .map(|(state, (&width, &seed))| DraftInput { state, home: None, pos: 0, seed, width })
                .collect();
            let batched = select_batched(&mut rt, &mut inputs, gate.as_ref(), &logits, &h, &mix, rows)?;
            let traces: Vec<_> = inputs.iter_mut().map(|r| r.state.trace.take()).collect();
            let mut offset = 0;
            for (i, r) in inputs.iter_mut().enumerate() {
                let part = rt.slice(&logits, offset * VOCAB, r.width * VOCAB)?;
                let ids = rt.markov(&part, r.seed, r.width)?;
                let hidden = rt.slice(&h, offset * 4 * crate::model::DIM, r.width * 4 * crate::model::DIM)?;
                let mixture = rt.slice(&mix, offset * 24, r.width * 24)?;
                let expected = finish_proposal(&mut rt, r, gate.as_ref(), &hidden, &mixture, &ids)?;
                assert_eq!(batched[i], expected, "request {i}");
                let trace = r.state.trace.take();
                assert_eq!(
                    traces[i].as_ref().map(|t| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    trace.as_ref().map(|t| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    "confidence curve {i}"
                );
                offset += r.width;
            }
        }
        Ok(())
    }

    #[test]
    fn selection_layout_and_read_back_size() {
        assert_eq!(selection_offsets([7, 3, 16]), (vec![0, 7, 10], 26));
        assert_eq!(selection_offsets(std::iter::empty()), (vec![], 0));
        let gate = confidence::Gate::for_test(0.4, false, false);
        assert!(split_selection(&[1.; 5], &[3, 2], Some(&gate)).is_err());
        assert!(split_selection(&[1.; 10], &[3, 2], Some(&gate)).is_ok());
        assert!(split_selection(&[1.; 5], &[3, 2], None).is_ok());
    }
}
