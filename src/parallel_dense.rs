//! Output-row tensor parallelism. Each direction owns independent, growing
//! staging buffers; DEFAULT streams own the input and joined output lifetimes.
use super::{checked, ds_alloc_f32_mode, finish_transient_allocation, ds_dense_growth, ds_free, ds_set_device, ds_upload, Matrix};
use crate::moe::MoeCache;
use anyhow::{bail, ensure, Context, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr,
};

unsafe extern "C" {
    fn ds_tp_new(owner: i32, peer: i32, out: *mut *mut c_void) -> i32;
    fn ds_tp_destroy(link: *mut c_void);
    fn ds_tp_project(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        out: *mut f32,
        home_parts: *mut f32,
        peer_input: *mut f32,
        peer_parts: *mut f32,
        home_wire: *mut f32,
        peer_wire: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    fn ds_tp_project_split(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        input: *const f32,
        out_home: *mut f32,
        peer_input: *mut f32,
        out_peer: *mut f32,
        home_wire: *mut f32,
        peer_wire: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    fn ds_tp_project_halves(
        link: *mut c_void,
        owner_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        home_weight: *const c_void,
        peer_weight: *const c_void,
        x_home: *const f32,
        x_peer_half: *const f32,
        x_full: *mut f32,
        out: *mut f32,
        home_parts: *mut f32,
        peer_input: *mut f32,
        peer_parts: *mut f32,
        home_send: *mut f32,
        home_receive: *mut f32,
        peer_send: *mut f32,
        peer_receive: *mut f32,
        peer_result: *mut f32,
        rows: i32,
        cols: i32,
        batch: i32,
        mode: i32,
        round: i32,
        prefill: i32,
        mx_tiles: i32,
    ) -> i32;
    fn cudaGetErrorString(code: i32) -> *const c_char;
}

fn cuda(code: i32) -> Result<()> {
    if code < 0 {
        return checked(code);
    }
    if code != 0 {
        bail!(
            "parallel dense CUDA: {}",
            unsafe { CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy()
        );
    }
    Ok(())
}

pub(super) fn eligible(rows: usize, cols: usize, groups: usize, mode: i32) -> bool {
    groups == 1
        && matches!(mode, 2 | 3 | 4 | 7)
        && rows.is_multiple_of(128)
        && cols.is_multiple_of(32)
        && rows.saturating_mul(cols) >= (32 << 20)
}

pub(super) struct PeerWeight {
    device: i32,
    ptr: *mut c_void,
}

impl PeerWeight {
    pub(super) fn ptr(&self) -> *const c_void {
        self.ptr
    }
}
impl Drop for PeerWeight {
    fn drop(&mut self) {
        unsafe { ds_free(self.device, self.ptr) };
    }
}
impl PeerWeight {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload(
        cache: &mut MoeCache,
        owner: i32,
        peer: i32,
        weights: &[u8],
        scales: *const u8,
        half: usize,
        cols: usize,
        mode: i32,
        transient: usize,
    ) -> Result<Self> {
        checked(unsafe { ds_set_device(peer) })?;
        let result = (|| {
            cache.reserve(peer, transient)?;
            let mut ptr = ptr::null_mut();
            let elements = half
                .checked_mul(cols)
                .context("tensor parallel size overflow")?;
            let offset = elements
                .checked_mul(if matches!(mode, 3 | 7) { 2 } else { 1 })
                .context("parallel weight offset overflow")?;
            ensure!(
                weights.len()
                    == offset
                        .checked_mul(2)
                        .context("parallel weight size overflow")?,
                "invalid TP shard weight size"
            );
            let scales = if scales.is_null() {
                ptr::null()
            } else {
                unsafe { scales.add((half / 32) * (cols / 32)) }
            };
            checked(unsafe {
                ds_upload(
                    peer,
                    &mut ptr,
                    weights[offset..].as_ptr().cast(),
                    scales.cast(),
                    half.try_into()?,
                    cols.try_into()?,
                    mode,
                )
            })?;
            Ok(Self { device: peer, ptr })
        })();
        checked(unsafe { ds_set_device(owner) })?;
        result
    }
}

struct Staging {
    device: i32,
    ptr: *mut f32,
    capacity: usize,
}
impl Staging {
    fn new(device: i32) -> Self {
        Self {
            device,
            ptr: ptr::null_mut(),
            capacity: 0,
        }
    }
    fn grow(&mut self, len: usize, cache: &mut MoeCache) -> Result<()> {
        self.grow_with(len, |device, len| {
            let bytes = len.checked_mul(size_of::<f32>()).context("TP staging size overflow")?;
            checked(unsafe { ds_set_device(device) })?;
            cache.reserve_transient(device, bytes)?;
            let mut ptr = ptr::null_mut();
            let status = unsafe { ds_alloc_f32_mode(device, &mut ptr, len, cache.pooled_scratch()) };
            finish_transient_allocation(cache, device, len, &mut ptr, status, "tp-staging")
                .with_context(|| format!("growing TP staging on device {device} ({bytes} bytes)"))?;
            Ok(ptr)
        })
    }

    fn grow_with(&mut self, len: usize, allocate: impl FnOnce(i32, usize) -> Result<*mut f32>) -> Result<()> {
        if self.capacity >= len {
            return Ok(());
        }
        let ptr = allocate(self.device, len)?;
        let old = std::mem::replace(
            self,
            Self {
                device: self.device,
                ptr,
                capacity: len,
            },
        );
        drop(old);
        Ok(())
    }
}
impl Drop for Staging {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ds_free(self.device, self.ptr.cast()) };
        }
    }
}

struct Link {
    raw: *mut c_void,
    home_input: Staging,
    home_receive: Staging,
    peer_receive: Staging,
    peer_result: Staging,
    home_parts: Staging,
    peer_input: Staging,
    peer_parts: Staging,
    home_wire: Staging,
    peer_wire: Staging,
    packed_wire: bool,
}
impl Link {
    fn new(home: i32, peer: i32) -> Result<Self> {
        let mut raw = ptr::null_mut();
        cuda(unsafe { ds_tp_new(home, peer, &mut raw) })?;
        Ok(Self {
            raw,
            home_input: Staging::new(home),
            home_receive: Staging::new(home),
            peer_receive: Staging::new(peer),
            peer_result: Staging::new(peer),
            home_parts: Staging::new(home),
            peer_input: Staging::new(peer),
            peer_parts: Staging::new(peer),
            home_wire: Staging::new(home),
            peer_wire: Staging::new(peer),
            packed_wire: std::env::var_os("DS4_TP_DENSE_BF16_WIRE").is_some_and(|v| v == "1"),
        })
    }
}
impl Drop for Link {
    fn drop(&mut self) {
        unsafe { ds_tp_destroy(self.raw) };
    }
}

pub(super) struct ParallelDense([Link; 2]);
impl ParallelDense {
    pub(super) fn new(devices: [i32; 2]) -> Result<Self> {
        let [a, b] = devices;
        let links = [Link::new(a, b)?, Link::new(b, a)?];
        checked(unsafe { ds_set_device(a) })?;
        Ok(Self(links))
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x: *const f32,
        y: *mut f32,
        batch: usize,
        prefill: bool,
        mx_tiles: i32,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let link = self
            .0
            .iter_mut()
            .find(|l| l.home_parts.device == w.device)
            .context("invalid tensor parallel owner")?;
        let result = (|| {
            let rows: i32 = w.rows.try_into()?;
            let cols: i32 = w.cols.try_into()?;
            let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
            let n_output = batch.checked_mul(w.rows).context("TP output overflow")?;
            ensure!(n_output <= i32::MAX as usize, "TP result too large");
            let batch: i32 = batch.try_into()?;
            link.home_parts.grow(n_output, cache)?;
            link.peer_input.grow(n_input, cache)?;
            link.peer_parts.grow(n_output / 2, cache)?;
            let packed = link.packed_wire && w.mode == 4 && batch > 128 && prefill;
            let (home_wire, peer_wire) = if packed {
                link.home_wire.grow(n_input.div_ceil(2), cache)?;
                let returned = if w.round_output { n_output / 2 } else { 0 };
                link.peer_wire
                    .grow(n_input.max(returned).div_ceil(2), cache)?;
                (link.home_wire.ptr, link.peer_wire.ptr)
            } else {
                (ptr::null_mut(), ptr::null_mut())
            };
            for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer.device)] {
                let extra = unsafe {
                    ds_dense_growth(ctx, rows / 2, cols, batch, 1, w.mode, rows, prefill.into())
                };
                if extra > 0 {
                    checked(unsafe { ds_set_device(dev) })?;
                    cache.reserve(dev, extra)?;
                }
            }
            cuda(unsafe {
                ds_tp_project(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x,
                    y,
                    link.home_parts.ptr,
                    link.peer_input.ptr,
                    link.peer_parts.ptr,
                    home_wire,
                    peer_wire,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    prefill.into(),
                    mx_tiles,
                )
            })
        })();
        // Cache reservations and partial allocation failures may leave the peer current.
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }
}

impl ParallelDense {
    fn link(&mut self, w: &Matrix) -> Result<&mut Link> {
        self.0
            .iter_mut()
            .find(|l| l.home_parts.device == w.device)
            .context("invalid tensor parallel owner")
    }

    /// Head-parallel prefill: the output-row halves stay on the device that
    /// computed them (`out_home`: rows [0, rows/2), `out_peer`: the rest).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_split(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x: *const f32,
        out_home: *mut f32,
        out_peer: *mut f32,
        batch: usize,
        mx_tiles: i32,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let link = self.link(w)?;
        let result = (|| {
            let (rows, cols): (i32, i32) = (w.rows.try_into()?, w.cols.try_into()?);
            let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
            link.peer_input.grow(n_input, cache)?;
            let packed = link.packed_wire && w.mode == 4 && batch > 128;
            let (home_wire, peer_wire) = if packed {
                link.home_wire.grow(n_input.div_ceil(2), cache)?;
                link.peer_wire.grow(n_input.div_ceil(2), cache)?;
                (link.home_wire.ptr, link.peer_wire.ptr)
            } else {
                (ptr::null_mut(), ptr::null_mut())
            };
            let batch: i32 = batch.try_into()?;
            for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer.device)] {
                let extra =
                    unsafe { ds_dense_growth(ctx, rows / 2, cols, batch, 1, w.mode, rows, 1) };
                if extra > 0 {
                    checked(unsafe { ds_set_device(dev) })?;
                    cache.reserve(dev, extra)?;
                }
            }
            cuda(unsafe {
                ds_tp_project_split(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x,
                    out_home,
                    link.peer_input.ptr,
                    out_peer,
                    home_wire,
                    peer_wire,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    1,
                    mx_tiles,
                )
            })
        })();
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }

    /// Head-parallel prefill: the input arrives as column halves on the two
    /// devices; the output is gathered on the owner exactly like `project`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_halves(
        &mut self,
        cache: &mut MoeCache,
        w: &Matrix,
        home_ctx: *mut c_void,
        peer_ctx: *mut c_void,
        x_home: *const f32,
        x_peer_half: *const f32,
        y: *mut f32,
        batch: usize,
        mx_tiles: i32,
    ) -> Result<()> {
        let peer = w.peer.as_ref().context("missing peer weight")?;
        let link = self.link(w)?;
        let result = (|| {
            let (rows, cols): (i32, i32) = (w.rows.try_into()?, w.cols.try_into()?);
            let n_input = batch.checked_mul(w.cols).context("TP input overflow")?;
            let n_output = batch.checked_mul(w.rows).context("TP output overflow")?;
            link.home_input.grow(n_input, cache)?;
            link.home_parts.grow(n_output, cache)?;
            link.peer_input.grow(n_input, cache)?;
            link.peer_parts.grow(n_output / 2, cache)?;
            // bf16 wires (two values per f32 slot): input halves each way and
            // the peer's output half.
            let wire = n_input.div_ceil(4);
            link.home_wire.grow(wire, cache)?;
            link.peer_wire.grow(wire, cache)?;
            link.home_receive.grow(wire, cache)?;
            link.peer_receive.grow(wire, cache)?;
            link.peer_result.grow(n_output.div_ceil(4), cache)?;
            let batch: i32 = batch.try_into()?;
            for (ctx, dev) in [(home_ctx, w.device), (peer_ctx, peer.device)] {
                let extra =
                    unsafe { ds_dense_growth(ctx, rows / 2, cols, batch, 1, w.mode, rows, 1) };
                if extra > 0 {
                    checked(unsafe { ds_set_device(dev) })?;
                    cache.reserve(dev, extra)?;
                }
            }
            cuda(unsafe {
                ds_tp_project_halves(
                    link.raw,
                    home_ctx,
                    peer_ctx,
                    w.ptr,
                    peer.ptr,
                    x_home,
                    x_peer_half,
                    link.home_input.ptr,
                    y,
                    link.home_parts.ptr,
                    link.peer_input.ptr,
                    link.peer_parts.ptr,
                    link.home_wire.ptr,
                    link.home_receive.ptr,
                    link.peer_wire.ptr,
                    link.peer_receive.ptr,
                    link.peer_result.ptr,
                    rows,
                    cols,
                    batch,
                    w.mode,
                    w.round_output.into(),
                    1,
                    mx_tiles,
                )
            })
        })();
        checked(unsafe { ds_set_device(w.device) })?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{ds_project, Runtime};
    use std::path::Path;

    #[test]
    fn tp_staging_growth_recovers_only_malloc_failure_before_replacing_storage() {
        use super::super::finish_f32_allocation;
        use std::mem::ManuallyDrop;
        const LEN: usize = 12_669_440 / size_of::<f32>();
        for (pooled, first, retry, progress, expected_retries, success) in [
            (true, 0, 0, false, 0, true),
            (true, -1, 0, true, 0, false), // setup/publication error
            (true, 2, 0, false, 1, true),
            (true, 2, -1, true, 1, false),
            (true, 2, 2, false, 1, false), // exhausted eligible victims
            (true, 2, 2, true, 2, true),
            (false, 2, 2, true, 1, false),
        ] {
            let mut retries = 0;
            let mut pressure = Vec::new();
            // Sentinels are not CUDA allocations. Never hand one to a destructor.
            let mut old = 0.;
            let mut new = 0.;
            let old_ptr = if success { ptr::null_mut() } else { &mut old };
            let mut staging = ManuallyDrop::new(Staging { device: 1, ptr: old_ptr, capacity: LEN / 2 });
            let result = staging.grow_with(LEN, |device, len| {
                assert_eq!((device, len * size_of::<f32>()), (1, 12_669_440));
                finish_f32_allocation(first, pooled, || {
                    retries += 1;
                    if retries == 1 { retry } else { 0 }
                }, |again| {
                    pressure.push(again);
                    Ok(!again || progress)
                })?;
                Ok(&mut new)
            });
            assert_eq!((retries, result.is_ok()), (expected_retries, success));
            assert_eq!(pressure.len(), usize::from(first == 2) + usize::from(pooled && first == 2 && retry == 2));
            if success {
                assert_eq!((staging.ptr, staging.capacity), (&mut new as *mut _, LEN));
                staging.grow_with(LEN, |_, _| panic!("capacity hit retried")).unwrap();
            } else {
                assert_eq!((staging.ptr, staging.capacity), (old_ptr, LEN / 2));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_matrix(
        cache: &mut MoeCache,
        owner: i32,
        peer: i32,
        mode: i32,
        weights: &[u8],
        scales: &[u8],
        rows: usize,
        cols: usize,
        split: bool,
    ) -> Result<Matrix> {
        let local = if split { rows / 2 } else { rows };
        let data = weights.as_ptr().cast();
        let scale_ptr = if scales.is_empty() {
            ptr::null()
        } else {
            scales.as_ptr()
        };
        let other = if split {
            Some(PeerWeight::upload(
                cache, owner, peer, weights, scale_ptr, local, cols, mode, 0,
            )?)
        } else {
            None
        };
        let mut raw = ptr::null_mut();
        checked(unsafe {
            ds_upload(
                owner,
                &mut raw,
                data,
                scale_ptr.cast(),
                local as i32,
                cols as i32,
                mode,
            )
        })?;
        Ok(Matrix {
            full: std::ptr::null_mut(),
            peer: other,
            device: owner,
            ptr: raw,
            rows,
            cols,
            mode,
            round_output: mode != 3 && mode != 7,
        })
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and two peer-accessible inference GPUs"]
    fn wide_bf16_wire_matches_f32_transport_with_both_return_formats() -> Result<()> {
        let pack = std::env::var("DS4_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        let (rows, cols, batch) = (1024, 256, 131);
        let weights: Vec<_> = (0..rows * cols).map(|i| (i * 37 % 77 + 11) as u8).collect();
        let scales = vec![127; rows * cols / 1024];
        let input: Vec<_> = (0..batch * cols)
            .map(|i| ((i * 79 % 193) as f32 - 96.3) / 17.1)
            .collect();
        assert!(input.iter().any(|&x| half::bf16::from_f32(x).to_f32() != x));
        for owner in [0, 1] {
            rt.layer(if owner == 0 { 0 } else { 20 })?;
            let mut matrix = upload_matrix(
                &mut rt.moe_cache,
                owner,
                1 - owner,
                4,
                &weights,
                &scales,
                rows,
                cols,
                true,
            )?;
            let x = rt.to_device(&input)?;
            for round in [false, true] {
                matrix.round_output = round;
                let mut results = Vec::new();
                for packed in [false, true] {
                    for link in &mut parallel.0 {
                        link.packed_wire = packed;
                    }
                    let mut out = rt.buffer(batch * rows)?;
                    parallel.project(
                        &mut rt.moe_cache,
                        &matrix,
                        rt.contexts[&owner],
                        rt.contexts[&(1 - owner)],
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        batch,
                        true,
                        1,
                    )?;
                    results.push(rt.to_host(&out)?);
                }
                assert_eq!(results[0], results[1], "owner {owner}, rounded {round}");
                assert_eq!(
                    results[1]
                        .chunks_exact(rows)
                        .flat_map(|row| &row[rows / 2..])
                        .all(|&v| half::bf16::from_f32(v).to_f32() == v),
                    round
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires DS4_TEST_PACK and CUDA_VISIBLE_DEVICES set to two peer-accessible inference GPUs"]
    fn peer_dense_preserves_shard_order_and_split_k_in_both_directions() -> Result<()> {
        ensure!(
            std::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let pack = std::env::var("DS4_TEST_PACK")?;
        let mut rt = Runtime::open(Path::new(&pack), [0, 1])?;
        let mut parallel = ParallelDense::new([0, 1])?;
        let (rows, cols) = (2048usize, 1024usize);
        let mut state = 17u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 23) as i32 - 256) as f32 / 32.
        };
        for mode in [2, 4, 3, 7] {
            let (data, scales) = if mode == 2 || mode == 4 {
                // E4M3 normal numbers with both signs and independently varying block scales.
                let weights = (0..rows * cols)
                    .map(|_| {
                        let v = next();
                        (((v.abs() * 9.) as u8) + 16) | if v < 0. { 0x80 } else { 0 }
                    })
                    .collect::<Vec<_>>();
                let scales = (0..(rows / 32) * (cols / 32))
                    .map(|i| (125 + (i * 17) % 5) as u8)
                    .collect();
                (weights, scales)
            } else {
                let words = (0..rows * cols)
                    .flat_map(|_| half::bf16::from_f32(next()).to_le_bytes())
                    .collect();
                (words, vec![])
            };
            let mut matrices = Vec::new();
            for (owner, peer) in [(0, 1), (1, 0)] {
                matrices.push((
                    upload_matrix(
                        &mut rt.moe_cache,
                        owner,
                        peer,
                        mode,
                        &data,
                        &scales,
                        rows,
                        cols,
                        false,
                    )?,
                    upload_matrix(
                        &mut rt.moe_cache,
                        owner,
                        peer,
                        mode,
                        &data,
                        &scales,
                        rows,
                        cols,
                        true,
                    )?,
                ));
            }
            let mut pending = Vec::new();
            let mut shapes = vec![
                (1usize, false, 1),
                (8, false, 1),
                (129, true, 1),
                (129, false, 1),
                (3, false, 1),
            ];
            if mode == 4 {
                shapes.extend([(33, true, 2), (64, true, 4), (129, true, 4)]);
            } else if mode == 7 {
                shapes.extend([
                    (9, false, 2),
                    (16, false, 2),
                    (17, false, 4),
                    (32, false, 4),
                    (49, false, 4),
                    (97, false, 4),
                    (129, false, 4),
                    (511, false, 4),
                    (512, false, 4),
                ]);
            }
            for (batch, prefill, tiles) in shapes {
                for (owner, (full, shards)) in matrices.iter().enumerate() {
                    rt.layer(if owner == 0 { 0 } else { 20 })?;
                    let input: Vec<_> = (0..batch * cols).map(|_| next()).collect();
                    let x = rt.to_device(&input)?;
                    let mut expected = rt.buffer(batch * rows)?;
                    let mut out = rt.buffer(batch * rows)?;
                    let ctx = rt.contexts[&(owner as i32)];
                    let other = rt.contexts[&(1 - owner as i32)];
                    checked(unsafe {
                        ds_project(
                            ctx,
                            full.ptr,
                            x.as_ptr(),
                            expected.as_mut_ptr(),
                            rows as i32,
                            cols as i32,
                            batch as i32,
                            1,
                            mode,
                            full.round_output.into(),
                            prefill.into(),
                            1,
                            rows as i32,
                        )
                    })?;
                    parallel.project(
                        &mut rt.moe_cache,
                        shards,
                        ctx,
                        other,
                        x.as_ptr(),
                        out.as_mut_ptr(),
                        batch,
                        prefill,
                        tiles,
                    )?;
                    pending.push((expected, out));
                }
            }
            for (expected, out) in pending {
                let a = rt.to_host(&expected)?;
                let b = rt.to_host(&out)?;
                // GEMM may choose a different reduction tree when output width changes.
                // Packed kernels retain the original split count and identical outputs.
                if mode == 2 {
                    for (a, b) in a.into_iter().zip(b) {
                        assert!(
                            (a - b).abs() <= a.abs().max(b.abs()) / 128. + 1e-4,
                            "sharded GEMM {a} vs {b}"
                        );
                    }
                } else {
                    assert_eq!(a, b, "packed mode {mode}");
                }
            }
        }
        Ok(())
    }
}
