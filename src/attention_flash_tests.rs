#[test]
fn flash_pair_retires_partial_submissions_before_reusing_page_state() {
    use std::cell::Cell;
    for failure in [Some(0), Some(1), Some(2), None] {
        let submitted = Cell::new(0);
        let pending = Cell::new(false);
        let mut drains = 0;
        let mut mirrored = 64;
        let submit = |step| {
            assert_eq!(submitted.get(), step);
            submitted.set(step + 1);
            pending.set(true);
            ensure!(failure != Some(step), "injected fault after partial submission");
            Ok(())
        };
        let result = checked_flash_pair(|| submit(0), || submit(1), || submit(2), || {
            drains += 1;
            pending.set(false);
        }, Some(&mut mirrored), 128);
        if let Some(step) = failure {
            assert!(result.is_err());
            assert_eq!((submitted.get(), drains, pending.get(), mirrored), (step + 1, 1, false, 64));
        } else {
            assert!(result.is_ok());
            assert_eq!((submitted.get(), drains, pending.get(), mirrored), (3, 0, true, 128));
        }
    }
}

#[test]
#[ignore = "requires two CUDA devices"]
fn cuda_flash_pair_error_drains_submitted_owner_and_peer_work() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    unsafe extern "C" {
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaLaunchHostFunc(stream: *mut c_void, callback: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
    }
    extern "C" fn finish(data: *mut c_void) {
        std::thread::sleep(std::time::Duration::from_millis(25));
        unsafe { &*data.cast::<AtomicUsize>() }.fetch_add(1, Ordering::SeqCst);
    }
    let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
    ensure!(owner != peer, "pair test requires different devices");
    for failure in [0, 1, 2] {
        let finished = AtomicUsize::new(0);
        let mut mirrored = 16;
        let submit = |step, device| {
            cuda_ok(unsafe { cudaSetDevice(device) }, "selecting test device")?;
            cuda_ok(unsafe {
                cudaLaunchHostFunc(ptr::null_mut(), finish, (&finished as *const AtomicUsize).cast_mut().cast())
            }, "submitting delayed work")?;
            ensure!(step != failure, "injected attention failure");
            Ok(())
        };
        let result = checked_flash_pair(|| submit(0, owner), || submit(1, peer), || submit(2, owner),
            || unsafe { ds4_attn_drain_pair(owner, peer) }, Some(&mut mirrored), 32);
        assert_eq!(result.unwrap_err().to_string(), "injected attention failure");
        assert_eq!(finished.load(Ordering::SeqCst), failure + 1);
        assert_eq!(mirrored, 16);
    }
    Ok(())
}

// The host oracle uses an exactly zero query head and sink, for which the
// output is the arithmetic mean of visible values plus one zero-valued sink.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
fn cuda_flash_mla_matches_cpu_mean_and_scalar_attention() -> Result<()> {
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    for (pos, rows, width) in [
        (0usize, 5usize, 0usize),
        (0, 7, 13),
        (313, 9, 512),
        (371, 257, 65),
    ] {
        // Make the window's first 448 components exactly representable by the
        // serving cache (FP8 QDQ). Rotary components keep their full BF16.
        let window = |rows: usize, seed| {
            let mut v: Vec<_> = (0..rows * DIM).map(|j| sample(j + seed)).collect();
            for row in v.chunks_exact_mut(DIM) {
                fp8_qdq(&mut row[..NOPE], 64);
            }
            v
        };
        let prior = window(2 * WINDOW, 3);
        let current = window(rows, 11);
        let compressed = window(width + 5, 341);
        let mut source = Rows::default();
        pack_values(&compressed, source.packed.for_append());
        let cache = source.on(dev, None)?;
        let to_device_window = |w: &[f32]| {
            upload(
                dev,
                &w.iter()
                    .map(|&x| bf16::from_f32(x).to_bits())
                    .collect::<Vec<_>>(),
            )
        };
        let prior_gpu = to_device_window(&prior)?;
        let current_gpu = to_device_window(&current)?;
        let queries: Vec<_> = (0..rows * HEADS * DIM)
            .map(|j| {
                if (j / DIM) % HEADS == 0 {
                    0.
                } else {
                    sample(j + 97)
                }
            })
            .collect();
        let sinks: Vec<_> = (0..HEADS)
            .map(|h| if h == 0 { 0. } else { sample(h + 119) * 4. })
            .collect();
        let ids: Vec<_> = (0..rows * width)
            .map(|i| {
                let (t, j) = (i / width, i % width);
                if t % 7 == 0 || (t + j) % 13 == 0 {
                    -1
                } else {
                    ((j * 57 + t) % (width + 5)) as i32
                }
            })
            .collect();
        let q = upload(dev, &queries)?;
        let sink = upload(dev, &sinks)?;
        let ids_gpu = upload(dev, &ids)?;
        let out = upload(dev, &vec![f32::NAN; queries.len()])?;
        let scratch = GpuBuffer::new(dev)?;
        // Replay with a fresh window uses pos=0 and a populated compressed
        // source (the second case). Other cases cross ring and query-tile edges.
        let needed = unsafe {
            ds4_attn_flash_bytes(pos as i32, rows as i32, (width + 5) as i32, width as i32)
        };
        scratch.write(&vec![0xffu8; needed])?;
        cuda_ok(
            unsafe {
                ds4_attn_flash(
                    dev,
                    scratch.ptr.as_ptr(),
                    q.data(),
                    prior_gpu.data(),
                    current_gpu.data(),
                    pos as i32,
                    rows as i32,
                    cache,
                    (width + 5) as i32,
                    ids_gpu.data(),
                    width as i32,
                    sink.data(),
                    out.data(),
                )
            },
            "FlashInfer MLA fixture",
        )?;
        assert_eq!(unsafe { ds4_attn_capacity(scratch.ptr.as_ptr()) }, needed);
        let mut actual = vec![0f32; queries.len()];
        read(&out, &mut actual)?;
        // Call the unmodified FlashInfer kernel with an independent host-built
        // page table. It contains the complete ring followed by the chunk:
        // physical IDs and dummy placement differ from the native compact view.
        let host_pages = |values: &[f32]| {
            let mut records = Vec::new();
            pack_values(values, &mut records);
            let n = records.len() / KV_BYTES;
            let mut pages = vec![0u8; (n + 1).div_ceil(64) * 64 * KV_BYTES];
            for (i, row) in records.as_chunks::<KV_BYTES>().0.iter().enumerate() {
                let page = i / 64 * 64 * KV_BYTES;
                let payload = page + (i % 64) * 576;
                let footer = page + 64 * 576 + (i % 64) * 8;
                pages[payload..payload + 576].copy_from_slice(&row[..576]);
                pages[footer..footer + 8].copy_from_slice(&row[576..]);
            }
            upload(dev, &pages)
        };
        let swa = host_pages(&[prior.as_slice(), current.as_slice()].concat())?;
        let extra = host_pages(&compressed)?;
        let padded = width.next_multiple_of(64);
        let mut si = vec![(2 * WINDOW + rows) as i32; rows * WINDOW];
        let mut ei = vec![(width + 5) as i32; rows * padded];
        let (mut sl, mut el) = (Vec::new(), Vec::new());
        for t in 0..rows {
            let end = pos + t + 1;
            sl.push(end.min(WINDOW) as i32);
            for (j, i) in (end.saturating_sub(WINDOW)..end).enumerate() {
                si[t * WINDOW + j] = if i < pos {
                    i % (2 * WINDOW)
                } else {
                    2 * WINDOW + i - pos
                } as i32;
            }
            let chosen: Vec<_> = ids[t * width..(t + 1) * width]
                .iter()
                .copied()
                .filter(|k| *k >= 0)
                .collect();
            ei[t * padded..t * padded + chosen.len()].copy_from_slice(&chosen);
            el.push(chosen.len() as i32);
        }
        let (si, ei, sl, el) = (
            upload(dev, &si)?,
            upload(dev, &ei)?,
            upload(dev, &sl)?,
            upload(dev, &el)?,
        );
        let qb = to_device_window(&queries)?;
        let output = upload(dev, &vec![0xffffu16; queries.len()])?;
        let lse = upload(dev, &vec![f32::NAN; rows * HEADS])?;
        unsafe extern "C" {
            fn ds4_flash_launch(
                q: *const u16,
                swa: *const u8,
                si: *const i32,
                sl: *const i32,
                extra: *const u8,
                ei: *const i32,
                el: *const i32,
                width: i32,
                rows: i32,
                sink: *const f32,
                out: *mut u16,
                lse: *mut f32,
                heads: i32,
            ) -> i32;
        }
        cuda_ok(
            unsafe {
                ds4_flash_launch(
                    qb.data(),
                    swa.data(),
                    si.data(),
                    sl.data(),
                    extra.data(),
                    ei.data(),
                    el.data(),
                    padded as i32,
                    rows as i32,
                    sink.data(),
                    output.data(),
                    lse.data(),
                    HEADS as i32,
                )
            },
            "independent FlashInfer page reference",
        )?;
        let mut reference_bits = vec![0u16; queries.len()];
        read(&output, &mut reference_bits)?;
        for (i, (&a, &b)) in actual.iter().zip(&reference_bits).enumerate() {
            assert_eq!(
                a,
                bf16::from_bits(b).to_f32(),
                "FlashInfer page reference pos={pos} row component={i}"
            );
        }
        cuda_ok(
            unsafe {
                ds4_attn_sparse(
                    dev,
                    scratch.ptr.as_ptr(),
                    q.data(),
                    prior_gpu.data(),
                    current_gpu.data(),
                    pos as i32,
                    0,
                    WINDOW as i32,
                    0,
                    cache,
                    ids_gpu.data(),
                    width as i32,
                    sink.data(),
                    rows as i32,
                    out.data(),
                )
            },
            "scalar MLA reference",
        )?;
        let mut reference = vec![0f32; queries.len()];
        read(&out, &mut reference)?;
        let (mut err, mut norm, mut max) = (0f64, 0f64, 0f32);
        for (&a, &b) in actual.iter().zip(&reference) {
            assert!(a.is_finite() && b.is_finite());
            err += f64::from(a - b).powi(2);
            norm += f64::from(b).powi(2);
            max = max.max((a - b).abs());
        }
        let relative = (err / norm).sqrt();
        eprintln!("FlashInfer parity pos={pos} rows={rows} width={width} relative={relative:.6} max={max:.6}");
        assert!(
            // Nonrotary value MMA uses E4M3 probabilities, compared to BF16 in the scalar kernel.
            relative < 0.05 && max < 0.1,
            "relative={relative} max={max}"
        );
        for t in 0..rows {
            let end = pos + t + 1;
            let mut mean = [0f32; DIM];
            let mut count = 1;
            let mut add = |row: &[f32]| {
                for (a, b) in mean.iter_mut().zip(row) {
                    *a += b;
                }
                count += 1;
            };
            for i in end.saturating_sub(WINDOW)..end {
                let row = if i < pos {
                    &prior[(i % (2 * WINDOW)) * DIM..]
                } else {
                    &current[(i - pos) * DIM..]
                };
                add(&row[..DIM]);
            }
            for &id in &ids[t * width..(t + 1) * width] {
                if id >= 0 {
                    add(&compressed[id as usize * DIM..][..DIM]);
                }
            }
            for (j, a) in mean.into_iter().enumerate() {
                let b = actual[t * HEADS * DIM + j];
                assert!(
                    (a / count as f32 - b).abs() < 0.004,
                    "CPU mean at pos={pos} row={t} component={j}: {a}/{count} vs {b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn flash_prefill_workspace_bounds_query_tiles_and_repacked_history() {
    let bytes = |pos, rows, keys, width| unsafe { ds4_attn_flash_bytes(pos, rows, keys, width) };
    // Each removed head saves its BF16 query/output tiles and one FP32 LSE per row.
    let half = unsafe { ds4_attn_flash_bytes_heads(9000, 8192, 524288, 512, 32) };
    assert_eq!(bytes(9000, 8192, 524288, 512) - half, 256 * 32 * (2 * 2 * DIM + 4));
    // Beyond the query tile, each additional 64 rows requires one SWA page.
    assert_eq!(
        bytes(9000, 8192, 524288, 512) - bytes(9000, 4096, 524288, 512),
        4096 * KV_BYTES
    );
    assert_eq!(
        bytes(9000, 8192, 524288, 512) - bytes(9000, 8192, 262144, 512),
        262144 * KV_BYTES
    );
    assert_eq!(bytes(128, 256, 0, 0), bytes(524288, 256, 524288, 0));
}

unsafe extern "C" {
    fn ds4_flash_lse_floats(rows: i32, heads: i32) -> usize;
    fn ds4_attn_flash_lse_layout(
        pos: i32,
        batch: i32,
        compressed_rows: i32,
        width: i32,
        heads: i32,
        lse: *mut usize,
        swa_ids: *mut usize,
        lse_end: *mut usize,
    );
}

// 2026-12-05 Xid 31: the 32-head (head-parallel) launch used an LSE row
// stride of 64 against a `rows * 32` LSE slice, so the upper rows' LSE floats
// landed in the window-index slice that the same launch reads.
#[test]
fn flash_lse_writes_stay_below_window_indices() {
    assert_eq!(unsafe { ds4_flash_lse_floats(0, 32) }, 0);
    assert_eq!(unsafe { ds4_flash_lse_floats(256, 32) }, 256 * 32);
    assert_eq!(unsafe { ds4_flash_lse_floats(256, 64) }, 256 * 64);
    let mut legacy_overlaps = 0;
    for heads in [32usize, 64] {
        for (pos, compressed, width) in [(0, 0, 0), (9000, 2250, 512), (524288, 131072, 512)] {
            for batch in 1..=12288usize {
                let (mut lse, mut ids, mut end) = (0, 0, 0);
                unsafe {
                    ds4_attn_flash_lse_layout(
                        pos, batch as i32, compressed, width, heads as i32, &mut lse, &mut ids, &mut end,
                    )
                };
                assert!(
                    lse < ids && end <= ids,
                    "heads={heads} pos={pos} batch={batch}: LSE [{lse}, {end}) overlaps indices at {ids}"
                );
                // The first query tile is the largest; the old launch wrote
                // with a stride of 64 floats per row.
                let rows = batch.min(256);
                if lse + ((rows - 1) * 64 + heads) * 4 > ids {
                    assert_eq!(heads, 32, "the 64-head stride always matched its slice");
                    legacy_overlaps += 1;
                }
            }
        }
    }
    // Every 32-head call with at least two rows overlapped before the fix.
    assert_eq!(legacy_overlaps, 3 * (12288 - 1));
}

// Model-free: run the 32-head launch on a canary-filled workspace and check
// that the window indices still hold exactly what `flash_indices` wrote and
// that every LSE row of the tile landed in the LSE slice.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
fn cuda_flash_head_parallel_lse_leaves_window_indices_intact() -> Result<()> {
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    const LOCAL: usize = HEADS / 2;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    // (pos, batch): a full 256-row tile, a short call and a 200-row call
    // whose LSE slice is smaller than one tile.
    for (pos, batch) in [(300usize, 256usize), (0, 5), (371, 200)] {
        let bits = |rows: usize, seed| {
            upload(
                dev,
                &(0..rows * DIM)
                    .map(|j| bf16::from_f32(sample(j + seed)).to_bits())
                    .collect::<Vec<_>>(),
            )
        };
        let prior = bits(2 * WINDOW, 3)?;
        let current = bits(batch, 11)?;
        let q = upload(dev, &(0..batch * LOCAL * DIM).map(|j| sample(j + 97)).collect::<Vec<_>>())?;
        let sink = upload(dev, &(0..LOCAL).map(|h| sample(h + 119) * 4.).collect::<Vec<_>>())?;
        let out = upload(dev, &vec![f32::NAN; batch * LOCAL * DIM])?;
        let scratch = GpuBuffer::new(dev)?;
        let needed = unsafe { ds4_attn_flash_bytes_heads(pos as i32, batch as i32, 0, 0, LOCAL as i32) };
        scratch.write(&vec![0xffu8; needed])?;
        cuda_ok(
            unsafe {
                ds4_attn_flash_pages(
                    dev, scratch.ptr.as_ptr(), prior.data(), current.data(), pos as i32, batch as i32,
                    ptr::null(), 0, 0, LOCAL as i32,
                )
            },
            "head-parallel window pages",
        )?;
        cuda_ok(
            unsafe {
                ds4_attn_flash_heads(
                    dev, scratch.ptr.as_ptr(), q.data(), pos as i32, batch as i32, 0, ptr::null(), 0,
                    sink.data(), out.data(), LOCAL as i32,
                )
            },
            "head-parallel FlashInfer launch",
        )?;
        let mut host = vec![0u8; needed];
        read(&scratch, &mut host)?;
        let (mut lse, mut ids, mut end) = (0, 0, 0);
        unsafe {
            ds4_attn_flash_lse_layout(pos as i32, batch as i32, 0, 0, LOCAL as i32, &mut lse, &mut ids, &mut end)
        };
        assert!(end <= ids);
        let history = pos.min(WINDOW - 1);
        let tile = (batch - 1) / 256 * 256;
        for t in 0..batch - tile {
            let row_end = history + tile + t + 1;
            let n = row_end.min(WINDOW);
            for j in 0..WINDOW {
                let at = ids + (t * WINDOW + j) * 4;
                let got = i32::from_ne_bytes(host[at..at + 4].try_into()?);
                let want = if j < n { (1 + row_end - n + j) as i32 } else { 0 };
                assert_eq!(got, want, "pos={pos} batch={batch} window index row={t} col={j}");
            }
            for h in 0..LOCAL {
                let at = lse + (t * LOCAL + h) * 4;
                let value = f32::from_ne_bytes(host[at..at + 4].try_into()?);
                assert!(value.is_finite(), "pos={pos} batch={batch} LSE row={t} head={h} not written");
            }
        }
        let mut result = vec![0f32; batch * LOCAL * DIM];
        read(&out, &mut result)?;
        assert!(result.iter().all(|x| x.is_finite()));
    }
    Ok(())
}

// Context-parallel attention prototype: two partial passes over disjoint
// halves of the selected keys, merged, against the single pass.
#[test]
#[ignore = "requires DS4_TEST_DEVICE"]
fn cuda_sparse_fast_split_kv_merge_matches_single_pass() -> Result<()> {
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    for (rows, width) in [(1usize, 64usize), (9, 512), (30, 512), (61, 448)] {
        let mut compressed: Vec<f32> = (0..(width + 5) * DIM).map(|j| sample(j + 341)).collect();
        for row in compressed.chunks_exact_mut(DIM) {
            fp8_qdq(&mut row[..NOPE], 64);
        }
        let mut source = Rows::default();
        pack_values(&compressed, source.packed.for_append());
        let cache = source.on(dev, None)?;
        let queries: Vec<f32> = (0..rows * HEADS * DIM).map(|j| sample(j + 97)).collect();
        let sinks: Vec<f32> = (0..HEADS).map(|h| sample(h + 119) * 4.).collect();
        let ids: Vec<i32> = (0..rows * width)
            .map(|i| {
                let (t, j) = (i / width, i % width);
                if (t + j) % 13 == 0 {
                    -1
                } else {
                    ((j * 57 + t) % (width + 5)) as i32
                }
            })
            .collect();
        // Split by record parity: the two "GPUs" hold alternating records.
        let ids_a: Vec<i32> = ids.iter().map(|&v| if v >= 0 && v % 2 == 0 { v } else { -1 }).collect();
        let ids_b: Vec<i32> = ids.iter().map(|&v| if v >= 0 && v % 2 == 1 { v } else { -1 }).collect();
        let q = upload(dev, &queries)?;
        let sink = upload(dev, &sinks)?;
        let no_sink = upload(dev, &vec![f32::NEG_INFINITY; HEADS])?;
        let dummy_window = upload(dev, &vec![0u16; 2 * WINDOW * DIM])?;
        let ids_gpu = upload(dev, &ids)?;
        let ids_a_gpu = upload(dev, &ids_a)?;
        let ids_b_gpu = upload(dev, &ids_b)?;
        let out_ref = upload(dev, &vec![f32::NAN; queries.len()])?;
        let scratch = GpuBuffer::new(dev)?;
        let (pos, tile, span, decode) = (1000i32, 0i32, 0i32, 1i32);
        cuda_ok(
            unsafe {
                ds4_attn_sparse_fast(
                    dev,
                    scratch.ptr.as_ptr(),
                    q.data(),
                    dummy_window.data(),
                    dummy_window.data(),
                    pos,
                    tile,
                    span,
                    decode,
                    cache,
                    ids_gpu.data(),
                    width as i32,
                    sink.data(),
                    rows as i32,
                    out_ref.data(),
                )
            },
            "single-pass sparse attention",
        )?;
        let entries = rows * HEADS;
        let mut partial = |ids_dev: &GpuBuffer, sinks_dev: &GpuBuffer| -> Result<(GpuBuffer, GpuBuffer, GpuBuffer)> {
            let m = upload(dev, &vec![f32::NAN; entries])?;
            let l = upload(dev, &vec![f32::NAN; entries])?;
            let o = upload(dev, &vec![f32::NAN; queries.len()])?;
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast_partial(
                        dev,
                        scratch.ptr.as_ptr(),
                        q.data(),
                        dummy_window.data(),
                        dummy_window.data(),
                        pos,
                        tile,
                        span,
                        decode,
                        cache,
                        ids_dev.data(),
                        width as i32,
                        sinks_dev.data(),
                        rows as i32,
                        m.data(),
                        l.data(),
                        o.data(),
                    )
                },
                "partial sparse attention",
            )?;
            Ok((m, l, o))
        };
        let (ma, la, oa) = partial(&ids_a_gpu, &sink)?;
        let (mb, lb, ob) = partial(&ids_b_gpu, &no_sink)?;
        let merged = upload(dev, &vec![f32::NAN; queries.len()])?;
        cuda_ok(
            unsafe {
                ds4_attn_merge(
                    dev,
                    ma.data(),
                    la.data(),
                    oa.data(),
                    mb.data(),
                    lb.data(),
                    ob.data(),
                    entries as i32,
                    merged.data(),
                )
            },
            "merge of two partial passes",
        )?;
        let mut reference = vec![0f32; queries.len()];
        let mut actual = vec![0f32; queries.len()];
        read(&out_ref, &mut reference)?;
        read(&merged, &mut actual)?;
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let mut worst = 0f32;
        let mut sum = 0f64;
        for (r, a) in reference.iter().zip(&actual) {
            assert!(a.is_finite(), "non-finite merged output (rows {rows}, width {width})");
            let d = (r - a).abs();
            worst = worst.max(d);
            sum += d as f64;
        }
        let mean = sum / reference.len() as f64;
        eprintln!(
            "split-kv rows={rows} width={width}: max|ref|={scale:.4} worst diff={worst:.5} mean diff={mean:.6}"
        );
        // Both sides are BF16-rounded outputs of differently associated sums.
        assert!(worst <= 0.02 * scale + 1e-3, "worst diff {worst} vs scale {scale}");
        assert!(mean <= 2e-3 * scale as f64, "mean diff {mean} vs scale {scale}");
    }
    Ok(())
}

// Tree verification attention: node rows with ancestor masks and per-node
// depth against the host mean oracle (zero query head, zero sink).
#[test]
#[ignore = "requires DS4_TEST_DEVICE"]
fn cuda_sparse_fast_tree_matches_host_mean() -> Result<()> {
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        b16(((z >> 16) as f32 - 32768.) / 24491.)
    };
    let window = |rows: usize, seed: usize| {
        let mut v: Vec<f32> = (0..rows * DIM).map(|j| sample(j + seed)).collect();
        for row in v.chunks_exact_mut(DIM) {
            fp8_qdq(&mut row[..NOPE], 64);
        }
        v
    };
    // depth per node and ancestor sets (bit j = node j, including itself)
    let depth: Vec<i32> = vec![0, 1, 1, 2, 2, 3];
    let anc: Vec<u32> = vec![
        0b000001,
        0b000011,
        0b000101,
        0b001011,
        0b010101,
        0b110101,
    ];
    for (pos, width) in [(313usize, 65usize), (90, 0), (5000, 448)] {
        let n = depth.len();
        let committed = pos.min(WINDOW);
        let span = committed + n;
        let prior = window(2 * WINDOW, 3);
        let current = window(n, 11);
        let compressed = window(width + 5, 341);
        let mut source = Rows::default();
        pack_values(&compressed, source.packed.for_append());
        let cache = source.on(dev, None)?;
        let to_device_window = |w: &[f32]| {
            upload(
                dev,
                &w.iter()
                    .map(|&x| bf16::from_f32(x).to_bits())
                    .collect::<Vec<_>>(),
            )
        };
        let prior_gpu = to_device_window(&prior)?;
        let current_gpu = to_device_window(&current)?;
        let queries: Vec<f32> = (0..n * HEADS * DIM)
            .map(|j| if (j / DIM) % HEADS == 0 { 0. } else { sample(j + 97) })
            .collect();
        let sinks: Vec<f32> = (0..HEADS)
            .map(|h| if h == 0 { 0. } else { sample(h + 119) * 4. })
            .collect();
        let ids: Vec<i32> = (0..n * width)
            .map(|i| {
                let (t, j) = (i / width, i % width);
                if (t + j) % 7 == 0 {
                    -1
                } else {
                    ((j * 57 + t) % (width + 5)) as i32
                }
            })
            .collect();
        let q = upload(dev, &queries)?;
        let sink = upload(dev, &sinks)?;
        let ids_gpu = upload(dev, &ids)?;
        let depth_gpu = upload(dev, &depth)?;
        let anc_gpu = upload(dev, &anc)?;
        let out = upload(dev, &vec![f32::NAN; queries.len()])?;
        let scratch = GpuBuffer::new(dev)?;
        cuda_ok(
            unsafe {
                ds4_attn_sparse_fast_tree(
                    dev,
                    scratch.ptr.as_ptr(),
                    q.data(),
                    prior_gpu.data(),
                    current_gpu.data(),
                    pos as i32,
                    span as i32,
                    n as i32,
                    depth_gpu.data(),
                    anc_gpu.data(),
                    cache,
                    if width > 0 { ids_gpu.data() } else { ptr::null() },
                    width as i32,
                    sink.data(),
                    n as i32,
                    out.data(),
                )
            },
            "tree sparse attention",
        )?;
        let mut actual = vec![0f32; queries.len()];
        read(&out, &mut actual)?;
        for t in 0..n {
            let mut mean = [0f32; DIM];
            let mut count = 1usize; // the zero sink
            let mut add = |row: &[f32]| {
                for (a, b) in mean.iter_mut().zip(row) {
                    *a += b;
                }
                count += 1;
            };
            for p in 0..committed {
                let position = pos - committed + p;
                if position + WINDOW > pos + depth[t] as usize {
                    add(&prior[(position % (2 * WINDOW)) * DIM..][..DIM]);
                }
            }
            for j in 0..n {
                if (anc[t] >> j) & 1 == 1 {
                    add(&current[j * DIM..][..DIM]);
                }
            }
            for &id in &ids[t * width..(t + 1) * width] {
                if id >= 0 {
                    add(&compressed[id as usize * DIM..][..DIM]);
                }
            }
            let mut worst = 0f32;
            for (j, a) in mean.into_iter().enumerate() {
                let b = actual[t * HEADS * DIM + j];
                assert!(b.is_finite(), "non-finite output pos={pos} node={t}");
                worst = worst.max((a / count as f32 - b).abs());
            }
            assert!(worst < 0.004, "tree mean pos={pos} node={t}: worst diff {worst} over {count} rows");
        }
        eprintln!("tree attention pos={pos} width={width}: {n} nodes match the host mean");
    }
    Ok(())
}

// Branching Markov draft (tree speculation): chain A must equal the plain
// Markov chain; chain B starts at the runner-up of the branch step and
// continues greedily. Model-free: a small random vocabulary and tables.
#[test]
#[ignore = "requires DS4_TEST_DEVICE"]
fn cuda_markov_tree_matches_host_chain_and_runner_up() -> Result<()> {
    unsafe extern "C" {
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
    }
    let dev: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let sample = |i: usize| {
        let z = (i as u32).wrapping_mul(0x9e3779b9);
        let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
        ((z >> 16) as f32 - 32768.) / 32768.
    };
    let (vocab, rows) = (1000usize, 7usize);
    let emb: Vec<f32> = (0..vocab * 256).map(|i| b16(sample(i + 5) * 0.5)).collect();
    let head: Vec<f32> = (0..vocab * 256).map(|i| b16(sample(i + 77) * 0.5)).collect();
    let base: Vec<f32> = (0..rows * vocab).map(|i| sample(i + 991) * 3.).collect();
    let bf = |v: &[f32]| v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect::<Vec<u16>>();
    let emb_gpu = upload(dev, &bf(&emb))?;
    let head_gpu = upload(dev, &bf(&head))?;
    let base_gpu = upload(dev, &base)?;
    let scratch = upload(dev, &vec![0f32; (vocab.div_ceil(64) * 4).max(1024)])?;
    let seed = 17i32;
    // host reference: score(id | source) = sum_j emb[source][j] * head[id][j] + base[i][id]
    let score = |i: usize, source: usize, id: usize| -> f32 {
        let mut s = 0f32;
        for j in 0..256 {
            s += emb[source * 256 + j] * head[id * 256 + j];
        }
        s + base[i * vocab + id]
    };
    let ranked = |i: usize, source: usize| -> Vec<usize> {
        let mut ids: Vec<usize> = (0..vocab).collect();
        ids.sort_by(|&a, &b| {
            score(i, source, b)
                .partial_cmp(&score(i, source, a))
                .unwrap()
                .then(a.cmp(&b))
        });
        ids
    };
    // chain A on the host
    let mut chain = Vec::new();
    let mut source = seed as usize;
    for i in 0..rows {
        let best = ranked(i, source)[0];
        chain.push(best);
        source = best;
    }
    for (branch_at, branch_rows) in [(0usize, 3usize), (1, 2), (2, 4)] {
        let ids = upload(dev, &vec![f32::NAN; rows + branch_rows + 1])?;
        cuda_ok(
            unsafe {
                ds4_markov_tree(
                    dev,
                    emb_gpu.data() as *const c_void,
                    head_gpu.data() as *const c_void,
                    base_gpu.data(),
                    scratch.data(),
                    ids.data(),
                    seed,
                    rows as i32,
                    vocab as i32,
                    branch_at as i32,
                    branch_rows as i32,
                )
            },
            "branching Markov draft",
        )?;
        let mut got = vec![0f32; rows + branch_rows + 1];
        read(&ids, &mut got)?;
        let a: Vec<usize> = got[..rows].iter().map(|&v| v as usize).collect();
        let b: Vec<usize> = got[rows..rows + branch_rows].iter().map(|&v| v as usize).collect();
        // host: runner-up at the branch step, then greedy
        let src = if branch_at == 0 { seed as usize } else { chain[branch_at - 1] };
        let mut expect_b = vec![ranked(branch_at, src)[1]];
        for j in 1..branch_rows {
            let prev = expect_b[j - 1];
            expect_b.push(ranked(branch_at + j, prev)[0]);
        }
        // the plain chain for the same inputs
        let plain = upload(dev, &vec![f32::NAN; rows])?;
        cuda_ok(
            unsafe {
                ds4_markov(
                    dev,
                    emb_gpu.data() as *const c_void,
                    head_gpu.data() as *const c_void,
                    base_gpu.data(),
                    scratch.data(),
                    plain.data(),
                    seed,
                    rows as i32,
                    vocab as i32,
                )
            },
            "plain Markov draft",
        )?;
        let mut plain_ids = vec![0f32; rows];
        read(&plain, &mut plain_ids)?;
        let plain: Vec<usize> = plain_ids.iter().map(|&v| v as usize).collect();
        eprintln!("markov tree branch_at={branch_at} rows={branch_rows}: A={a:?} plain={plain:?} host={chain:?} B={b:?} expect={expect_b:?}");
        assert_eq!(a, plain, "chain A must equal the plain Markov chain");
        assert_eq!(a, chain, "chain A must match the host reference");
        assert_eq!(b, expect_b, "chain B must start at the runner-up and continue greedily");
    }
    Ok(())
}
