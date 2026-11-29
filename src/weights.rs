//! Read-only tensor views into the pack's memory-mapped safetensors shards.
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    path::{Component, Path},
};

#[derive(Deserialize)]
struct Header {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}
struct Entry {
    shard: usize,
    start: usize,
    end: usize,
    dtype: String,
    shape: Vec<usize>,
}
pub struct Tensor<'a> {
    pub data: &'a [u8],
    pub shape: &'a [usize],
    pub dtype: &'a str,
}
pub struct Weights {
    maps: Vec<Mmap>,
    files: Vec<File>,
    entries: HashMap<String, Entry>,
}

fn element_bytes(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "U8" | "I8" | "F8_E8M0" | "F8_E4M3" => 1,
        "BF16" | "F16" | "I16" => 2,
        "F32" | "I32" => 4,
        "I64" => 8,
        s => bail!("unsupported checkpoint dtype {s}"),
    })
}
impl Weights {
    pub fn open(root: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let index: Index =
            serde_json::from_reader(File::open(root.join("model.safetensors.index.json"))?)?;
        let random_engram = match std::env::var("DS4_ENGRAM_RANDOM_READ").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => bail!("DS4_ENGRAM_RANDOM_READ must be 0 or 1"),
        };
        let shards: BTreeSet<_> = index.weight_map.values().collect();
        let mut w = Self {
            maps: vec![],
            files: vec![],
            entries: HashMap::new(),
        };
        for shard in shards {
            let name = Path::new(shard);
            ensure!(
                name.components().count() == 1
                    && matches!(name.components().next(), Some(Component::Normal(_))),
                "unexpected shard path"
            );
            let file = File::open(root.join(name)).with_context(|| format!("open {shard}"))?;
            // The checkpoint must remain immutable while mapped.
            let map = unsafe { Mmap::map(&file) }?;
            let len = u64::from_le_bytes(map.get(..8).context("short shard")?.try_into()?) as usize;
            let base = len.checked_add(8).context("header overflow")?;
            ensure!(len <= 100_000_000, "oversized safetensors header");
            let mut header: serde_json::Map<_, _> =
                serde_json::from_slice(map.get(8..base).context("truncated header")?)?;
            header.remove("__metadata__");
            for (key, value) in header {
                let h: Header = serde_json::from_value(value)?;
                ensure!(
                    index.weight_map.get(&key) == Some(shard),
                    "index mismatch for {key}"
                );
                let bytes = h
                    .shape
                    .iter()
                    .copied()
                    .try_fold(element_bytes(&h.dtype)?, usize::checked_mul)
                    .context("shape overflow")?;
                let [a, b] = h.data_offsets;
                ensure!(
                    b.checked_sub(a) == Some(bytes) && b <= map.len() - base,
                    "invalid extent for {key}"
                );
                // Engram hashes address independent 128-byte rows in tables on NVMe.
                // Restrict the mapping hint to the table so dense weights keep readahead.
                if random_engram
                    && bytes != 0
                    && (key.ends_with(".engram.embed.weight")
                        || key.ends_with(".engram.embed.scale"))
                {
                    map.advise_range(memmap2::Advice::Random, base + a, bytes)
                        .with_context(|| format!("random access hint for {key}"))?;
                }
                ensure!(
                    w.entries
                        .insert(
                            key,
                            Entry {
                                shard: w.maps.len(),
                                start: base + a,
                                end: base + b,
                                dtype: h.dtype,
                                shape: h.shape
                            }
                        )
                        .is_none(),
                    "duplicate tensor"
                );
            }
            w.maps.push(map);
            w.files.push(file);
        }
        ensure!(
            w.entries.len() == index.weight_map.len(),
            "missing indexed tensors"
        );
        Ok(w)
    }
    /// Swap only the three MTP shards after checking the complete overlay.
    pub fn overlay_mtp(&mut self, root: &Path) -> Result<()> {
        let overlay = Self::open(root)?;
        ensure!(
            overlay.entries.len()
                == self
                    .entries
                    .keys()
                    .filter(|k| k.starts_with("mtp."))
                    .count(),
            "incomplete MTP overlay"
        );
        for (name, item) in &overlay.entries {
            let original = self
                .entries
                .get(name)
                .context("unexpected drafter tensor")?;
            ensure!(
                name.starts_with("mtp.")
                    && original.shape == item.shape
                    && original.dtype == item.dtype,
                "incompatible drafter tensor {name}"
            );
        }
        let offset = self.maps.len();
        self.maps.extend(overlay.maps);
        self.files.extend(overlay.files);
        self.entries
            .extend(overlay.entries.into_iter().map(|(key, mut e)| {
                e.shard += offset;
                (key, e)
            }));
        Ok(())
    }
    /// Pin the Engram tables in the page cache from a background thread.
    ///
    /// The 322 GB pack does not fit in host RAM. A decode run reads expert
    /// pages and the kernel evicts the Engram rows it has not touched, so the
    /// next long prompt reads them back as random 128-byte NVMe reads (a cold
    /// 16k prompt after a C6 run took 7.5-9 s instead of 2.5 s). Locked pages
    /// are unevictable; experts compete for the rest of the page cache, and
    /// their misses are sequential reads. Re-locking cached pages is cheap.
    pub fn lock_engram(&self) -> Result<()> {
        match std::env::var("DS4_ENGRAM_MLOCK").as_deref() {
            Ok("1") => (),
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(()),
            _ => bail!("DS4_ENGRAM_MLOCK must be 0 or 1"),
        }
        unsafe extern "C" {
            fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
        }
        const PAGE: usize = 4096;
        let mut ranges: Vec<(usize, usize)> = self
            .entries
            .iter()
            .filter(|(k, _)| {
                k.ends_with(".engram.embed.weight") || k.ends_with(".engram.embed.scale")
            })
            .map(|(_, e)| {
                let base = self.maps[e.shard].as_ptr() as usize;
                let first = (base + e.start) & !(PAGE - 1);
                (first, base + e.end - first)
            })
            .collect();
        ranges.sort_unstable();
        // The maps live for the whole process. mlock never dereferences, and an
        // unmapped range only fails with ENOMEM.
        std::thread::Builder::new()
            .name("engram-mlock".into())
            .spawn(move || {
                let started = std::time::Instant::now();
                let mut locked = 0usize;
                for (addr, len) in ranges {
                    if unsafe { mlock(addr as *const _, len) } == 0 {
                        locked += len;
                    } else {
                        eprintln!(
                            "Engram mlock failed after {:.1} GiB: {}",
                            locked as f64 / (1u64 << 30) as f64,
                            std::io::Error::last_os_error()
                        );
                        return;
                    }
                }
                eprintln!(
                    "Engram tables locked in RAM: {:.1} GiB in {:.1}s",
                    locked as f64 / (1u64 << 30) as f64,
                    started.elapsed().as_secs_f64()
                );
            })?;
        Ok(())
    }
    fn shard_of(&self, addr: usize, len: usize) -> Option<usize> {
        self.maps.iter().position(|m| {
            let base = m.as_ptr() as usize;
            addr >= base && addr + len <= base + m.len()
        })
    }
    /// Bytes of a mapped range that are in the page cache (page granular).
    pub fn resident_bytes(&self, addr: usize, len: usize) -> usize {
        unsafe extern "C" {
            fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        }
        const PAGE: usize = 4096;
        let first = addr & !(PAGE - 1);
        let span = len + (addr - first);
        let mut pages = vec![0u8; span.div_ceil(PAGE)];
        if self.shard_of(addr, len).is_none()
            || unsafe { mincore(first as *mut _, span, pages.as_mut_ptr()) } != 0
        {
            return 0;
        }
        pages.iter().filter(|p| *p & 1 != 0).count() * PAGE
    }
    /// Demote (`MADV_COLD`) or drop (`MADV_PAGEOUT` + `POSIX_FADV_DONTNEED`)
    /// a mapped range's page-cache pages. madvise reaches pages this process
    /// has mapped; fadvise reaches pages read through the file descriptor and
    /// skips mapped ones, so dropping uses both.
    pub fn release_range(&self, addr: usize, len: usize, drop: bool) {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const MADV_COLD: i32 = 20;
        const MADV_PAGEOUT: i32 = 21;
        const POSIX_FADV_DONTNEED: i32 = 4;
        const PAGE: usize = 4096;
        let Some(shard) = self.shard_of(addr, len) else {
            return;
        };
        let first = addr & !(PAGE - 1);
        let span = len + (addr - first);
        // Partial edge pages may be shared with the neighbouring tensor; the
        // kernel handles them like any other page of the range.
        unsafe {
            madvise(
                first as *mut _,
                span,
                if drop { MADV_PAGEOUT } else { MADV_COLD },
            );
        }
        if drop {
            let offset = first - self.maps[shard].as_ptr() as usize;
            unsafe {
                posix_fadvise(
                    self.files[shard].as_raw_fd(),
                    offset as i64,
                    span as i64,
                    POSIX_FADV_DONTNEED,
                );
            }
        }
    }
    /// Whether every page of a mapped range is in the page cache.
    pub fn resident(&self, addr: usize, len: usize) -> bool {
        unsafe extern "C" {
            fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        }
        const PAGE: usize = 4096;
        let first = addr & !(PAGE - 1);
        let span = len + (addr - first);
        let mut pages = vec![0u8; span.div_ceil(PAGE)];
        self.shard_of(addr, len).is_some()
            && unsafe { mincore(first as *mut _, span, pages.as_mut_ptr()) } == 0
            && pages.iter().all(|p| p & 1 != 0)
    }
    /// Read a mapped range through its file so the kernel issues one large
    /// request instead of readahead-window faults.
    pub fn read_through(&self, addr: usize, len: usize) -> Result<()> {
        use std::os::unix::fs::FileExt;
        thread_local! {
            static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let shard = self
            .shard_of(addr, len)
            .context("range outside the checkpoint")?;
        let offset = addr - self.maps[shard].as_ptr() as usize;
        BUF.with_borrow_mut(|buf| {
            buf.resize(buf.len().max(len), 0);
            self.files[shard].read_exact_at(&mut buf[..len], offset as u64)
        })?;
        Ok(())
    }
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        let t = self
            .entries
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(Tensor {
            data: &self.maps[t.shard][t.start..t.end],
            shape: &t.shape,
            dtype: &t.dtype,
        })
    }
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        Ok(match t.dtype {
            "F32" => t
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect(),
            "BF16" => t
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| half::bf16::from_le_bytes([v[0], v[1]]).to_f32())
                .collect(),
            "F16" => t
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| half::f16::from_le_bytes([v[0], v[1]]).to_f32())
                .collect(),
            s => bail!("cannot read {name} as a vector ({s})"),
        })
    }
}
