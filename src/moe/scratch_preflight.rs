// Physical headroom for opted-in large new plain scratch only.
use super::{cuda, cudaGetDevice, cudaSetDevice, drained_physical_free, MoeCache};
use crate::runtime::{Pool, ScratchAttempt};
use anyhow::{bail, Context, Result};
use std::{ffi::c_void, sync::Mutex, time::Instant};

unsafe extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn ds_trace_cuda_free(ptr: *mut c_void, tag: *const std::ffi::c_char) -> i32;
}

fn on_device<T>(device: i32, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut original = 0;
    cuda(unsafe { cudaGetDevice(&mut original) })?;
    let result = cuda(unsafe { cudaSetDevice(device) }).and_then(|_| run());
    match (result, cuda(unsafe { cudaSetDevice(original) })) {
        (Err(error), Err(restore)) => Err(error.context(format!(
            "also failed to restore device {original}: {restore}"
        ))),
        (result, Ok(())) => result,
        (Ok(_), Err(restore)) => Err(restore.context(format!("restoring device {original}"))),
    }
}

#[derive(Default)]
struct Preflight {
    first_free: Option<usize>,
    last_free: Option<usize>,
    physical_total: Option<usize>,
    drains: usize,
    idle_bytes: usize,
    evicted_slots: usize,
}

impl Preflight {
    fn check(
        &mut self,
        target: usize,
        retry: bool,
        query: impl FnOnce() -> Result<(usize, usize)>,
        pressure: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let (free, total) = query()?;
        self.physical_total = Some(total);
        self.first_free = Some(free);
        self.last_free = Some(free);
        if target > total {
            bail!("scratch preflight target exceeds device memory: free={free} total={total} target={target}");
        }
        if free >= target && !retry {
            return Ok(());
        }
        pressure(self)
    }

    fn release(
        &mut self,
        target: usize,
        mut drain: impl FnMut() -> Result<usize>,
        mut reclaim_idle: impl FnMut(usize) -> Result<Option<usize>>,
        mut evict_slot: impl FnMut() -> Result<Option<usize>>,
    ) -> Result<()> {
        loop {
            self.drains += 1;
            let free = drain()?;
            self.last_free = Some(free);
            if free >= target {
                return Ok(());
            }
            let mut missing = target - free;
            let prior_idle = self.idle_bytes;
            while missing > 0 {
                let Some(bytes) = reclaim_idle(missing)? else {
                    break;
                };
                self.idle_bytes += bytes;
                missing = missing.saturating_sub(bytes);
            }
            if self.idle_bytes > prior_idle {
                continue;
            }

            // A freed slot may be held in a CUDA pool. Bound each batch by
            // both the observed deficit and the existing pressure batch size.
            let prior_slots = self.evicted_slots;
            for _ in 0..8 {
                let Some(bytes) = evict_slot()? else { break };
                self.evicted_slots += 1;
                missing = missing.saturating_sub(bytes);
                if missing == 0 {
                    break;
                }
            }
            if self.evicted_slots == prior_slots {
                bail!("insufficient physical memory for scratch preflight: free={free} target={target} shortfall={missing}");
            }
        }
    }
}

impl MoeCache {
    pub(crate) fn preflight_plain_scratch(
        &mut self,
        device: i32,
        pool: &Mutex<Pool>,
        bytes: usize,
        target: usize,
        attempt: ScratchAttempt,
        trace: bool,
    ) -> Result<()> {
        let started = trace.then(Instant::now);
        let mut pass = Preflight::default();
        let result = on_device(device, || {
            pass.check(
                target,
                attempt != ScratchAttempt::Initial,
                || {
                    // Unlike ds_moe_free_bytes, this never includes CUDA pool slack.
                    let (mut free, mut total) = (0, 0);
                    cuda(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
                    Ok((free, total))
                },
                |pass| {
                    // Hold the idle set stable before draining every local and peer
                    // reader. A concurrent return cannot introduce an unfenced pointer.
                    let mut idle = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let mut cache = self.devices.get_mut(&device);
                    pass.release(
                        target,
                        || drained_physical_free(device, &self.execution_devices),
                        |missing| {
                            idle.reclaim_drained_plain(missing, |ptr| {
                                cuda(unsafe { ds_trace_cuda_free(ptr, c"src/moe/scratch_preflight.rs:drained-plain".as_ptr()) })
                            })
                        },
                        || {
                            let Some(cache) = cache.as_mut() else {
                                return Ok(None);
                            };
                            let Some(victim) = cache.eviction_candidate(u64::MAX) else {
                                return Ok(None);
                            };
                            let (ptr, size) = cache.remove_victim(victim)?;
                            // cudaFree accepts mallocAsync slots after all users have
                            // finished. The next drain trims backing pages to the driver.
                            cuda(unsafe { ds_trace_cuda_free(ptr as *mut c_void, c"src/moe/scratch_preflight.rs:evicted-slot".as_ptr()) })?;
                            Ok(Some(size))
                        },
                    )
                },
            )
        })
        .with_context(|| format!("preflighting {bytes} scratch bytes on device {device}"));
        if let Some(started) = started {
            let field =
                |n: Option<usize>| n.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
            eprintln!("scratch-preflight device={device} attempt={attempt:?} buffer_bytes={bytes} target_bytes={target} first_free={} physical_free={} drains={} idle_reclaimed_bytes={} evicted_slots={} duration_us={} status={} physical_total={}",
                field(pass.first_free), field(pass.last_free), pass.drains, pass.idle_bytes, pass.evicted_slots,
                started.elapsed().as_micros(), if result.is_ok() { "ok" } else { "failed" }, field(pass.physical_total));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::allocate_plain_scratch;
    use std::cell::RefCell;

    #[test]
    fn initial_check_at_target_skips_pressure_and_malloc_failure_forces_a_drain() -> Result<()> {
        let mut allocations = 0;
        let mut checks = 0;
        let mut drains = 0;
        allocate_plain_scratch(false, |attempt| {
            checks += 1;
            let mut pass = Preflight::default();
            pass.check(
                100,
                attempt == ScratchAttempt::Physical,
                || Ok((100, 100)),
                |pass| {
                    pass.release(
                        100,
                        || {
                            drains += 1;
                            Ok(100)
                        },
                        |_| panic!(),
                        || panic!(),
                    )
                },
            )?;
            allocations += 1;
            Ok(if allocations == 1 { 2 } else { 0 })
        })?;
        assert_eq!((checks, drains, allocations), (2, 1, 2));
        Ok(())
    }

    #[test]
    fn target_exceeding_physical_total_skips_pressure_and_malloc_on_initial_and_retry() {
        for impossible_at in [ScratchAttempt::Initial, ScratchAttempt::Physical] {
            let mut mallocs = 0;
            let mut pass = Preflight::default();
            let error = allocate_plain_scratch(false, |attempt| {
                let measurement = if attempt == impossible_at {
                    (60, 99)
                } else {
                    (100, 100)
                };
                pass.check(
                    100,
                    attempt == ScratchAttempt::Physical,
                    || Ok(measurement),
                    |_| panic!("pressure cannot satisfy a target above the device total"),
                )?;
                mallocs += 1;
                Ok(2) // Force the physical retry when the first preflight can fit.
            })
            .unwrap_err();
            assert!(error.to_string().contains("free=60 total=99 target=100"));
            assert_eq!(
                mallocs,
                usize::from(impossible_at == ScratchAttempt::Physical)
            );
            assert_eq!(
                (pass.drains, pass.idle_bytes, pass.evicted_slots),
                (0, 0, 0)
            );
        }
    }

    #[test]
    fn scratch_reclamation_is_measured_before_any_slot_eviction() -> Result<()> {
        let events = RefCell::new(Vec::new());
        let mut physical = [40, 70, 100].into_iter();
        let mut idle = Some(60);
        let mut pass = Preflight::default();
        pass.release(
            100,
            || {
                events.borrow_mut().push("drain");
                Ok(physical.next().unwrap())
            },
            |missing| {
                events.borrow_mut().push("idle");
                assert_eq!(missing, if idle.is_some() { 60 } else { 30 });
                Ok(idle.take())
            },
            || {
                events.borrow_mut().push("slot");
                Ok(Some(20))
            },
        )?;
        // The idle buffer nominally covered the whole gap. Its actual gain
        // was only 30. The new deficit requires exactly two 20-byte slots.
        assert_eq!(
            events.into_inner(),
            ["drain", "idle", "drain", "idle", "slot", "slot", "drain"]
        );
        assert_eq!(
            (
                pass.drains,
                pass.last_free,
                pass.idle_bytes,
                pass.evicted_slots
            ),
            (3, Some(100), 60, 2)
        );

        let mut pass = Preflight::default();
        let mut readings = [12, 100].into_iter();
        pass.release(
            100,
            || Ok(readings.next().unwrap()),
            |needed| Ok(Some(needed)),
            || panic!("unnecessary eviction"),
        )?;
        assert_eq!(pass.evicted_slots, 0);
        Ok(())
    }

    #[test]
    fn insufficient_physical_bytes_and_cuda_failures_prevent_malloc() {
        for failure in ["query", "drain", "idle", "evict", "unattainable"] {
            let mut pass = Preflight::default();
            let mut allocations = 0;
            let mut slots = Some(80);
            let error = allocate_plain_scratch(false, |_| {
                pass.check(
                    100,
                    false,
                    || {
                        if failure == "query" {
                            bail!("query")
                        } else {
                            Ok((20, 200))
                        }
                    },
                    |pass| {
                        pass.release(
                            100,
                            || {
                                if failure == "drain" {
                                    bail!("drain")
                                } else {
                                    Ok(20)
                                }
                            },
                            |_| {
                                if failure == "idle" {
                                    bail!("idle")
                                } else {
                                    Ok(None)
                                }
                            },
                            || {
                                if failure == "evict" {
                                    bail!("evict")
                                } else {
                                    Ok(slots.take())
                                }
                            },
                        )
                    },
                )?;
                allocations += 1;
                Ok(0)
            })
            .unwrap_err();
            assert_eq!(allocations, 0);
            if failure == "unattainable" {
                assert!(error
                    .to_string()
                    .contains("free=20 target=100 shortfall=80"));
                assert_eq!((pass.drains, pass.evicted_slots), (2, 1));
            } else {
                assert_eq!(error.to_string(), failure);
            }
        }
    }
}
