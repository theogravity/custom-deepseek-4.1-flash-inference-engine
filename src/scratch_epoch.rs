// Retired buffers are labelled with the next generation under the pool mutex.
// A single outstanding fence covers all returns through its generation.
#[derive(Default)]
pub(super) struct Epoch<F> {
    completed: u64,
    outstanding: Option<F>,
    pending: usize,
    misses: usize,
}

impl<F> Epoch<F> {
    pub(super) fn retire(&mut self) -> u64 {
        self.pending = self.pending.saturating_add(1);
        self.completed + 1 + u64::from(self.outstanding.is_some())
    }

    pub(super) fn has_retirements(&self) -> bool {
        self.pending != 0 || self.outstanding.is_some()
    }

    pub(super) fn completed(&self) -> u64 {
        self.completed
    }

    // A fitting plain allocation would otherwise fall through to cudaMalloc.
    // The oldest fitting generation can be the outstanding cohort or the
    // pending cohort immediately after it. Wait only through that generation.
    pub(super) fn wait_through<E>(
        &mut self,
        generation: u64,
        snapshot: impl FnOnce() -> Result<F, E>,
        wait: impl Fn(&F) -> Result<(), E>,
    ) -> Result<(), E> {
        if let Some(fence) = self.outstanding.as_ref() {
            wait(fence)?;
            self.completed += 1;
            self.outstanding = None;
        }
        if generation > self.completed {
            debug_assert_eq!(generation, self.completed + 1);
            self.outstanding = Some(snapshot()?);
            self.pending = 0;
            self.misses = 0;
            wait(self.outstanding.as_ref().unwrap())?;
            self.completed += 1;
            self.outstanding = None;
        }
        Ok(())
    }

    // Called only on misses with a fitting, quarantined buffer. Allow sparse
    // returns to coalesce over several misses before paying for a snapshot.
    pub(super) fn advance<E>(
        &mut self,
        snapshot: impl FnOnce() -> Result<F, E>,
        ready: impl FnOnce(&F) -> Result<bool, E>,
    ) -> Result<(), E> {
        if self.outstanding.is_none() {
            self.misses += 1;
            if self.pending == 0 || (self.pending < 16 && self.misses < 8) {
                return Ok(());
            }
            self.outstanding = Some(snapshot()?);
            self.pending = 0;
            self.misses = 0;
        }
        if ready(self.outstanding.as_ref().unwrap())? {
            self.completed += 1;
            self.outstanding = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_retirements_and_excludes_later_drops() {
        let mut epoch = Epoch::<()>::default();
        let mut fences = 0;
        for _ in 0..256 {
            let generation = epoch.completed() + 1;
            for _ in 0..16 {
                assert_eq!(epoch.retire(), generation);
            }
            epoch
                .advance(
                    || {
                        fences += 1;
                        Ok::<_, ()>(())
                    },
                    |_| Ok(false),
                )
                .unwrap();
            assert_eq!(epoch.retire(), generation + 1);
            assert!(epoch.completed() < generation);
            epoch.advance(|| panic!(), |_| Ok::<_, ()>(true)).unwrap();
            assert_eq!(epoch.completed(), generation);
        }
        assert_eq!(fences, 256);
    }

    #[test]
    fn waiting_for_plain_reuse_covers_only_the_requested_generation() {
        let mut epoch = Epoch::<usize>::default();
        for _ in 0..16 { assert_eq!(epoch.retire(), 1); }
        epoch.advance(|| Ok::<_, ()>(1), |_| Ok(false)).unwrap();
        assert_eq!(epoch.retire(), 2);
        epoch.wait_through(1, || panic!(), |f| { assert_eq!(*f, 1); Ok::<_, ()>(()) }).unwrap();
        assert_eq!(epoch.completed(), 1);
        assert!(epoch.wait_through(2, || Ok(2), |_| Err(())).is_err());
        assert_eq!(epoch.completed(), 1);
        assert_eq!(epoch.retire(), 3);
        let seen = std::cell::RefCell::new(Vec::new());
        epoch.wait_through(3, || Ok(3), |f| { seen.borrow_mut().push(*f); Ok::<_, ()>(()) }).unwrap();
        assert_eq!(seen.into_inner(), [2, 3]);
        assert_eq!(epoch.completed(), 3);
    }

    #[test]
    fn sparse_progress_and_errors_do_not_publish() {
        let mut epoch = Epoch::<()>::default();
        assert_eq!(epoch.retire(), 1);
        for _ in 0..7 {
            epoch.advance::<()>(|| panic!(), |_| panic!()).unwrap();
        }
        assert!(epoch.advance(|| Err(()), |_| panic!()).is_err());
        assert!(epoch.advance(|| Ok(()), |_| Err(())).is_err());
        assert_eq!(epoch.completed(), 0);
        epoch.advance(|| panic!(), |_| Ok::<_, ()>(true)).unwrap();
        assert_eq!(epoch.completed(), 1);
    }
}
