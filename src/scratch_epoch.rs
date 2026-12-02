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
