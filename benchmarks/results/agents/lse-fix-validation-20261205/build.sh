#!/bin/bash
# Builds: fix release binary, fix test binary, old-code (ccd79c8 + fix test file + test-only probes) test binary.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/lse-fix-validation-20261205
export CARGO_BUILD_JOBS=8 CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff
F="--release --locked --features recipe-prefill,flashinfer-prefill"
cd /tmp/ds4-fix-lse && { date -Is; nice -n 19 cargo build $F; echo "rc=$?"; date -Is; } > $O/build-fix.log 2>&1
cd /tmp/ds4-fix-lse && { date -Is; nice -n 19 cargo test $F --no-run; echo "rc=$?"; date -Is; } > $O/build-fix-tests.log 2>&1
cd /tmp/ds4-fix-lse-old && { date -Is; nice -n 19 cargo test $F --no-run; echo "rc=$?"; date -Is; } > $O/build-old-tests.log 2>&1
touch $O/BUILD-DONE
