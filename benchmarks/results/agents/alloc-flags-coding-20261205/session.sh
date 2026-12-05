#!/bin/bash
# session.sh <label:ENV=VAL,ENV=VAL|label:->...  runs arms in order; stops on a fault or failure.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/alloc-flags-coding-20261205
for spec in "$@"; do
    label=${spec%%:*}; envs=${spec#*:}; [ "$envs" = "-" ] && envs=""
    echo "$(date -Is) begin $label $envs" >> $O/runner.log
    env -u SHELLOPTS bash $O/arm.sh "$label" ${envs//,/ }
    rc=$(cat $O/DONE-$label)
    echo "$(date -Is) end $label rc=$rc" >> $O/runner.log
    [ "$rc" = 0 ] || { echo "$(date -Is) stop after $label" >> $O/runner.log; exit 1; }
done
echo "$(date -Is) session done" >> $O/runner.log
