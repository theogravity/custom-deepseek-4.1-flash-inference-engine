#!/bin/bash
# session.sh <label:kind[,DS4_IMAGE=img][,ENV=VAL...]>...  runs arms in order; stops on any fault or failure.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/candidate-r68-flags-20261205
for spec in "$@"; do
    label=${spec%%:*}; rest=${spec#*:}
    echo "$(date -Is) begin $label $rest" >> $O/runner.log
    env -u SHELLOPTS bash $O/arm.sh "$label" ${rest//,/ }
    rc=$(cat $O/DONE-$label)
    [ -e $O/FAULT-$label ] && rc=fault
    echo "$(date -Is) end $label rc=$rc $(grep -o 'prime_wall_s=[0-9.]*' $O/$label.meta)" >> $O/runner.log
    [ "$rc" = 0 ] || { echo "$(date -Is) stop after $label" >> $O/runner.log; touch $O/SESSION-STOPPED; exit 1; }
done
echo "$(date -Is) session done" >> $O/runner.log
