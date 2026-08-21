#!/bin/bash
# Submit the eight seed runs (4 load-bearing ladder rows x 2 seeds), or report
# on them. Run from the repo root.
#
#   bash slurms/clftv2/submit_vlm_seeds.sh          # submit all eight
#   bash slurms/clftv2/submit_vlm_seeds.sh status   # state + last log line each
#
# Rows replicated, and why each one: raw_sam is the baseline both gaps are read
# against, swin_only is the +3.9 reference row, llava_triage carries the -3.0
# claim, swin_discovery_noVLM_ccm carries the -9.4 claim. The qwen, full-pipeline
# and geometry-gated rows are corroborating, not load-bearing, so they are out.
set -eu
JOB=slurms/clftv2/train_vlm_seed.slurm
LIST=logs/slurm/vlm_seeds_submitted.txt
ROWS=(
    "raw:config/vlm/clftv2-base/shared/config_raw_sam_fusion.json"
    "swin:config/vlm/clftv2-base/shared/config_swin_only_fusion.json"
    "triage:config/vlm/clftv2-base/llava/config_triage_fusion.json"
    "disc:config/vlm/clftv2-base/shared/config_swin_discovery_noVLM_ccm_fusion.json"
)

if [ "${1:-submit}" = status ]; then
    [ -f "$LIST" ] || { echo "nothing submitted yet"; exit 0; }
    printf '%-12s %-9s %-11s %-9s %s\n' NAME ID STATE ELAPSED "LAST LINE"
    while read -r name id; do
        read -r state elapsed <<< "$(sacct -j "$id" -n -X -o State%-12,Elapsed 2>/dev/null | head -1)"
        log="logs/slurm/${name}-${id}.out"
        last="(no log yet)"
        if [ -f "$log" ]; then
            last=$(grep -E "PREFLIGHT FAILED|MISSING |Traceback|error|DONE" "$log" | tail -1)
            [ -z "$last" ] && last=$(tail -1 "$log")
        fi
        printf '%-12s %-9s %-11s %-9s %s\n' "$name" "$id" "${state:-?}" "${elapsed:-?}" "${last:0:64}"
    done < "$LIST"
    exit 0
fi

grep -q -- "--seed" train_swin.py || { echo "FAIL: train_swin.py has no --seed"; exit 1; }
if grep -l "/mnt/ml/zod_temp" config/vlm/clftv2-base/*/*.json >/dev/null 2>&1; then
    echo "FAIL: these configs still carry an absolute laptop path:"
    grep -l "/mnt/ml/zod_temp" config/vlm/clftv2-base/*/*.json | sed 's/^/  /'
    exit 1
fi
mkdir -p logs/slurm; : > "$LIST"
for seed in 1 2; do
    for row in "${ROWS[@]}"; do
        name="s${seed}-${row%%:*}"
        id=$(sbatch --parsable --job-name="$name" --export=ALL,CONFIG="${row#*:}",SEED="$seed" "$JOB")
        printf '%-12s %s\n' "$name" "$id" | tee -a "$LIST"
    done
done
echo
echo "track:  bash $0 status"
echo "fetch:  rsync -ah <host>:\$PWD/logs/vlm/frame_metrics/seeds/ logs/vlm/frame_metrics/seeds/"
