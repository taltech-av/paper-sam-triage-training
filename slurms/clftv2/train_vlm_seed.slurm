#!/bin/bash
#SBATCH -n 1
#SBATCH -p gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint="A100-80"
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH -t 1-0
#SBATCH --mail-type=FAIL,END
#SBATCH --account=project_autolab
#SBATCH -o logs/slurm/%x-%j.out
#
# One seeded training run + its per-frame metric dump. CONFIG and SEED come from
# the submitter, so the four ladder rows share one script:
#
#   sbatch --job-name=s1-raw --export=ALL,CONFIG=<path>,SEED=1 slurms/clftv2/train_vlm_seed.slurm
#
# or, for all eight at once:  bash slurms/clftv2/submit_vlm_seeds.sh
#
# WHY SEEDS AT ALL
# The paper's headline numbers are differences between ladder rows (-3.0 mIoU
# for VLM triage, -9.4 for discovery). The paired bootstrap behind their
# intervals resamples TEST FRAMES only, so it cannot answer "is -3.0 seed
# noise?". These runs can.
#
# WHY THE SUFFIX MATTERS
# train_swin.py --seed N overrides General.seed AND appends _seedN to
# Log.logdir. get_best_checkpoint_path scans every epoch record in a logdir
# without knowing which run wrote it, so two runs sharing one logdir can
# silently select a checkpoint trained on what are now test frames.
set -eu

: "${CONFIG:?set CONFIG=<config path> when submitting}"
: "${SEED:?set SEED=<n> when submitting}"

echo "=== $(date '+%F %T')  seed=$SEED  $CONFIG  on $(hostname)"
fail() { echo; echo "PREFLIGHT FAILED: $*"; exit 1; }

[ -f "$CONFIG" ]     || fail "no $CONFIG — submit from the repo root"
[ -f train_swin.py ] || fail "no train_swin.py here — wrong working directory"
grep -q -- "--seed" train_swin.py || fail "this train_swin.py has no --seed; every
    seed would land in the seed-0 logdir. Push the local one first."

python - "$CONFIG" <<'PY' || fail "a path in the config does not exist here (listed above)"
import json, os, sys
c = json.load(open(sys.argv[1])); root = c['Dataset']['dataset_root']
checks = [('dataset_root', root), ('train_split', c['Dataset']['train_split']),
          ('val_split', c['Dataset']['val_split']),
          ('annotation', os.path.join(root, c['Dataset']['annotation_path'])),
          ('camera', os.path.join(root, 'camera')),
          ('lidar_png', os.path.join(root, 'lidar_png')),
          ('eval splits', c['Eval']['splits']),
          ('eval reference', os.path.join(root, c['Eval']['reference']))]
bad = [(k, p) for k, p in checks if not os.path.exists(p)]
[print(f"  MISSING {k}: {p}") for k, p in bad]
sys.exit(1 if bad else 0)
PY

LOGDIR="$(python -c "import json;print(json.load(open('$CONFIG'))['Log']['logdir'])")_seed${SEED}"
[ -d "$LOGDIR" ] && [ -n "$(ls -A "$LOGDIR" 2>/dev/null)" ] && fail "$LOGDIR is not empty.
    Reusing a populated logdir is the checkpoint-selection trap; move it aside:
    mv $LOGDIR ${LOGDIR}.old"

source venv/bin/activate
python train_swin.py --config "$CONFIG" --seed "$SEED"

# Dump metrics here rather than shipping a 1.2 GB checkpoint home. Named after
# the seed-0 dump of the same variant so identical --pair arguments work per seed.
OUT="logs/vlm/frame_metrics/seeds/s${SEED}"
NAME="$(python -c "import json;print(json.load(open('$CONFIG'))['Eval']['metrics_out'].split('/')[-1])")"
mkdir -p "$OUT"
python dump_frame_metrics.py -c "$CONFIG" --logdir-suffix "_seed${SEED}" --out "$OUT/$NAME"

echo "=== $(date '+%F %T')  DONE  ->  $OUT/$NAME"
