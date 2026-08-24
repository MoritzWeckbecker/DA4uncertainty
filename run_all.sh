#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_all.sh — DA4Uncertainty full pipeline
#
# Runs all remaining experiments sequentially. Designed to be launched in a
# tmux session with sleep inhibited so you can close the laptop:
#
#   tmux new -s da4
#   systemd-inhibit --what=sleep:idle bash run_all.sh
#
# Logs are written to logs/<step>_<timestamp>.log
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/${TIMESTAMP}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_DIR/run_all.log"; }
run_step() {
    local name="$1"; shift
    log "▶ START: $name"
    uv run python "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
    log "✓ DONE:  $name"
}

log "======================================================"
log "DA4Uncertainty — full pipeline"
log "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU only')"
log "======================================================"

# ── Experiment 0: Two Moons ───────────────────────────────────────────────────
log ""
log "─── Experiment 0: Two Moons ───"

run_step "exp0_train"         experiments/exp0_two_moons/train.py
run_step "exp0_uncertainty"   experiments/exp0_two_moons/uncertainty.py
run_step "exp0_attr_graddot"   experiments/exp0_two_moons/run_attribution.py --method graddot
run_step "exp0_attr_gradcos"   experiments/exp0_two_moons/run_attribution.py --method gradcos
run_step "exp0_attr_dualxda"   experiments/exp0_two_moons/run_attribution.py --method dualxda
run_step "exp0_attr_influence" experiments/exp0_two_moons/run_attribution.py --method influence
run_step "exp0_evaluate"       experiments/exp0_two_moons/evaluate.py

# ── Experiment 1: Fashion-MNIST (full pipeline with OOD) ─────────────────────
log ""
log "─── Experiment 1: Fashion-MNIST ───"

run_step "exp1_train"          experiments/exp1_fmnist/train.py
# Clear DualXDA cache — it encodes training-set size and must be rebuilt after retraining
rm -rf results/exp1_fmnist/cache/DualDA_C=1.0 && log "Cleared DualXDA cache"
run_step "exp1_attr_graddot"   experiments/exp1_fmnist/run_attribution.py --method graddot
run_step "exp1_attr_gradcos"   experiments/exp1_fmnist/run_attribution.py --method gradcos
run_step "exp1_attr_influence" experiments/exp1_fmnist/run_attribution.py --method influence
run_step "exp1_attr_dualxda"   experiments/exp1_fmnist/run_attribution.py --method dualxda
run_step "exp1_evaluate"       experiments/exp1_fmnist/evaluate.py

# ── Experiment 1 ablation: Fashion-MNIST ─────────────────────────────────────
log ""
log "─── Experiment 1 ablation: Fashion-MNIST ───"

run_step "ablation_fmnist"     experiments/exp1_fmnist/ablation.py

log ""
log "======================================================"
log "All steps complete. Results in results/"
log "======================================================"
