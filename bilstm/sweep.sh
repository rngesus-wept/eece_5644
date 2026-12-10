#!/bin/bash
# Run BiLSTM experiments with single-hyperparameter deviations from default.

SWEEP_SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
SWEEP_ROOT=$(dirname "$SWEEP_SCRIPT_DIR")
cd "$SWEEP_ROOT" || { echo "sweep.sh: cannot enter $SWEEP_ROOT"; return 2>/dev/null || exit 1; }
if [ ! -d bilstm ]; then
  echo "sweep.sh: Place this script in the same directory as bilstm.py"
  return 2>/dev/null || exit 1
fi

SWEEP_LOG=/tmp/bilstm-sweep.log


SWEEP_BATCHES=(32 64 96)
SWEEP_HIDDENS=(64 96 128 160)
SWEEP_DROPOUTS=(0.05 0.1 0.2 0.3 0.4)
SWEEP_LRS=(1e-4 3e-4 1e-3 3e-3 1e-2)
SWEEP_DEFAULT_B=64
SWEEP_DEFAULT_HIDDEN=128
SWEEP_DEFAULT_DROPOUT=0.3
SWEEP_DEFAULT_LR=1e-3

SWEEP_CONFIGS=$(
  for SWEEP_V in "${SWEEP_HIDDENS[@]}"; do
    [ "$SWEEP_V" = "$SWEEP_DEFAULT_HIDDEN" ] && continue
    printf '%s\n' "h${SWEEP_V}:${SWEEP_DEFAULT_B}:${SWEEP_V}:${SWEEP_DEFAULT_DROPOUT}:${SWEEP_DEFAULT_LR}"
  done
  for SWEEP_V in "${SWEEP_BATCHES[@]}"; do
    [ "$SWEEP_V" = "$SWEEP_DEFAULT_B" ] && continue
    printf '%s\n' "b${SWEEP_V}:${SWEEP_V}:${SWEEP_DEFAULT_HIDDEN}:${SWEEP_DEFAULT_DROPOUT}:${SWEEP_DEFAULT_LR}"
  done
  for SWEEP_V in "${SWEEP_DROPOUTS[@]}"; do
    [ "$SWEEP_V" = "$SWEEP_DEFAULT_DROPOUT" ] && continue
    SWEEP_DTAG=$(awk -v x="$SWEEP_V" 'BEGIN{printf "d%02.0f", x * 100}')
    printf '%s\n' "${SWEEP_DTAG}:${SWEEP_DEFAULT_B}:${SWEEP_DEFAULT_HIDDEN}:${SWEEP_V}:${SWEEP_DEFAULT_LR}"
  done
  for SWEEP_V in "${SWEEP_LRS[@]}"; do
    [ "$SWEEP_V" = "$SWEEP_DEFAULT_LR" ] && continue
    printf '%s\n' "lr${SWEEP_V}:${SWEEP_DEFAULT_B}:${SWEEP_DEFAULT_HIDDEN}:${SWEEP_DEFAULT_DROPOUT}:${SWEEP_V}"
  done
)

for SWEEP_SEED in $(command ls -1 out | cut -d_ -f1 | sed 's/^seed//' | grep -E '^[0-9]+$' | sort -un); do
  while IFS=: read -r SWEEP_TAG SWEEP_B SWEEP_H SWEEP_D SWEEP_LR <&3; do
    SWEEP_OUT="out/sweep_${SWEEP_TAG}_seed${SWEEP_SEED}"
    if [ -f "$SWEEP_OUT/final.json" ]; then
      echo "[sweep] skip done   $SWEEP_OUT"
      continue
    fi
    mkdir -p "$SWEEP_OUT"
    rm -f "$SWEEP_OUT/stats.jsonl"      # a retry starts its epoch history clean
    echo "[sweep] run        $SWEEP_OUT (b$SWEEP_B h$SWEEP_H d$SWEEP_D lr$SWEEP_LR)"
    pipenv run python -m bilstm.bilstm --epochs 100 \
      --seed "$SWEEP_SEED" --batch-size "$SWEEP_B" --hidden "$SWEEP_H" \
      --dropout "$SWEEP_D" --lr "$SWEEP_LR" --out "$SWEEP_OUT" \
      >> "$SWEEP_LOG" 2>&1 \
      || echo "[sweep] FAILED:   $SWEEP_OUT (see $SWEEP_LOG)"
  done 3<<EOF
$SWEEP_CONFIGS
EOF
done

echo "[sweep] done: $(find out/sweep_* -name final.json 2>/dev/null | wc -l)/$(find out/sweep_* -maxdepth 0 -type d 2>/dev/null | wc -l) sweep runs complete; log: $SWEEP_LOG"
