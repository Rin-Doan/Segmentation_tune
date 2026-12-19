#!/bin/bash
# Stage 1 on the DGX Spark: stage1.py -s (CT -> shared frozen TotalSegmentator encoder -> components + TS decoders ->
# C1 / C2 / sacrum masked -> 4-colour vertebrae on VerSe test and RSNA2022, scored against the ground truth and timed per
# study -> evaluation/pipeline/stage1/) in tmux session 'run' (the name the training folders use too: one GPU job at a time),
# 64 GB memory cap, retries (stage1.py resumes), email when done. Spark only: always runs -s.
#   ./run_stage1.sh                                   # = stage1.py -s
#   EXTRA_ARGS="--test-set verse_val" ./run_stage1.sh # + stage1.py options (verse_val | verse_test | rsna)
#   NOTIFY=0 ./run_stage1.sh                          # no email (only the Spark sends one, see the end)
# The same settings can go in config.sh next to this file.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ -f ~/.config/spark-notify/.env ] && source ~/.config/spark-notify/.env
[ -f config.sh ] && source config.sh

if [ -z "${TMUX:-}" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    for v in EXTRA_ARGS MAX_ATTEMPTS NOTIFY; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_stage1.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_stage1.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

ARGS="-s"
[ -n "${EXTRA_ARGS:-}" ] && ARGS="$ARGS $EXTRA_ARGS"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or the free-RAM guard (exit 75) is run again (= resumed)

# GPU memory is the 128 GB system RAM. CUDA allocations are not counted by this cap (stage1.py has its own free-RAM
# guard).
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

LOG="logs/stage1_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "stage1.py $ARGS (memory cap: ${CAP[*]:-none})" | tee "$LOG"

ATTEMPT=1
while :; do
    echo "=== stage1.py $ARGS: attempt $ATTEMPT/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
    "${CAP[@]}" uv run python -u stage1.py $ARGS 2>&1 | tee -a "$LOG"
    STATUS=${PIPESTATUS[0]}
    [ "$STATUS" -eq 0 ] && break
    if [ "$STATUS" -eq 2 ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then     # 2 = wrong arguments / no checkpoint
        break
    fi
    echo "=== stage1.py exited with $STATUS; running it again (resumes) in 5 min" | tee -a "$LOG"
    free -g | tee -a "$LOG"
    sleep 300
    ATTEMPT=$((ATTEMPT + 1))
done
echo "=== finished $(date): exit $STATUS" | tee -a "$LOG"

# Email: Spark runs only (settings from the Spark's ~/.config/spark-notify/.env; without them no email).
if [ "$STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: Stage 1 inference completed (vertebra pipeline)"
    SUMMARY=$(cat evaluation/pipeline/stage1/summary.md 2>/dev/null)
else
    SUBJECT="DGX Spark: Stage 1 inference failed (vertebra pipeline, exit $STATUS)"
    SUMMARY=$(tail -n 25 "$LOG")
fi

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
SUBJECT="$SUBJECT" BODY="Exit code: $STATUS (attempts: $ATTEMPT)
Args: $ARGS
Log: $PWD/$LOG

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])'
fi

tmux kill-session -t run
