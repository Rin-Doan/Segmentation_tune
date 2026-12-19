#!/bin/bash
# Zero-shot TotalSegmentator on VerSe on the DGX Spark: tmux session 'run' (one GPU job at a time; the name is shared
# with the training folders on purpose), 64 GB memory cap, retries. evaluation.py resumes by itself (scans already in
# results/per_scan.csv are skipped), so a retry continues where the last attempt stopped.
#   ./run_evaluation.sh                      # = uv run evaluation.py -s
#   MAX_ATTEMPTS=1 ./run_evaluation.sh
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if [ -z "${TMUX:-}" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    [ -n "${MAX_ATTEMPTS:-}" ] && FWD+=(-e "MAX_ATTEMPTS=$MAX_ATTEMPTS")
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$PWD/run_evaluation.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$PWD/run_evaluation.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run); log in logs/."
    exit 0
fi

MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi
LOG="logs/evaluation_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
echo "evaluation.py -s (memory cap: ${CAP[*]:-none})" | tee "$LOG"
ATTEMPT=1
while :; do
    echo "=== attempt $ATTEMPT/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
    "${CAP[@]}" uv run python -u evaluation.py -s 2>&1 | tee -a "$LOG"
    STATUS=${PIPESTATUS[0]}
    [ "$STATUS" -eq 0 ] && break
    [ "$STATUS" -eq 2 ] && { echo "wrong arguments or paths (exit 2): not retrying" | tee -a "$LOG"; break; }
    [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ] && { echo "gave up after $ATTEMPT attempts (exit $STATUS)" | tee -a "$LOG"; break; }
    ATTEMPT=$((ATTEMPT + 1))
    sleep 30
done
echo "=== finished $(date) (exit $STATUS); summary: $PWD/results/summary.md" | tee -a "$LOG"
