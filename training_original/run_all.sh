#!/bin/bash
# The vertebra pipeline on the official VerSe split (VerSe 2019 + 2020 combined: train / validation / test as released;
# experiment2/split.csv and experiment3/level/split.csv, made by their make_split.py), trained, tested and run from the
# CT in one go on the DGX Spark (-s), one script after the other:
#   components   experiment2/components/training.py --freeze-encoder  -> run components_frozen_encoder_official
#                (inference/stage1.py shares TotalSegmentator's frozen encoder, so it needs a frozen-encoder run)
#   four_colour  experiment2/four_colour/training.py                  -> run four_colour_official
#   level        experiment3/level/training.py                         -> run level_no_sacrum_official
#   test         (TEST=1) each model's test.py, best checkpoint, on VerSe test and RSNA2022: components and four_colour
#                next to zero-shot TotalSegmentator, the level model on the ground-truth vertebrae (--mode gt). These
#                are the reference rows of the pipeline summaries.
#   pipeline     inference/stage1.py (CT -> vertebrae), then inference/stage2.py (their levels) on VerSe test and
#                RSNA2022 -> inference/evaluation/pipeline/summary.md (+ stage1/summary.md, stage2/<run>/best/<set>/)
# The three trainings do not need each other (each one trains on the ground truth): one that fails does not stop the
# next; its test is then skipped, and the pipeline runs only when no training failed. Every script resumes (a finished
# training returns at once), so running this again goes on where it stopped.
# Outputs: Data/segmentation/training_original/ (runs, caches, masks) and evaluation/ next to each script. Nothing of
# training/ (the earlier split: Data/segmentation/{experiment2,experiment3,inference}) is changed.
# Caches: the per-scan caches of the three models do not depend on the split, so each cache folder of this tree starts
# as hard links to training/'s (no copy, no extra disk; every cache writer saves to a temp file and renames it, so a
# file built again never changes the other tree's); scans missing there are built by the scripts. SEED_CACHES=0: none.
# tmux session 'run' (one GPU job at a time on the GB10), 64 GB memory cap, retries, email when done (Spark only).
#   ./run_all.sh                                  # everything, about 16 h (trainings ~12, tests ~2, pipeline ~2)
#   STEPS="test pipeline" ./run_all.sh            # some steps only: components four_colour level test pipeline
#   TEST=0 ./run_all.sh                           # no per-model test.py
#   LEVEL_ARGS="--epochs 50" ./run_all.sh         # + options of one training.py (COMPONENTS_ARGS, FOUR_COLOUR_ARGS,
#                                                 # LEVEL_ARGS) or of stage1.py / stage2.py (STAGE1_ARGS, STAGE2_ARGS)
#   DRY_RUN=1 ./run_all.sh                        # print what would run (in this terminal, no tmux)
#   NOTIFY=0 ./run_all.sh                         # no email (only the Spark sends one, see the end)
#   WANDB_MODE=offline ./run_all.sh               # wandb without network (sync later)
# The same settings can go in config.sh next to this file.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT=$PWD

[ -f ~/.config/spark-notify/.env ] && source ~/.config/spark-notify/.env
[ -f config.sh ] && source config.sh

ALL_STEPS="components four_colour level test pipeline"
STEPS="${STEPS:-$ALL_STEPS}"
TEST="${TEST:-1}"
SEED_CACHES="${SEED_CACHES:-1}"
DRY_RUN="${DRY_RUN:-0}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"     # a crash or a free-RAM guard (exit 75) is run again (= resumed)
DEFAULT_LEVEL_RUN=level_no_sacrum_official
COMPONENTS_RUN="${COMPONENTS_RUN:-components_frozen_encoder_official}"   # inference/stage1.py's default
FOUR_COLOUR_RUN="${FOUR_COLOUR_RUN:-four_colour_official}"               # four_colour/training.py's default
LEVEL_RUN="${LEVEL_RUN:-$DEFAULT_LEVEL_RUN}"                             # level/training.py's default
for s in $STEPS; do
    case " $ALL_STEPS " in
        *" $s "*) ;;
        *) echo "Error: unknown step '$s' (steps: $ALL_STEPS)"; exit 2 ;;
    esac
done

# One GPU job at a time on the GB10: the tmux session name 'run' is shared with the other training folders on purpose.
if [ -z "${TMUX:-}" ] && [ "$DRY_RUN" = "0" ]; then
    if tmux has-session -t run 2>/dev/null; then
        echo "Error: tmux session 'run' already exists (another GPU job?). Aborting."
        exit 1
    fi
    FWD=()
    for v in STEPS TEST SEED_CACHES MAX_ATTEMPTS NOTIFY WANDB_MODE COMPONENTS_RUN FOUR_COLOUR_RUN LEVEL_RUN \
             COMPONENTS_ARGS FOUR_COLOUR_ARGS LEVEL_ARGS STAGE1_ARGS STAGE2_ARGS; do
        if [ -n "${!v:-}" ]; then FWD+=(-e "$v=${!v}"); fi
    done
    if [ -t 1 ]; then
        exec tmux new-session -s run "${FWD[@]}" "bash '$ROOT/run_all.sh'"
    fi
    tmux new-session -d -s run "${FWD[@]}" "bash '$ROOT/run_all.sh'"
    echo "Started detached in tmux session 'run' (tmux attach -t run)."
    exit 0
fi

# GPU memory is the 128 GB system RAM. CUDA allocations are not counted by this cap (every script has its own free-RAM
# guard).
CAP=()
if systemd-run --user --scope -q true 2>/dev/null; then
    CAP=(systemd-run --user --scope -q -p MemoryMax=64G -p MemorySwapMax=0)
fi

if [ "$DRY_RUN" = "0" ]; then
    mkdir -p logs
    LOG="$ROOT/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
else
    LOG=/dev/null
fi
echo "run_all.sh: steps '$STEPS', test $TEST; runs $COMPONENTS_RUN / $FOUR_COLOUR_RUN / $LEVEL_RUN" \
     "(memory cap: ${CAP[*]:-none})" | tee "$LOG"

RESULTS=()
# run_step <folder> <script> <args>: the script in its folder under the memory cap; a crash or the free-RAM guard (exit
# 75) is run again after a pause (every script resumes); exit code 2 (wrong arguments, a missing checkpoint or input) is
# not retried. Returns the script's exit code (also listed in RESULTS for the email).
run_step() {
    local dir=$1 script=$2 args=$3 attempt=1 status=0 t0=$SECONDS
    if [ "$DRY_RUN" != "0" ]; then
        echo "(cd $dir && ${CAP[*]} uv run python -u $script $args)"
        RESULTS+=("$dir/$script $args: dry run")
        return 0
    fi
    while :; do
        echo "=== $dir/$script $args: attempt $attempt/$MAX_ATTEMPTS $(date)" | tee -a "$LOG"
        (cd "$ROOT/$dir" && "${CAP[@]}" uv run python -u "$script" $args) 2>&1 | tee -a "$LOG"
        status=${PIPESTATUS[0]}
        [ "$status" -eq 0 ] && break
        if [ "$status" -eq 2 ] || [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
            break
        fi
        echo "=== $dir/$script exited with $status; running it again (resumes) in 5 min" | tee -a "$LOG"
        free -g | tee -a "$LOG"
        sleep 300
        attempt=$((attempt + 1))
    done
    local minutes=$(((SECONDS - t0) / 60))
    echo "=== $dir/$script: exit $status, $minutes min $(date)" | tee -a "$LOG"
    RESULTS+=("$dir/$script $args: exit $status ($minutes min, attempts $attempt)")
    return "$status"
}

# seed_cache <training/'s cache folder> <this tree's>: hard links to the files of the first, when the second is not there
# yet (header: why that is safe). The level cache of stage-1 masks is not seeded: it depends on the stage 1 run.
seed_cache() {
    local old=$1 new=$2
    if [ -e "$new" ]; then
        echo "cache $new: there ($(ls "$new" | wc -l) files)" | tee -a "$LOG"
    elif [ ! -d "$old" ]; then
        echo "cache $new: no $old, the scripts build it" | tee -a "$LOG"
    elif [ "$DRY_RUN" != "0" ]; then
        echo "cp -al $old $new  ($(ls "$old" | wc -l) files)"
    else
        mkdir -p "$(dirname "$new")"
        rm -rf "$new.linking"               # left by a stopped earlier attempt: hard links only, the files stay in $old
        if cp -al "$old" "$new.linking" && mv -T "$new.linking" "$new"; then
            echo "cache $new: $(ls "$new" | wc -l) files hard-linked from $old" | tee -a "$LOG"
        else
            rm -rf "$new.linking"
            echo "cache $new: could not hard-link $old, the scripts build it" | tee -a "$LOG"
        fi
    fi
}

DATA=/home/rindoan/Documents/PhD/Data/segmentation          # training/'s data folder (the scripts' PATHS 'spark')
OWN=$DATA/training_original                                  # this tree's (PATHS 'out' of every script here)
if [ "$SEED_CACHES" != "0" ]; then
    seed_cache "$DATA/experiment2/components/cache_1.5mm" "$OWN/experiment2/components/cache_1.5mm"
    seed_cache "$DATA/experiment2/four_colour/cache_1.5mm" "$OWN/experiment2/four_colour/cache_1.5mm"
    seed_cache "$DATA/experiment3/level/cache_1.5mm/gt" "$OWN/experiment3/level/cache_1.5mm/gt"
fi

has_step() { [[ " $STEPS " == *" $1 "* ]]; }
STATUS=0
FAILED_TRAINING=""
train_model() {   # train_model <step> <folder> <training.py args>
    has_step "$1" || return 0
    if ! run_step "$2" training.py "$3"; then
        FAILED_TRAINING="$FAILED_TRAINING $1"
        STATUS=1
    fi
}
train_model components experiment2/components "-s --run-name $COMPONENTS_RUN --freeze-encoder ${COMPONENTS_ARGS:-}"
train_model four_colour experiment2/four_colour "-s --run-name $FOUR_COLOUR_RUN ${FOUR_COLOUR_ARGS:-}"
train_model level experiment3/level "-s --run-name $LEVEL_RUN ${LEVEL_ARGS:-}"

failed() { [[ " $FAILED_TRAINING " == *" $1 "* ]]; }
model_test() {  # model_test <step> <folder> <test.py args>: skipped when that training failed in this run
    if failed "$1"; then
        RESULTS+=("$2/test.py: skipped (training failed)")
    elif ! run_step "$2" test.py "$3"; then
        STATUS=1
    fi
}
if has_step test && [ "$TEST" != "0" ]; then
    model_test components experiment2/components "-s --run-name $COMPONENTS_RUN"
    model_test four_colour experiment2/four_colour "-s --run-name $FOUR_COLOUR_RUN"
    model_test level experiment3/level "-s --run-name $LEVEL_RUN --mode gt"
fi

PIPELINE=no
if has_step pipeline; then
    if [ -n "$FAILED_TRAINING" ]; then
        RESULTS+=("inference: skipped (training failed:$FAILED_TRAINING)")
    elif run_step inference stage1.py \
            "-s --components-run $COMPONENTS_RUN --four-colour-run $FOUR_COLOUR_RUN ${STAGE1_ARGS:-}" &&
         run_step inference stage2.py "-s --level-run $LEVEL_RUN ${STAGE2_ARGS:-}"; then
        PIPELINE=done
    else
        STATUS=1
    fi
fi
echo "=== finished $(date): exit $STATUS${FAILED_TRAINING:+ (training failed:$FAILED_TRAINING)}" | tee -a "$LOG"
printf '%s\n' "${RESULTS[@]}" | tee -a "$LOG"
[ "$DRY_RUN" != "0" ] && exit 0

# Email: Spark runs only (settings from the Spark's ~/.config/spark-notify/.env; without them no email).
if [ "$LEVEL_RUN" = "$DEFAULT_LEVEL_RUN" ]; then
    PIPELINE_SUMMARY=inference/evaluation/pipeline/summary.md          # stage2.py: the default level run's
else
    PIPELINE_SUMMARY=inference/evaluation/pipeline/summary_${LEVEL_RUN}_best.md
fi
if [ "$STATUS" -eq 0 ]; then
    SUBJECT="DGX Spark: official VerSe split, run_all.sh completed ($STEPS)"
else
    SUBJECT="DGX Spark: official VerSe split, run_all.sh exit $STATUS${FAILED_TRAINING:+ (training failed:$FAILED_TRAINING)}"
fi
if [ "$PIPELINE" = "done" ]; then
    SUMMARY=$(cat "$PIPELINE_SUMMARY" inference/evaluation/pipeline/stage1/summary.md 2>/dev/null)
else
    SUMMARY=$(grep -E '^(best model|===)' "$LOG" | tail -n 30)
fi
STEP_LINES=$(printf '%s\n' "${RESULTS[@]}")

if [ "${NOTIFY:-1}" = "0" ]; then
    echo "NOTIFY=0: no email. Subject would be: $SUBJECT" | tee -a "$LOG"
elif [ -z "${SMTP_EMAIL:-}" ] || [ -z "${SMTP_APP_PASSWORD:-}" ] || [ -z "${NOTIFY_EMAIL:-}" ]; then
    echo "No Spark email settings (~/.config/spark-notify/.env): no email. Subject would be: $SUBJECT" | tee -a "$LOG"
else
(cd inference && SUBJECT="$SUBJECT" BODY="Exit code: $STATUS
Steps: $STEPS
Log: $LOG

$STEP_LINES

$SUMMARY" uv run python -c \
'import os; from notify import send_email; send_email(os.environ["SUBJECT"], os.environ["BODY"])')
fi

tmux kill-session -t run
