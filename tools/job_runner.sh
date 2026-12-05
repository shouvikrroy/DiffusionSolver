#!/usr/bin/env bash
# Job runner: lets work be queued remotely through the git repo and run on THIS machine's GPU.
#
#   tmux new -s runner                      # a session that survives closing the terminal
#   bash tools/job_runner.sh                # start (from the repo root); Ctrl-C to stop
#   (detach: Ctrl-b then d;  re-attach later: tmux attach -t runner)
#
# Every INTERVAL seconds it pulls the repo. If jobs/pending/ holds a *.sh file, it runs the
# oldest one from the repo root with $OUT set to a fresh results/<timestamp>_<job>/ folder,
# then moves the job to jobs/done/, commits the results and pushes. One job at a time.
#
# SECURITY: this executes whatever is committed to jobs/pending/ in this repo. Keep the repo
# private, only give push access to people you trust, and stop the runner when not needed.
#
# Settings (environment variables): INTERVAL (s, default 120), JOB_TIMEOUT (default 6h),
# BRANCH (default main).

set -u

# bash reads scripts lazily, so a `git pull` that edits this file would corrupt the running
# loop. Run from a private copy instead.
if [ "${JOB_RUNNER_COPY:-}" != 1 ]; then
    tmp=$(mktemp /tmp/job_runner.XXXXXX.sh)
    cp "$0" "$tmp"
    JOB_RUNNER_COPY=1 exec bash "$tmp" "$@"
fi

INTERVAL="${INTERVAL:-120}"
JOB_TIMEOUT="${JOB_TIMEOUT:-6h}"
BRANCH="${BRANCH:-main}"
REPO="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "run this from inside the repo"; exit 1; }
cd "$REPO"

export LD_LIBRARY_PATH=        # keep a system CUDA toolkit from shadowing CUDA.jl's libraries

log() { echo "[runner $(date '+%F %T')] $*"; }

sync_repo() {
    git pull --rebase --autostash -q origin "$BRANCH" || log "WARNING: git pull failed"
}

push_repo() {
    for attempt in 1 2 3 4 5; do
        if git pull --rebase -q origin "$BRANCH" && git push -q origin "$BRANCH"; then
            return 0
        fi
        log "push failed (attempt $attempt), retrying in 20 s"
        sleep 20
    done
    log "ERROR: could not push; results are committed locally"
    return 1
}

log "watching $REPO (branch $BRANCH) every ${INTERVAL}s; job timeout $JOB_TIMEOUT"
while true; do
    sync_repo
    job=$(ls jobs/pending/*.sh 2>/dev/null | sort | head -n 1)
    if [ -n "$job" ]; then
        name=$(basename "$job" .sh)
        OUT="results/$(date +%Y%m%d-%H%M%S)_${name}"
        mkdir -p "$OUT" jobs/done
        log "starting $name -> $OUT"

        {   echo "job:      $name"
            echo "started:  $(date -Is)"
            echo "host:     $(hostname)"
            echo "commit:   $(git rev-parse HEAD)"
            echo "julia:    $(julia --version 2>&1)"
            nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,clocks.sm,temperature.gpu \
                       --format=csv,noheader 2>&1 | sed 's/^/gpu:      /'
        } > "$OUT/env.txt"
        echo "running" > "$OUT/STATUS"
        git mv "$job" "jobs/done/$name.sh"
        git add "$OUT"
        git commit -q -m "runner: start $name" && push_repo

        export OUT
        timeout "$JOB_TIMEOUT" bash "jobs/done/$name.sh" > "$OUT/log.txt" 2>&1
        code=$?
        echo "finished: $(date -Is)" >> "$OUT/env.txt"
        if [ $code -eq 0 ]; then echo "ok" > "$OUT/STATUS"
        elif [ $code -eq 124 ]; then echo "timeout after $JOB_TIMEOUT" > "$OUT/STATUS"
        else echo "failed (exit $code)" > "$OUT/STATUS"; fi
        log "finished $name: $(cat "$OUT/STATUS")"

        git add "$OUT"
        git commit -q -m "runner: $name $(cat "$OUT/STATUS")" && push_repo
    else
        sleep "$INTERVAL"
    fi
done
