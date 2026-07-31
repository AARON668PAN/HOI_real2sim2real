#!/usr/bin/env bash
# Edit locally, run on gpu5090. Not a scheduler -- there is nothing to schedule with one
# node and one user. This only does the two things that are actually needed: get the code
# up there, and start something that survives the ssh session dying.
#
#   bash scripts/remote.sh sync                     push code (dry-run with -n)
#   bash scripts/remote.sh gpu                      which of the 8 cards are free
#   bash scripts/remote.sh run retarget 'python scripts/batch_retarget.py --objects largebox'
#   bash scripts/remote.sh ps                       what is running
#   bash scripts/remote.sh logs retarget            follow a job's log
#   bash scripts/remote.sh kill retarget
#   bash scripts/remote.sh pull data/hu_d04_retargeted/largebox/x.npz
#   bash scripts/remote.sh shell
#
# rsync rather than git-push for the edit loop. Committing in order to test something
# means either polluting history with "wip" or amending constantly, and both are worse
# than a 2-second sync. git stays the durable record: commit when the change is real,
# sync whenever you want to run it. The two are independent on purpose.
#
# Sync is one-way, local -> remote. Results come back only through an explicit `pull`,
# so nothing that happens on the server can silently overwrite what you are editing.
set -euo pipefail

HOST=${R2SR_HOST:-gpu5090}
REMOTE=${R2SR_REMOTE_ROOT:-/root/HOI_real2sim2real}
ENV=${R2SR_ENV:-hoi}
LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$REMOTE/.remote-logs"

# Excluded from sync: generated output, and the vendored meshes for robots this project
# does not use (283 MB of g1/h1/t1) plus the Isaac USD stage (84 MB). Anything the server
# needs to *produce* lives on the server; anything it needs to *read* that is large gets
# fetched there directly rather than pushed through this pipe.
EXCLUDES=(
  --exclude '.git/' --exclude '__pycache__/' --exclude '*.py[cod]'
  --exclude 'data/' --exclude 'results/' --exclude 'experiments/'
  --exclude '.remote-logs/' --exclude 'openResult' --exclude 'openResults'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1/'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/h1/'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/t1/'
  --exclude 'models/HU_D04_description/usd/'
  --exclude 'hoifhli_release/experiments/' --exclude 'hoifhli_release/data/'
)

die() { echo "$*" >&2; exit 1; }

# Every remote command goes through the same conda activation. Failing here with a clear
# message beats a bare "python: command not found" forty minutes into a job.
remote_sh() {
  ssh -o ConnectTimeout=15 "$HOST" "bash -lc '
    source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
    conda activate $ENV 2>/dev/null || { echo \"conda env $ENV missing on $HOST\" >&2; exit 1; }
    cd $REMOTE 2>/dev/null || { echo \"$REMOTE not synced yet -- run: remote.sh sync\" >&2; exit 1; }
    $1'"
}

cmd_sync() {
  echo "syncing $LOCAL -> $HOST:$REMOTE"
  ssh -o ConnectTimeout=15 "$HOST" "mkdir -p $REMOTE $LOGDIR"
  # -L dereferences symlinks into real files. Several model directories reach their
  # meshes through a symlink to an absolute path under this workstation's home --
  # holosoma/.../models/hu_d04/meshes -> /home/limx/.../HU_D04_description/meshes.
  # Copied as a link it dangles on the server, and the failure is quiet: the URDF's 32
  # mesh references resolve to nothing, Isaac Sim imports an articulation with no visual
  # geometry, and the render comes out as an empty floor with a few marker dots.
  rsync -azL --delete --info=stats1 "${EXCLUDES[@]}" "$@" \
    "$LOCAL/" "$HOST:$REMOTE/"
}

cmd_gpu() {
  ssh -o ConnectTimeout=15 "$HOST" '
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
               --format=csv,noheader,nounits |
    awk -F", *" "{printf \"GPU %s  util %3s%%  mem %6s/%s MiB  %s\n\", \$1,\$2,\$3,\$4, (\$2<5 && \$3<500 ? \"FREE\" : \"busy\")}"'
}

cmd_run() {
  local name=$1; shift
  [ $# -gt 0 ] || die "usage: remote.sh run <name> '<command>'"
  cmd_sync
  local log="$LOGDIR/$name.log"
  echo "launching '$name' on $HOST"
  # setsid + nohup + closed stdin: survives this ssh session and any later disconnect.
  ssh -o ConnectTimeout=15 "$HOST" "bash -lc '
    mkdir -p $LOGDIR
    if pgrep -f \"R2SR_JOB=$name \" >/dev/null; then
      echo \"job $name already running (remote.sh kill $name)\" >&2; exit 1
    fi
    cd $REMOTE
    setsid nohup env R2SR_JOB=$name bash -c \"
      source /root/miniconda3/etc/profile.d/conda.sh
      conda activate $ENV
      echo \\\"=== \\\$(date) start: $* \\\"
      $*
      echo \\\"=== \\\$(date) exit \\\$?\\\"
    \" > $log 2>&1 < /dev/null &
    sleep 1; echo \"  log: $log\"'"
  echo "follow with:  bash scripts/remote.sh logs $name"
}

cmd_logs() { ssh -t -o ConnectTimeout=15 "$HOST" "tail -f -n 60 $LOGDIR/${1:?job name}.log"; }
cmd_ps()   { ssh -o ConnectTimeout=15 "$HOST" \
             'ps -eo pid,etime,args | grep "R2SR_JOB=" | grep -v grep || echo "nothing running"'; }
cmd_kill() { ssh -o ConnectTimeout=15 "$HOST" "pkill -f 'R2SR_JOB=${1:?job name} ' && echo killed || echo 'not running'"; }
cmd_shell(){ ssh -t "$HOST" "cd $REMOTE 2>/dev/null; bash -l"; }

cmd_pull() {
  local src=${1:?remote path, relative to the repo root}
  local dst=${2:-$LOCAL/$(dirname "$src")}
  mkdir -p "$dst"
  rsync -avz --info=stats1 "$HOST:$REMOTE/$src" "$dst/"
}

case "${1:-}" in
  sync)  shift; cmd_sync "$@" ;;
  gpu)   cmd_gpu ;;
  run)   shift; cmd_run "$@" ;;
  ps)    cmd_ps ;;
  logs)  shift; cmd_logs "$@" ;;
  kill)  shift; cmd_kill "$@" ;;
  pull)  shift; cmd_pull "$@" ;;
  shell) cmd_shell ;;
  *)     sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 1 ;;
esac
