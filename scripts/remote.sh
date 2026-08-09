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
#
# The leading slashes on /data/ /results/ /experiments/ matter. An rsync pattern with no
# leading slash matches that component at *any* depth, so a bare `data/` also excluded
# `hoifhli_release/manip/data/` and `holosoma/src/holosoma/holosoma/data/` -- both Python
# packages, not data. The first is what `transformer_object_motion_cond_diffusion` imports,
# so training died on the server with `No module named 'manip.data'` while working locally.
EXCLUDES=(
  --exclude '.git/' --exclude '__pycache__/' --exclude '*.py[cod]'
  --exclude '/data/' --exclude '/results/' --exclude '/experiments/'
  --exclude '.remote-logs/' --exclude 'openResult' --exclude 'openResults'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1/'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/h1/'
  --exclude 'holosoma/src/holosoma_retargeting/holosoma_retargeting/models/t1/'
  --exclude 'models/HU_D04_description/usd/'
  --exclude 'hoifhli_release/experiments/'
  # hoifhli_release/data/ is excluded except for CHOIS's OMOMO captions, which are 20 MB and
  # are the only text OMOMO has. Excluding the whole tree is why the first text pass on
  # gpu5090 silently produced one caption per object -- the annotations were not there, the
  # lookup returned None for every clip, and every OMOMO record fell through to the default.
  --exclude 'hoifhli_release/data/*'
  --include 'hoifhli_release/data/.chois_orig/'
  --include 'hoifhli_release/data/.chois_orig/processed_data/'
  --include 'hoifhli_release/data/.chois_orig/processed_data/omomo_text_anno_json_data/***'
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

# Jobs are tracked by pidfile, not by scanning command lines. The previous scheme marked
# each job with `env R2SR_JOB=$name bash -c ...` and looked for that string with pgrep -f,
# which cannot work: `env` *execs* bash, so the marker survives only in the environment and
# never appears in any argv. `ps`, `kill` and the duplicate-launch guard were all reading a
# string that is never there -- ps always said "nothing running", kill always said "not
# running", and the guard only ever matched the checker's own command line.
#
# setsid makes the job a session leader, so its pid is also its process-group id and
# `kill -TERM -$pid` takes the python child down with the wrapper. The old `pkill -f`
# signalled the wrapper alone and orphaned the training process.
pidfile() { echo "$LOGDIR/$1.pid"; }

job_running() {
  ssh -o ConnectTimeout=15 "$HOST" \
    "p=\$(cat '$(pidfile "$1")' 2>/dev/null) && [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null"
}

cmd_run() {
  local name=$1; shift
  [ $# -gt 0 ] || die "usage: remote.sh run <name> '<command>'"
  cmd_sync
  local log="$LOGDIR/$name.log" pidf runner
  pidf=$(pidfile "$name")
  runner="$LOGDIR/$name.sh"
  ! job_running "$name" || die "job $name already running (remote.sh kill $name)"

  # The job body goes up as a file rather than as a third level of nested quoting. The
  # heredoc is unquoted on purpose: $pidf/$ENV/$REMOTE and the command itself expand here,
  # while \$\$ and \$(date) are escaped so they reach the remote script intact.
  ssh -o ConnectTimeout=15 "$HOST" "mkdir -p $LOGDIR && cat > $runner" <<EOF
#!/usr/bin/env bash
echo \$\$ > $pidf
source /root/miniconda3/etc/profile.d/conda.sh
conda activate $ENV
cd $REMOTE
echo "=== \$(date) start: $*"
$*
echo "=== \$(date) exit \$?"
EOF

  echo "launching '$name' on $HOST"
  # setsid + nohup + closed stdin: survives this ssh session and any later disconnect.
  #
  # No `cd $REMOTE &&` in front of this -- the runner cds for itself, and `A && B &`
  # backgrounds the whole && list in a *subshell* whose own stdout/stderr are still ssh's
  # pipes. Only the inner redirection was moved to the log, so that subshell held the
  # connection open for the entire job: ssh blocked until training finished, and the
  # liveness check below then ran against an already-dead pid and reported every launch
  # as "exited immediately".
  ssh -o ConnectTimeout=15 "$HOST" \
    "setsid nohup bash $runner > $log 2>&1 < /dev/null & sleep 2"
  job_running "$name" || die "job $name exited immediately -- see: remote.sh logs $name"
  echo "  log: $log"
  echo "follow with:  bash scripts/remote.sh logs $name"
}

cmd_logs() { ssh -t -o ConnectTimeout=15 "$HOST" "tail -f -n 60 $LOGDIR/${1:?job name}.log"; }

cmd_ps() {
  ssh -o ConnectTimeout=15 "$HOST" "
    n=0
    for f in $LOGDIR/*.pid; do
      [ -e \"\$f\" ] || continue
      p=\$(cat \"\$f\") || continue
      kill -0 \"\$p\" 2>/dev/null || continue
      n=\$((n+1))
      printf '%-14s pid %-8s %s\n' \"\$(basename \"\$f\" .pid)\" \"\$p\" \\
             \"\$(ps -o etime= -p \"\$p\" | tr -d ' ')\"
    done
    [ \$n -gt 0 ] || echo 'nothing running'"
}

cmd_kill() {
  local pidf; pidf=$(pidfile "${1:?job name}")
  # Negative pid signals the whole process group, so the python child dies with the
  # wrapper instead of being orphaned. Falls back to the bare pid if the group is gone.
  ssh -o ConnectTimeout=15 "$HOST" "
    p=\$(cat '$pidf' 2>/dev/null)
    if [ -n \"\$p\" ] && kill -0 \"\$p\" 2>/dev/null; then
      kill -TERM -\"\$p\" 2>/dev/null || kill -TERM \"\$p\"
      echo killed
    else
      echo 'not running'
    fi"
}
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
