#!/bin/bash
# Sequential A/B (two runs at once OOM'd on 7 GB): stop run $1, resume run $2 on 5 workers (reserved kingdoms excluded).
set -e
cd "$(dirname "$0")"
systemctl --user stop rl-v3-$1
sleep 20
! systemctl --user is-active -q rl-v3-$1 || { echo "$(date '+%F %T') $1 did not stop" >> logs/ab_switch.log; exit 1; }
systemctl --user reset-failed rl-v3-$2 2>/dev/null || true
systemd-run --user --unit=rl-v3-$2 --working-directory=$PWD bash -c "exec .venv/bin/python -u train.py --run $2 --continue --set workers=5 threads=4 exclude=results/holdout.json >> logs/$2.log 2>&1"
echo "$(date '+%F %T') switched $1 -> $2" >> logs/ab_switch.log
