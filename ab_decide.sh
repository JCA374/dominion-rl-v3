#!/bin/bash
# 10:30: c3b stops (timer ab-stop-2); screen both arms at matched CPU hours, then start run c3c (Gemini's plan B rank 2:
# longer credit horizon lam 0.98, value weight 1.0, half the games against frozen c2, 2,400 games (RAM), lr 1e-4).
set -e
cd "$(dirname "$0")"
systemctl --user stop rl-v3-c3b || true
sleep 20
read START NH < <(.venv/bin/python experiments/ab_decide.py)
echo "$(date '+%F %T') decision: start c3c from $START (nh $NH)" >> logs/ab_switch.log
systemctl --user reset-failed rl-v3-c3c 2>/dev/null || true
systemd-run --user --unit=rl-v3-c3c --working-directory=$PWD bash -c "exec .venv/bin/python -u train.py --run c3c --init_from $START --stage 3 --set nh=$NH games=2400 lam=0.98 vf=1.0 temp=1.0 lr=0.0001 frozen=c2:0.5,c1:0.0 drill_share=0.0 eval_vs=c2 eval_kingdoms=50 goal_every=0 exclude=results/holdout.json workers=5 threads=4 seed=c3c >> logs/c3c.log 2>&1"
echo "$(date '+%F %T') started c3c" >> logs/ab_switch.log
