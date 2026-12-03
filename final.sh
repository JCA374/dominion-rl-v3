#!/bin/bash
# End of the 48-hour c3 push: stop c3c, pick its best checkpoint on the reserved late stream, one sealed promotion test.
cd "$(dirname "$0")"
systemctl --user stop rl-v3-c3c
sleep 20
echo "$(date '+%F %T') final: c3c stopped, picking" >> logs/ab_switch.log
.venv/bin/python experiments/final_pick.py --run c3c >> logs/final.log 2>&1
echo "$(date '+%F %T') final: done $(tail -n 1 logs/final.log)" >> logs/ab_switch.log
