#!/bin/bash
# Runs the follow-up experiments one after another (one job at a time: each uses all 4 cores).
cd "$(dirname "$0")"
C="--lr 5e-4 --inner-steps 2 --shots 2 --kl 0"
PLUG="--tasks examples/my_tasks.py data/news.jsonl data/emotion.jsonl data/sentiment.jsonl"
while pgrep -f "learner.py stream --out runs/main" >/dev/null; do sleep 20; done
echo "queue: real $(date -u +%H:%M)"
python3 learner.py stream --start runs/main/learner.pt --out runs/real $PLUG \
  --families news emotion sentiment roman weekday --watch add vocab zorb cipher parity reverse initials json \
  --updates 12 --eval-n 48 $C > runs/real.out 2>&1
echo "queue: l2l $(date -u +%H:%M)"
python3 learner.py l2l --experienced runs/main/learner.pt --out runs/l2l \
  --families mod sum_list shift facts last_letter --updates 8 --eval-every 4 --eval-n 24 $C > runs/l2l.out 2>&1
echo "queue: teach $(date -u +%H:%M)"
python3 teach.py --learner runs/real/learner.pt --script examples/teach_demo.txt > runs/teach_demo.out 2>&1
echo "queue: labelfree $(date -u +%H:%M)"
for fb in none verify; do
  python3 learner.py stream --out runs/labelfree_$fb --families max next count_letter \
    --feedback max=$fb next=$fb count_letter=$fb --updates 8 --eval-n 32 $C > runs/labelfree_$fb.out 2>&1
done
echo "queue: ablations $(date -u +%H:%M)"
python3 learner.py stream --out runs/abl_full --families vocab zorb parity cipher json --updates 8 --eval-n 24 $C > runs/abl_full.out 2>&1
python3 learner.py stream --out runs/abl_nomemory --families vocab zorb parity cipher json --updates 8 --eval-n 24 $C --memory 0 > runs/abl_nomemory.out 2>&1
python3 learner.py stream --out runs/abl_noreplay --families vocab zorb parity cipher json --updates 8 --eval-n 24 $C --replay 0 --anchor 0 --consolidate 0 > runs/abl_noreplay.out 2>&1
echo "queue: done $(date -u +%H:%M)"
