#!/bin/bash
# Second batch, after run_queue.sh: does trying harder when stuck (--explore) let right/wrong feedback alone
# bootstrap tasks the model almost never gets right?
cd "$(dirname "$0")"
C="--lr 5e-4 --inner-steps 2 --shots 2 --kl 0"
while pgrep -f run_queue.sh >/dev/null; do sleep 20; done
echo "queue2: explore $(date -u +%H:%M)"
for ex in 12 0; do
  python3 learner.py stream --out runs/explore_$ex --families word_len next sort_nums \
    --feedback word_len=verify next=verify sort_nums=verify --updates 8 --eval-n 32 --explore $ex $C > runs/explore_$ex.out 2>&1
done
echo "queue2: done $(date -u +%H:%M)"
