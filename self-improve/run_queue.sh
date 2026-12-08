#!/bin/bash
# Follow-up experiments, one after another (each uses all 4 cores), most important first.
cd "$(dirname "$0")"
C="--lr 5e-4"
PLUG="--tasks examples/my_tasks.py data/news.jsonl data/emotion.jsonl data/sentiment.jsonl"
while pgrep -f "learner.py stream --out runs/main" >/dev/null; do sleep 20; done
echo "queue: real $(date -u +%H:%M)"
# keep learning from the 20-task run: three real datasets and two new rule tasks, while checking old skills
python3 learner.py stream --start runs/main/learner.pt --out runs/real $PLUG \
  --families news emotion sentiment roman weekday --watch add vocab parity zorb cipher json compare max \
  --updates 12 --until 0.8 --eval-n 48 $C > runs/real.out 2>&1
echo "queue: teach $(date -u +%H:%M)"
python3 teach.py --learner runs/real/learner.pt --script examples/teach_demo.txt > runs/teach_demo.out 2>&1
echo "queue: l2l $(date -u +%H:%M)"
# learning to learn: never-seen tasks, from the plain model vs from the experienced one
python3 learner.py l2l --experienced runs/main/learner.pt --out runs/l2l \
  --families mod sum_list shift facts --updates 8 --eval-every 4 --eval-n 24 $C > runs/l2l.out 2>&1
echo "queue: ablations $(date -u +%H:%M)"
# what each part does, on a short stream of 5 tasks; "plain" also makes half the attempts without memory examples
for v in full plain nomemory noreplay; do
  case $v in full) X="";; plain) X="--plain-frac 0.5";; nomemory) X="--memory 0";; noreplay) X="--replay 0 --anchor 0 --consolidate 0";; esac
  python3 learner.py stream --out runs/abl_$v --families vocab parity zorb max --updates 6 --eval-n 24 $C $X > runs/abl_$v.out 2>&1
done
echo "queue: labelfree $(date -u +%H:%M)"
for fb in none verify; do
  python3 learner.py stream --out runs/labelfree_$fb --families max next count_letter \
    --feedback max=$fb next=$fb count_letter=$fb --updates 8 --eval-n 32 $C > runs/labelfree_$fb.out 2>&1
done
echo "queue: explore $(date -u +%H:%M)"
for ex in 12 0; do
  python3 learner.py stream --out runs/explore_$ex --families word_len next sort_nums \
    --feedback word_len=verify next=verify sort_nums=verify --updates 8 --eval-n 32 --explore $ex $C > runs/explore_$ex.out 2>&1
done
echo "queue: done $(date -u +%H:%M)"
