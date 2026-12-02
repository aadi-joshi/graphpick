#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
source ~/vv/bin/activate; cd ~/work; G=$1
until grep -q REPLAY_DONE jobs_replay.out; do sleep 20; done
gen() { python3 -c "
import sys; K=int(sys.argv[1]); M=int(sys.argv[2])
print(','.join(str(x) for x in sorted({max(1,round(M*(i+1)/K)) for i in range(K)})))" $1 $2; }
for m in q05:Qwen/Qwen2.5-0.5B-Instruct q7:Qwen/Qwen2.5-7B-Instruct; do
  t=${m%%:*}; M=${m#*:}
  for spec in eager 8:512 16:512 64:512 128:512 512:512; do
    if [ $spec = eager ]; then S=eager; else S=$(gen ${spec%%:*} ${spec#*:}); fi
    python capcost.py --model $M --sizes $S --tag ${t}_$spec --out rep/${G}_capcost.jsonl > logs/cap_${G}_${t}_${spec/:/of}.log 2>&1
    echo "$t $spec $(grep -a 'Graph capturing finished' logs/cap_${G}_${t}_${spec/:/of}.log | tail -1 | sed 's/.*finished/finished/') $(grep -a CAPCOST logs/cap_${G}_${t}_${spec/:/of}.log | cut -c1-200)"
  done
done
echo CAPCOST_DONE
