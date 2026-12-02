#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
# per config: profile (default set, trace segment A) -> sets -> evaluate all sets on segment B
source ~/vv/bin/activate; cd ~/work; G=$1; CONFIGS=$2
until grep -q FIX_DONE jobs_fix.out; do sleep 20; done
while pgrep -f serve_replay.py > /dev/null; do sleep 10; done
mkdir -p rep logs sets
rr() { tag=$1; shift; [ -f rep/${G}_$tag.json ] && return; while [ -f PAUSE ] || pgrep -f profile_sweep.py > /dev/null; do sleep 10; done; python serve_replay.py "$@" --out rep/${G}_$tag.json > logs/rep_${G}_$tag.log 2>&1; echo "$tag $(grep -a 'RESULT\|Error' logs/rep_${G}_$tag.log | tail -1 | cut -c1-330)"; }
for cfg in $CONFIGS; do
  IFS=: read t M tr kind r PIN <<< "$cfg"
  base="--model $M --trace /home/ubuntu/data/$tr.csv --kind $kind --nreq 600 --rate $r --max-in 2048 --max-out 512"
  rr ${t}_${tr}_r${r}_prof $base --offset 0
  python make_sets.py --gpu $G --model $t --profile rep/${G}_${t}_${tr}_r${r}_prof.json --out sets/${G}_${t}_${tr}_r${r}.json > logs/sets_${G}_${t}_${tr}_r${r}.log 2>&1
  cat logs/sets_${G}_${t}_${tr}_r${r}.log | cut -c1-200
  BL=$(python -c "import json;print(int(0.97*json.load(open('rep/${G}_${t}_${tr}_r${r}_prof.json'))['num_gpu_blocks']))")
  for name in default51 dp51 dp16 dp10 pow2 dp8 uniform8 default51b; do
    S=$(python -c "import json;print(','.join(map(str,json.load(open('sets/${G}_${t}_${tr}_r${r}.json'))['$name']['S'])))")
    if [ "$PIN" = 1 ]; then rr ${t}_${tr}_r${r}_eval_$name $base --offset 600 --sizes $S --blocks $BL; else rr ${t}_${tr}_r${r}_eval_$name $base --offset 600 --sizes $S; fi
  done
done
echo REPLAY_DONE
