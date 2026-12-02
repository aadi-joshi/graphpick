#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
# padded-cost sweeps: only the 512 graph captured, so every batch b runs padded to 512
source ~/vv/bin/activate; cd ~/work; G=$1; MODELS=$2
touch PAUSE
while pgrep -f serve_replay.py > /dev/null; do sleep 10; done
for m in $MODELS; do
  t=${m%%:*}; M=${m#*:}
  f=res/${G}_${t}_dec_pad512.json; [ -f $f ] && continue
  python profile_sweep.py --model $M --sizes 512 --n 512 --k 5 --prompt-len 4 --kind decode --gpu-util 0.90 --max-model-len 2048 --out $f > logs/${G}_${t}_pad512.log 2>&1
  echo "$t pad512 $(grep -a 'WROTE\|Error' logs/${G}_${t}_pad512.log | tail -1)"
done
rm -f PAUSE
echo PAD_DONE
