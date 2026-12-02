#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB: extra padded-to-64 sweeps for the piecewise cost-model check.
# second padded reference (pad to 64) for the two-reference cost-model check
source ~/vv/bin/activate; cd ~/work; G=$1; WAITFILE=$2; WAITSTR=$3
until grep -q $WAITSTR $WAITFILE 2>/dev/null; do sleep 60; done
for m in q06:Qwen/Qwen3-0.6B; do t=${m%%:*}; M=${m#*:}
  [ -s res/${G}_${t}_dec_pad64_L1024.json ] || python profile_sweep2.py --model $M --kind decode --n 64 --stride 64:1 --k 5 --ctx 1024 --capture 64 --out res/${G}_${t}_dec_pad64_L1024.json > logs/${G}_${t}_dec_pad64_L1024.log 2>&1
done
echo PAD64_DONE
