#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB (T4): extra padded sweeps for the piecewise cost-model check.
source ~/vv/bin/activate; cd ~/work; G=t4
until grep -q PAD64_DONE jobs_pad64.out 2>/dev/null; do sleep 60; done
for spec in q06:Qwen3-0.6B:1024 q06:Qwen3-0.6B:512 q17:Qwen3-1.7B:1024; do
  IFS=: read t M L <<< "$spec"
  [ -s res/${G}_${t}_dec_exact_L$L.json ] || continue
  for r in 16 64; do
    [ -s res/${G}_${t}_dec_pad${r}_L$L.json ] || python profile_sweep2.py --model Qwen/$M --kind decode --n $r --stride $r:1 --k 5 --ctx $L --capture $r --out res/${G}_${t}_dec_pad${r}_L$L.json > logs/${G}_${t}_dec_pad${r}_L$L.log 2>&1
  done
  echo "$(date +%T) pads $t $L done"
done
echo PADS_DONE
