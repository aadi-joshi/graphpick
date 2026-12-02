#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB: extra no-graph decode sweeps on the L4, used for the graph-speed-up numbers.
# after the main queue: eager (no-graph) decode curves at context 1024 for the graph-benefit numbers
source ~/vv/bin/activate; cd ~/work; G=l4
true
DS="--n 256 --stride 64:1,256:4 --k 5"
for m in q06:Qwen/Qwen3-0.6B q8:Qwen/Qwen3-8B q17:Qwen/Qwen3-1.7B; do
  t=${m%%:*}; M=${m#*:}
  [ -s res/${G}_${t}_dec_exact_L1024.json ] || continue
  [ -s res/${G}_${t}_dec_eager_L1024.json ] || python profile_sweep2.py --model $M --kind decode $DS --ctx 1024 --graphs none --out res/${G}_${t}_dec_eager_L1024.json > logs/${G}_${t}_dec_eager_L1024.log 2>&1
  echo "$(date +%T) eager $t done"
done
echo EXTRA_DONE
# extra padded references (pad to 16 and to 64) for the piecewise-separable cost model
for spec in q06:Qwen/Qwen3-0.6B:1024 q06:Qwen/Qwen3-0.6B:512 q8:Qwen/Qwen3-8B:1024 q4:Qwen/Qwen3-4B:1024; do
  IFS=: read t M L <<< "$spec"; M="$M"
  [ -s res/${G}_${t}_dec_exact_L$L.json ] || continue
  for r in 16 64; do
    [ -s res/${G}_${t}_dec_pad${r}_L$L.json ] || python profile_sweep2.py --model $M --kind decode --n $r --stride $r:1 --k 5 --ctx $L --capture $r --out res/${G}_${t}_dec_pad${r}_L$L.json > logs/${G}_${t}_dec_pad${r}_L$L.log 2>&1
  done
  echo "$(date +%T) pads $t $L done"
done
echo PADS_DONE
