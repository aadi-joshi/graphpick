#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB: extra no-graph decode sweeps, used for the graph-speed-up numbers (e.g. 2.2x).
# after the main queue: eager (no-graph) decode curves at context 1024 for the graph-benefit numbers
source ~/vv/bin/activate; cd ~/work; G=$1; H=$(echo $G | tr a-z A-Z)
until grep -q ${H}_QUEUE_DONE jobs_$G.out; do sleep 60; done
DS="--n 256 --stride 64:1,256:4 --k 5"
for m in q06:Qwen/Qwen3-0.6B q8:Qwen/Qwen3-8B q17:Qwen/Qwen3-1.7B; do
  t=${m%%:*}; M=${m#*:}
  [ -s res/${G}_${t}_dec_exact_L1024.json ] || continue
  [ -s res/${G}_${t}_dec_eager_L1024.json ] || python profile_sweep2.py --model $M --kind decode $DS --ctx 1024 --graphs none --out res/${G}_${t}_dec_eager_L1024.json > logs/${G}_${t}_dec_eager_L1024.log 2>&1
  echo "$(date +%T) eager $t done"
done
echo EXTRA_DONE
