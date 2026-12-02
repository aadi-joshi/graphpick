#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB: start-up study (engine start time, capture time, graph memory) analysed by startup34.py.
# Clean start-up study (KV not pinned): time to ready, capture time, graph memory, KV capacity.
source ~/vv/bin/activate; cd ~/work; G=$1
true
for cm in A:Qwen/Qwen3-0.6B C:Qwen/Qwen3-4B D:Qwen/Qwen3-8B; do
  c=${cm%%:*}; M=${cm#*:}
  [ -s sets/${G}_$c.json ] || continue
  for rep in 1 2 3; do
    for name in default gp12 gp_priced eager; do
      out=rep/${G}_S${c}_${name}_r$rep.json
      [ -s $out ] && continue
      if [ $name = eager ]; then X="--eager 1"; else
        X=$(python -c "import json;d=json.load(open('sets/${G}_$c.json'))['$name'];print('--dsizes',','.join(map(str,d['dsizes'])) or 'none','--psizes',','.join(map(str,d['psizes'])) or 'none')"); fi
      python serve_replay2.py --model $M --trace /home/ubuntu/data/azure_conv.csv --kind azure --nreq 8 --rate 4 $X --out $out > logs/rep_${G}_S${c}_${name}_r$rep.log 2>&1
      echo "$(date +%T) S$c $name r$rep $(grep -o '"init_s": [0-9.]*' logs/rep_${G}_S${c}_${name}_r$rep.log)"
    done
  done
done
echo STARTUP_DONE
