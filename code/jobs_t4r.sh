#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB QUEUE (T4): re-run with the piecewise cost model (extra experiment; stopped and not used in the paper).
# Refined-model rerun on T4-B: sets from the piecewise-separable decode model, same seeds and KV pin.
source ~/vv/bin/activate; cd ~/work; G=t4
until grep -q PADS_DONE jobs_pads_t4.out 2>/dev/null; do sleep 30; done
python make_sets3.py --gpu $G --model q06 --ctx 512 --profile rep/${G}_B_prof.json --sets sets/${G}_B.json > logs/sets3_${G}_B.log 2>&1
cat logs/sets3_${G}_B.log
BL=$(python -c "import json;print(int(0.97*json.load(open('rep/${G}_B_prof.json'))['num_gpu_blocks']))")
base="--model Qwen/Qwen3-0.6B --trace /home/ubuntu/data/burstgpt.csv --kind burstgpt --nreq 300 --rate 2 --max-in 2048 --max-out 512"
for rep in 1 2 3; do
  for name in gp12r gp_pricedr; do
    out=rep/${G}_B_eval_${name}_r$rep.json; [ -s $out ] && continue
    X=$(python -c "import json;d=json.load(open('sets/${G}_B.json'))['$name'];print('--dsizes',','.join(map(str,d['dsizes'])) or 'none','--psizes',','.join(map(str,d['psizes'])) or 'none')")
    python serve_replay2.py $base --offset 300 $X --seed $rep --blocks $BL --out $out > logs/rep_${G}_B_eval_${name}_r$rep.log 2>&1
    echo "$(date +%T) $name r$rep $(grep -o '"throughput": [0-9.]*' logs/rep_${G}_B_eval_${name}_r$rep.log)"
  done
done
rsync -az -e "ssh -i ~/.ssh/cgb.pem -o StrictHostKeyChecking=no" ~/work/res ~/work/rep ~/work/logs ~/work/sets ubuntu@172.31.46.200:~/work/t4/
echo REFINED_DONE
sudo shutdown -h +5
