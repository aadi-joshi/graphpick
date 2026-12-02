#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
source ~/vv/bin/activate; cd ~/work; G=l4
BL=$(python -c "import json;print(int(0.97*json.load(open('rep/l4_q05_azure_conv_r16_prof.json'))['num_gpu_blocks']))")
D=$(python -c "import cssel as C;print(','.join(map(str,C.vllm_default(512))))")
base="--model Qwen/Qwen2.5-0.5B-Instruct --trace /home/ubuntu/data/azure_conv.csv --kind azure --nreq 600 --rate 16 --max-in 2048 --max-out 512 --offset 600 --blocks $BL"
for spec in "default:$D" "naive2k:$D,1024,1536,2048" "opt2k:$D,544,576,608,640,672,736,800,928,992,1024,1120,1152,1248,1280,1344,1408,1472,1536,1728,1760,1792"; do
  n=${spec%%:*}; sz=${spec#*:}
  python serve_replay.py $base --sizes $sz --out rep/l4_q05_azure_conv_r16_ceil_$n.json > logs/rep_l4_ceil_$n.log 2>&1
  echo "$n $(grep -a 'RESULT\|Error' logs/rep_l4_ceil_$n.log | tail -1 | cut -c1-200)"
done
echo CEILE2E_DONE
