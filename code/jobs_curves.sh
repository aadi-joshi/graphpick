#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
# usage: jobs_curves.sh GPUTAG   (decode: FULL graphs; prefill: PIECEWISE path; eager: no graphs)
source ~/vv/bin/activate; cd ~/work
G=$1
run() { tag=$1; shift; [ -f res/${G}_$tag.json ] && return; python profile_sweep.py "$@" --out res/${G}_$tag.json > logs/${G}_$tag.log 2>&1; echo "$tag $(grep -a 'WROTE\|Error' logs/${G}_$tag.log | tail -1)"; }
mkdir -p logs res
for m in q05:Qwen/Qwen2.5-0.5B-Instruct q15:Qwen/Qwen2.5-1.5B-Instruct q7:Qwen/Qwen2.5-7B-Instruct olmoe:allenai/OLMoE-1B-7B-0924-Instruct; do
  t=${m%%:*}; M=${m#*:}
  X="--gpu-util 0.90 --max-model-len 2048"
  run ${t}_dec_full  --model $M --sizes all:512 --n 512 --k 5 --prompt-len 4 --kind decode $X
  run ${t}_dec_eager --model $M --sizes eager   --n 512 --k 5 --prompt-len 4 --kind decode $X
  run ${t}_pre_pw    --model $M --sizes all:512 --n 512 --k 2 --kind prefill $X
  run ${t}_pre_eager --model $M --sizes eager   --n 512 --k 2 --kind prefill $X
done
echo JOBS_DONE
