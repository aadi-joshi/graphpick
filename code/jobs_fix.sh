#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
source ~/vv/bin/activate; cd ~/work; G=$1
until grep -q JOBS_DONE jobs_curves.out; do sleep 15; done
python profile_sweep.py --model Qwen/Qwen2.5-7B-Instruct --sizes all:512 --n 512 --k 2 --kind prefill --max-batched 2048 --max-model-len 2048 --gpu-util 0.92 --out res/${G}_q7_pre_pw.json > logs/${G}_q7_pre_pw.log 2>&1
echo "q7_pre_pw $(grep -a 'WROTE\|Error' logs/${G}_q7_pre_pw.log | tail -1)"
echo FIX_DONE
