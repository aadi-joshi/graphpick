#!/bin/bash
# PLAIN-LANGUAGE NOTE: GPU JOB QUEUE run on an AWS machine (L4 or T4). It calls profile_sweep2.py (measure), serve_replay2.py (profile + evaluate) and make_sets2.py (optimise) in order and skips steps already done.
# Full L4 queue (vLLM 0.34): curves -> per-config profile -> sets -> repeated evals.
# Resumable: every step is skipped if its output exists.
source ~/vv/bin/activate; cd ~/work; G=l4
mkdir -p res rep logs sets
cv() { tag=$1; shift; [ -s res/${G}_$tag.json ] && return; python profile_sweep2.py "$@" --out res/${G}_$tag.json > logs/${G}_$tag.log 2>&1; echo "$(date +%T) $tag $(grep -a 'WROTE\|Error' logs/${G}_$tag.log | tail -1)"; }
DS="--n 256 --stride 64:1,256:4 --k 5"
PS="--n 2048 --stride 64:2,256:8,512:16,2048:64 --k 5"
curves() {  # model tag, hf id, decode context(s)
  t=$1; M=$2; shift 2
  for L in "$@"; do
    cv ${t}_dec_exact_L$L --model $M --kind decode $DS --ctx $L
    cv ${t}_dec_pad_L$L   --model $M --kind decode $DS --ctx $L --capture 256
  done
  cv ${t}_pre_exact --model $M --kind prefill $PS
  cv ${t}_pre_pad   --model $M --kind prefill $PS --capture 2048
  cv ${t}_pre_eager --model $M --kind prefill $PS --graphs none
}
rr() { tag=$1; shift; [ -s rep/${G}_$tag.json ] && return; python serve_replay2.py "$@" --out rep/${G}_$tag.json > logs/rep_${G}_$tag.log 2>&1; echo "$(date +%T) $tag $(grep -a 'RESULT\|Error' logs/rep_${G}_$tag.log | tail -1 | cut -c1-260)"; }
config() {  # cfg tag, model tag, hf id, trace, kind, rate, nreq, ctx, pin(1/0), sets...
  c=$1; t=$2; M=$3; tr=$4; kd=$5; r=$6; n=$7; L=$8; PIN=$9; shift 9
  base="--model $M --trace /home/ubuntu/data/$tr.csv --kind $kd --nreq $n --rate $r --max-in 2048 --max-out 512"
  rr ${c}_prof $base --offset 0
  [ -s sets/${G}_$c.json ] || python make_sets2.py --gpu $G --model $t --ctx $L --profile rep/${G}_${c}_prof.json --out sets/${G}_$c.json > logs/sets_${G}_$c.log 2>&1
  cat logs/sets_${G}_$c.log | cut -c1-200
  BL=$(python -c "import json;print(int(0.97*json.load(open('rep/${G}_${c}_prof.json'))['num_gpu_blocks']))")
  for rep in 1 2 3; do
    for name in $(python -c "import random,sys;s=sys.argv[2:];random.Random(int(sys.argv[1])).shuffle(s);print(' '.join(s))" $rep "$@"); do
      if [ "$name" = eager ]; then X="--eager 1"; else
        X=$(python -c "import json;d=json.load(open('sets/${G}_$c.json'))['$name'];print('--dsizes',','.join(map(str,d['dsizes'])) or 'none','--psizes',','.join(map(str,d['psizes'])) or 'none')"); fi
      if [ "$PIN" = 1 ]; then X="$X --blocks $BL"; fi
      rr ${c}_eval_${name}_r$rep $base --offset $n $X --seed $rep
    done
  done
}
# Controlled memory study for the KV-bound 8B model (config M = D's profile and sets): every set gets
# the KV budget vLLM itself computed with the same 1.14 GiB activation reserve, so only graph memory
# differs between sets (vLLM's activation profiler otherwise swings by ~0.9 GiB between runs).
cp -n sets/${G}_D.json sets/${G}_M.json
M8=Qwen/Qwen3-8B
base8="--model $M8 --trace /home/ubuntu/data/azure_conv.csv --kind azure --nreq 300 --rate 2 --max-in 2048 --max-out 512"
declare -A KVB=([default]=2762735309 [gp_priced]=3249274573 [pow2]=3125542605 [eager]=3328602815)
for rep in 1 2 3; do
  for name in $(python -c "import random,sys;s=sys.argv[2:];random.Random(int(sys.argv[1])).shuffle(s);print(' '.join(s))" $rep default gp_priced pow2 eager); do
    if [ "$name" = eager ]; then X="--eager 1"; else
      X=$(python -c "import json;d=json.load(open('sets/${G}_M.json'))['$name'];print('--dsizes',','.join(map(str,d['dsizes'])) or 'none','--psizes',','.join(map(str,d['psizes'])) or 'none')"); fi
    rr M_eval_${name}_r$rep $base8 --offset 300 $X --seed $rep --kv-bytes ${KVB[$name]}
  done
done
curves q4 Qwen/Qwen3-4B 1024
config C q4 Qwen/Qwen3-4B azure_code azure 4 600 1024 1 default gp12 gp24 gp_priced uniform12 pow2 eager
echo L4_QUEUE_DONE >> jobs_l4.out
