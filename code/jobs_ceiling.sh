#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
source ~/vv/bin/activate; cd ~/work; G=$1
until grep -q CAPCOST_DONE jobs_capcost.out; do sleep 20; done
S=$(python3 -c "print(','.join(str(x) for x in range(16,2049,16)))")
for m in q05:Qwen/Qwen2.5-0.5B-Instruct q15:Qwen/Qwen2.5-1.5B-Instruct; do
  t=${m%%:*}; M=${m#*:}
  for mode in pw eager; do
    f=res/${G}_${t}_ceil_${mode}.json; [ -f $f ] && continue
    if [ $mode = pw ]; then SZ=$S; else SZ=eager; fi
    python profile_sweep.py --model $M --sizes $SZ --n 2048 --k 2 --kind prefill --visit $S --max-model-len 4096 --out $f > logs/${G}_${t}_ceil_$mode.log 2>&1
    echo "$t $mode $(grep -a 'WROTE\|Error' logs/${G}_${t}_ceil_$mode.log | tail -1)"
  done
done
echo CEIL_DONE
