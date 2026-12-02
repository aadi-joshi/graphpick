#!/bin/bash
# Regenerate every vLLM-0.34 table and figure from the synced results and rebuild the paper.
# PLAIN-LANGUAGE GUIDE: the "make all results" script. Run on the analysis machine after
# the GPU runs finished. Each line below produces one table/figure of the paper:
#   e2e34.py      -> main results table        costs34.py   -> measured costs table
#   priced34.py   -> "how many graphs" table   loadsweep34  -> what-if study
#   startup34.py  -> start-up table            validate34   -> cost-model validation
#   plots34.py    -> all figures               then the LaTeX paper is rebuilt.
cd ~/work && . ~/vv/bin/activate && export PYTHONPATH=code
python code/e2e34.py l4 t4 > res34/e2e34.txt 2>&1
python code/costs34.py > /dev/null 2>&1
python code/priced34.py > res34/priced34.txt 2>&1
python code/loadsweep34.py > res34/loadsweep34.txt 2>&1
python code/startup34.py l4 > res34/startup34.txt 2>&1
rm -f res34/validate34_*.json res34/validate34.txt
for spec in "l4 q06 1024 A" "l4 q06 512 B" "l4 q4 1024 C" "l4 q06 1024 F" "t4 q06 1024 A" "t4 q06 512 B" "t4 q17 1024 E"; do
  set -- $spec; ls $1/rep/$1_$4_eval_default_r1.json > /dev/null 2>&1 || continue
  python code/validate34.py $spec >> res34/validate34.txt 2>&1
done
python code/plots34.py curves34 padmodel e2e validate > /dev/null 2>&1
mkdir -p ~/paper/tab ~/paper/fig34
cp res34/tab_e2e34.tex ~/paper/tab/e2e34.tex; cp res34/tab_costs34.tex ~/paper/tab/costs34.tex; cp res34/tab_priced34.tex ~/paper/tab/priced34.tex ; [ -s res34/tab_startup34.tex ] && cp res34/tab_startup34.tex ~/paper/tab/startup34.tex
cp fig34/*.pdf ~/paper/fig34/
cd ~/paper && bash build.sh > /dev/null 2>&1; pdflatex -interaction=nonstopmode main.tex > b2.log 2>&1
grep -c "undefined" b2.log; pdfinfo main.pdf | grep Pages
