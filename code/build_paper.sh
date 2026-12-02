#!/bin/bash
# PLAIN-LANGUAGE NOTE: EARLIER STUDY (vLLM 0.32) job/helper script; kept for reproducibility of the older-engine section.
# run on the CPU box: refresh figures/tables into ~/paper and build the PDF
cd ~/paper; mkdir -p tab fig
cp ~/work/res/tab_curves.tex tab/curves.tex; cp ~/work/res/tab_load.tex tab/load.tex
for f in ~/work/res/tab_*.tex; do b=$(basename $f .tex); cp $f tab/${b#tab_}.tex; done
cp ~/work/fig/*.pdf fig/
latexmk -pdf -interaction=nonstopmode main.tex > build.log 2>&1
grep -E "^!|Undefined|undefined" build.log | sort | uniq | head -20
ls -la main.pdf
