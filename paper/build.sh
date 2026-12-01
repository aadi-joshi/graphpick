pdflatex -interaction=nonstopmode main.tex > build.log 2>&1; bibtex main >> build.log 2>&1; pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1; pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1
grep -E "^!|Error|Undefined control|undefined" build.log | sort | uniq -c | head -30; grep -c "Warning" build.log; pdfinfo main.pdf | grep Pages
