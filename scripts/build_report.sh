#!/usr/bin/env bash
# Fills the tables from the result files, compiles report/report.pdf and checks the numbers.
set -e; cd "$(dirname "$0")/.."
python3 scripts/report_tables.py fill > /dev/null
cd report; pdflatex -interaction=nonstopmode -halt-on-error report > /dev/null; bibtex report > /dev/null
pdflatex -interaction=nonstopmode report > /dev/null; pdflatex -interaction=nonstopmode report > /dev/null; cd ..
python3 scripts/report_tables.py check
