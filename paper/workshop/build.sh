#!/usr/bin/env bash
# Builds the four workshop variants into build/: {cvpr,iclr}-{named,anon}.pdf
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for t in cvpr iclr; do
  for a in 0 1; do
    name="$t-$([ "$a" = 1 ] && echo anon || echo named)"
    pre="\\def\\template{$t}\\def\\anon{$a}\\input{main}"
    pdflatex -interaction=nonstopmode -halt-on-error -jobname="$name" "$pre" >/dev/null
    bibtex "$name" >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error -jobname="$name" "$pre" >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error -jobname="$name" "$pre" >/dev/null
    mv "$name.pdf" build/
    echo "built build/$name.pdf"
  done
done
grep -hE "Warning.*undefined|Overfull|^!" *.log | sort -u || true
rm -f *.aux *.bbl *.blg *.log *.out *.brf
