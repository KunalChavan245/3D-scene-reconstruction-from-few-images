#!/usr/bin/env bash
# Anonymous review build (CVPR/ICCV [review] option): no author block, no GitHub link.
# Outputs:
#   paper/main-review.pdf          whole anonymous build (paper + appendix)
#   paper/build/paper-review.pdf   paper only (main text + references), for the paper upload
#   paper/build/supp-review.pdf    appendix only, for the supplementary-material upload
# The split uses poppler's pdfseparate/pdfunite; cross-references in the paper keep the
# appendix numbering (A, B, ...) of the supplement.
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -jobname=main-review -usepretex='\def\reviewbuild{1}' main.tex
n=$(pdfinfo main-review.pdf | awk '/^Pages:/{print $2}')
first=""
for p in $(seq 1 "$n"); do
  if pdftotext -f "$p" -l "$p" main-review.pdf - | grep -q '^Appendix$'; then first=$p; break; fi
done
[ -n "$first" ] || { echo "appendix start not found" >&2; exit 1; }
mkdir -p build; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
pdfseparate main-review.pdf "$tmp/p-%03d.pdf"
pdfunite $(for p in $(seq 1 $((first - 1))); do printf '%s/p-%03d.pdf ' "$tmp" "$p"; done) build/paper-review.pdf
pdfunite $(for p in $(seq "$first" "$n"); do printf '%s/p-%03d.pdf ' "$tmp" "$p"; done) build/supp-review.pdf
echo "paper: pages 1-$((first - 1)); supplement: pages $first-$n"
