#!/usr/bin/env bash
# Anonymous review build (CVPR/ICCV [review] option): no author block, no GitHub link.
# Output: paper/main-review.pdf
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -jobname=main-review -usepretex='\def\reviewbuild{1}' main.tex
