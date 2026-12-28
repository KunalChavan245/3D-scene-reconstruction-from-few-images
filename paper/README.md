# Paper draft

Paper draft (v5, 28 Dec 2026, aimed at ICCV 2027), in the CVPR 2027 template (no ICCV 2027 kit yet). Blue [Pending] marks are results still running (parts `why` and `matched`). `workshop/` and the arXiv package in project files still follow v4.

- `main.tex` – entry point; switch between draft / review / camera-ready at the top.
- `sec/` – one file per section; `X_suppl.tex` is the appendix.
- `main.bib` – references, each checked against its publisher or arXiv page.
- `figures/` – made by `python paper/scripts/make_paper_figures.py` (run from the repo root). Every plotted number is copied from `docs/results/`.
- `cvpr.sty`, `ieeenat_fullname.bst`, `preamble.tex` – unchanged from https://github.com/cvpr-org/author-kit.

Build: `cd paper && latexmk -pdf main.tex` (needs a TeX Live with `latexmk`; works on Overleaf too: upload the folder and set `main.tex` as the main file).

Red `[TODO: ...]` marks are gaps only the author can fill.
