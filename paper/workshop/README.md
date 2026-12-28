> **Outdated (28 Dec 2026):** this version follows draft v4. The ICCV runs changed several claims (at 3 LLFF views COLMAP poses are level or ahead on held-out image halves and with FSGS; DTU and geometry are new). Rebuild it from draft v5 before using it.

# Four-page workshop version

A short version of the paper that keeps only the main finding: the cost of honest poses grows with the number of views, and the usual protocol hides it. It is meant for workshops **without proceedings**. Under CVF rules, a peer-reviewed workshop paper longer than 4 pages (references excluded) counts as a publication, and that would block the full paper at ICCV/WACV/3DV.

- `body.tex`: the shared text, tables and figure.
- `main.tex`: template and anonymity switches. `\def\template{cvpr|iclr}`, `\def\anon{0|1}`, `\workshopheader` (ICLR running header), `\anonrepourl` (link printed in anonymous builds; omitted if empty).
- `bash build.sh` builds all four variants into `build/`: `cvpr-named`, `cvpr-anon` (CVPR review style with ruler), `iclr-named`, `iclr-anon` (ICLR 2027 style).
- Main text length: about 3 pages in CVPR style and just under 4 in ICLR style (references excluded). Re-check after any edit.
- Every number comes from the full paper (`../sec/5_results.tex`), which takes them from `docs/results/`.

Style files: CVPR 2027 author kit (copied from `..`) and ICLR 2027 (github.com/ICLR/Master-Template, `iclr2027/`). If a workshop gives its own template, put `body.tex` into it.
