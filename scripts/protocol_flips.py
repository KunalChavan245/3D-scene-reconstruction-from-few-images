"""Find comparisons whose winner changes with an evaluation-protocol choice.

    python scripts/protocol_flips.py [--raw docs/results/raw] [--out docs/results/protocol_flips.md]

Reads only the aggregated tables in docs/results/raw (the RESULTS.md files copied from
the GPU sessions), so every number in the output can be traced to a committed table.
A comparison "A vs B" is evaluated under two protocols; it is a *flip* when the sign of
A - B differs between them and both differences are larger than the noise floor
(twice the largest seed std of the two cells involved, or 0.02 dB / 0.001 SSIM/LPIPS
when only one seed exists). Smaller differences are reported as "tie".
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Markdown table parsing
# --------------------------------------------------------------------------- #
def read_tables(path: Path) -> dict[str, list[dict[str, str]]]:
    """Map each '## heading' to the rows of the first table under it (header -> cell)."""
    tables: dict[str, list[dict[str, str]]] = {}
    heading, header, rows = None, None, []
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            if heading and header:
                tables.setdefault(heading, rows)
            heading, header, rows = line[3:].strip(), None, []
            continue
        if not line.startswith("|") or heading is None:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif set("".join(cells)) <= set("-: "):
            continue
        else:
            rows.append(dict(zip(header, cells)))
    if heading and header:
        tables.setdefault(heading, rows)
    return tables


def num(cell: str) -> tuple[float, float]:
    """'17.20 ± 0.07' -> (17.20, 0.07); '17.20' -> (17.20, 0.0)."""
    m = re.match(r"\s*([+-]?[0-9.]+)(?:\s*±\s*([0-9.]+))?", cell)
    if not m:
        raise ValueError(f"not a number: {cell!r}")
    return float(m.group(1)), float(m.group(2) or 0.0)


@dataclass
class Value:
    mean: float
    std: float
    source: str  # file and table it came from


class Results:
    def __init__(self, raw: Path):
        self.raw = raw
        self.cache: dict[str, dict] = {}

    def table(self, file: str, heading: str) -> list[dict[str, str]]:
        if file not in self.cache:
            self.cache[file] = read_tables(self.raw / file)
        for h, rows in self.cache[file].items():
            if h.startswith(heading):
                return rows
        raise KeyError(f"{file}: no table '{heading}'")

    def get(self, file: str, heading: str, column: str, **match) -> Value:
        rows = [r for r in self.table(file, heading) if all(r.get(k) == v for k, v in match.items())]
        if len(rows) != 1:
            raise KeyError(f"{file} / {heading}: {len(rows)} rows match {match}")
        mean, std = num(rows[0][column])
        return Value(mean, std, f"{file} › {heading}")


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
@dataclass
class Comparison:
    family: str  # the conclusion a paper would draw
    setting: str  # dataset / views
    a: str
    b: str
    protocol_1: str
    protocol_2: str
    metric: str
    a1: Value
    b1: Value
    a2: Value
    b2: Value

    def higher_is_better(self) -> bool:
        return self.metric != "LPIPS"

    def floor(self, x: Value, y: Value) -> float:
        base = 0.02 if self.metric == "PSNR" else 0.001
        return max(base, 2 * max(x.std, y.std))

    def verdict(self, x: Value, y: Value) -> int:
        d = x.mean - y.mean
        if not self.higher_is_better():
            d = -d
        return 0 if abs(d) <= self.floor(x, y) else (1 if d > 0 else -1)

    @property
    def d1(self) -> float:
        return self.a1.mean - self.b1.mean

    @property
    def d2(self) -> float:
        return self.a2.mean - self.b2.mean

    @property
    def status(self) -> str:
        v1, v2 = self.verdict(self.a1, self.b1), self.verdict(self.a2, self.b2)
        if v1 and v2 and v1 != v2:
            return "FLIP"
        if v1 == v2:
            return "same"
        return "tie in one"

    def winner(self, v: int) -> str:
        return {1: self.a, -1: self.b, 0: "tie"}[v]


def build(res: Results) -> list[Comparison]:
    out: list[Comparison] = []
    R = res

    # 1) Does training-pose refinement help? Scored with vs without test-pose refinement.
    po = [("poseopt_llff_3v_RESULTS.md", "LLFF 3v"), ("poseopt_mipnerf360_12v_RESULTS.md", "360 12v"),
          ("poseopt_mipnerf360_24v_RESULTS.md", "360 24v")]
    head = "Refining the training poses"
    for file, setting in po:
        for setting_name, priors in (("COLMAP poses, VGGT init", ("none", "mono")), ("VGGT poses, VGGT init", ("none", "mono"))):
            for prior in priors:
                try:
                    kw = dict(Setting=setting_name, **{"Depth prior": prior})
                    f1 = R.get(file, head, "PSNR, test poses refined", **kw, **{"Training poses": "fixed"})
                    r1 = R.get(file, head, "PSNR, test poses refined", **kw, **{"Training poses": "refined"})
                    f2 = R.get(file, head, "PSNR, not refined", **kw, **{"Training poses": "fixed"})
                    r2 = R.get(file, head, "PSNR, not refined", **kw, **{"Training poses": "refined"})
                except KeyError:
                    continue
                pose = setting_name.split(",")[0]
                out.append(Comparison("Training-pose refinement helps", f"{setting}, {pose}, prior {prior}",
                                      "refined training poses", "fixed training poses",
                                      "test poses refined", "test poses not refined", "PSNR", r1, f1, r2, f2))

    # 2) Honest (VGGT/DA3) vs leaky COLMAP poses at matched init, scored with vs without test-pose refinement.
    ctl = "Pose leakage controls"
    for file, ds, views, setting in [
        ("llff_3v_RESULTS.md", "llff", "3", "LLFF 3v"), ("llff_6v_9v_RESULTS.md", "llff", "6", "LLFF 6v"),
        ("llff_6v_9v_RESULTS.md", "llff", "9", "LLFF 9v"), ("mipnerf360_12v_RESULTS.md", "mipnerf360", "12", "360 12v"),
        ("mipnerf360_24v_RESULTS.md", "mipnerf360", "24", "360 24v"),
    ]:
        for model in ("VGGT", "DA3"):
            f = file if model == "VGGT" else "reviewer_da3_lambda_RESULTS.md"
            try:
                kw = dict(Dataset=ds, Views=views)
                h1 = R.get(f, ctl, "PSNR, test poses refined", Setting=f"{model} poses, {model} init", **kw)
                c1 = R.get(f, ctl, "PSNR, test poses refined", Setting=f"COLMAP poses, {model} init", **kw)
                h2 = R.get(f, ctl, "PSNR, not refined", Setting=f"{model} poses, {model} init", **kw)
                c2 = R.get(f, ctl, "PSNR, not refined", Setting=f"COLMAP poses, {model} init", **kw)
            except KeyError:
                continue
            out.append(Comparison("Honest poses are as good as leaky COLMAP poses", f"{setting}, {model} init",
                                  f"honest {model} poses", "leaky COLMAP poses",
                                  "test poses refined", "test poses not refined", "PSNR", h1, c1, h2, c2))

    # 2b) The same comparison across view counts (LLFF, VGGT, test poses refined).
    by_views = []
    for file, views in (("llff_3v_RESULTS.md", "3"), ("llff_6v_9v_RESULTS.md", "6"), ("llff_6v_9v_RESULTS.md", "9")):
        kw = dict(Dataset="llff", Views=views)
        by_views.append((f"LLFF {views}v", R.get(file, ctl, "PSNR, test poses refined", Setting="VGGT poses, VGGT init", **kw),
                         R.get(file, ctl, "PSNR, test poses refined", Setting="COLMAP poses, VGGT init", **kw)))
    for s2, a2, b2 in by_views[1:]:
        s1, a1, b1 = by_views[0]
        out.append(Comparison("Honest poses are as good as leaky COLMAP poses", "view count, VGGT init, test poses refined",
                              "honest VGGT poses", "leaky COLMAP poses", s1, s2, "PSNR", a1, b1, a2, b2))

    # 3) Does foundation-model initialisation help COLMAP poses? Across view counts (protocol = views).
    inits = []
    for file, ds, views, setting in [
        ("llff_3v_RESULTS.md", "llff", "3", "LLFF 3v"), ("llff_6v_9v_RESULTS.md", "llff", "6", "LLFF 6v"),
        ("llff_6v_9v_RESULTS.md", "llff", "9", "LLFF 9v"), ("mipnerf360_12v_RESULTS.md", "mipnerf360", "12", "360 12v"),
        ("mipnerf360_24v_RESULTS.md", "mipnerf360", "24", "360 24v"),
    ]:
        kw = dict(Dataset=ds, Views=views)
        sfm = R.get(file, ctl, "PSNR, test poses refined", Setting="COLMAP poses, SfM init", **kw)
        vg = R.get(file, ctl, "PSNR, test poses refined", Setting="COLMAP poses, VGGT init", **kw)
        inits.append((setting, vg, sfm))
    for i in range(len(inits)):
        for j in range(i + 1, len(inits)):
            (s1, a1, b1), (s2, a2, b2) = inits[i], inits[j]
            if s1.split()[0] != s2.split()[0]:
                continue  # compare view counts within a dataset
            out.append(Comparison("VGGT initialisation helps (COLMAP poses)", "view count", "VGGT init", "SfM init",
                                  s1, s2, "PSNR", a1, b1, a2, b2))

    # 4) Mono vs VGGT depth prior: with leaky COLMAP poses vs honest VGGT poses (matched VGGT init).
    mp = "Depth priors with matched initialisation"
    for file, ds, views, setting in [
        ("llff_3v_RESULTS.md", "llff", "3", "LLFF 3v"), ("llff_6v_9v_RESULTS.md", "llff", "6", "LLFF 6v"),
        ("llff_6v_9v_RESULTS.md", "llff", "9", "LLFF 9v"), ("mipnerf360_12v_RESULTS.md", "mipnerf360", "12", "360 12v"),
        ("mipnerf360_24v_RESULTS.md", "mipnerf360", "24", "360 24v"),
    ]:
        for metric, col in (("PSNR", "PSNR ↑"), ("SSIM", "SSIM ↑"), ("LPIPS", "LPIPS ↓")):
            kw = dict(Dataset=ds, Views=views)
            g = lambda s, p: R.get(file, mp, col, Setting=s, **{"Depth prior": p}, **kw)  # noqa: E731
            c, v = "COLMAP poses, VGGT init", "VGGT poses, VGGT init"
            out.append(Comparison("Mono depth prior beats VGGT depth prior", setting, "mono", "VGGT depth",
                                  "leaky COLMAP poses", "honest VGGT poses", metric,
                                  g(c, "mono"), g(c, "vggt"), g(v, "mono"), g(v, "vggt")))

    # 5) Mono vs VGGT depth prior across lambda (LLFF 3v, VGGT poses).
    lam = "Depth-prior weight"
    f = "reviewer_da3_lambda_RESULTS.md"
    for metric, col in (("PSNR", "PSNR ↑"), ("SSIM", "SSIM ↑"), ("LPIPS", "LPIPS ↓")):
        vals = {}
        for ld in ("0.0125", "0.05", "0.2", "0.8", "3.2"):
            vals[ld] = (R.get(f, lam, col, **{"Depth prior": "mono", "λ_depth": ld}),
                        R.get(f, lam, col, **{"Depth prior": "vggt", "λ_depth": ld}))
        for ld in ("0.8", "3.2"):
            out.append(Comparison("Mono depth prior beats VGGT depth prior", "LLFF 3v, VGGT poses", "mono", "VGGT depth",
                                  "λ 0.05 (default)", f"λ {ld}", metric, *vals["0.05"], *vals[ld]))
    return out


def render(comps: list[Comparison]) -> str:
    lines = [
        "# Protocol choices that change conclusions",
        "",
        "<!-- Generated by scripts/protocol_flips.py from the tables in docs/results/raw. Do not edit by hand. -->",
        "",
        "Each row is one comparison (A vs B) scored under two protocol choices. Δ = A − B "
        "(for LPIPS lower is better, so a negative Δ favours A). **FLIP** means each protocol has a clear "
        "winner and they differ; a difference counts as clear when it exceeds twice the larger seed std "
        "of the two cells (minimum 0.02 dB PSNR, 0.001 SSIM/LPIPS).",
        "",
    ]
    fams: dict[str, list[Comparison]] = {}
    for c in comps:
        fams.setdefault(c.family, []).append(c)
    lines += ["## Summary", "", "| Conclusion | Comparisons | Flips | Same winner | Tie in one protocol |", "|---|---|---|---|---|"]
    for fam, cs in fams.items():
        n = len(cs)
        fl = sum(c.status == "FLIP" for c in cs)
        same = sum(c.status == "same" for c in cs)
        lines.append(f"| {fam} | {n} | {fl} | {same} | {n - fl - same} |")
    lines.append("")
    for fam, cs in fams.items():
        lines += [f"## {fam}", "",
                  "| Setting | A vs B | Metric | Protocol 1 | Δ | Winner | Protocol 2 | Δ | Winner | Status |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in cs:
            fmt = "{:+.2f}" if c.metric == "PSNR" else "{:+.3f}"
            lines.append(
                f"| {c.setting} | {c.a} vs {c.b} | {c.metric} | {c.protocol_1} | {fmt.format(c.d1)} | "
                f"{c.winner(c.verdict(c.a1, c.b1))} | {c.protocol_2} | {fmt.format(c.d2)} | "
                f"{c.winner(c.verdict(c.a2, c.b2))} | {'**FLIP**' if c.status == 'FLIP' else c.status} |")
        lines.append("")
    srcs = sorted({v.source for c in comps for v in (c.a1, c.b1, c.a2, c.b2)})
    lines += ["## Sources", ""] + [f"- {s}" for s in srcs] + [""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default=str(ROOT / "docs" / "results" / "raw"))
    p.add_argument("--out", default=str(ROOT / "docs" / "results" / "protocol_flips.md"))
    args = p.parse_args()
    comps = build(Results(Path(args.raw)))
    text = render(comps)
    Path(args.out).write_text(text)
    n = sum(c.status == "FLIP" for c in comps)
    print(f"{len(comps)} comparisons, {n} flips -> {args.out}")


if __name__ == "__main__":
    main()
