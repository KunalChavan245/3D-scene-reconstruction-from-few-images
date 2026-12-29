"""All pre-ICCV experiments in one resumable driver (called by scripts/run_all_iccv.sh).

    python scripts/iccv_runs.py --work-root ~/mc/runI [--test] [--parts audit,noise,...] [--max-cost 40] [--rate 3.20]

Parts, in priority order. Every setting is fixed here, before any result exists (docs/ICCV_EXPERIMENTS.md
states the analysis for each part); nothing below reads an earlier result to choose what to run.

  prep      splits, VGGT priors (LLFF 3/6/9, 360 12/24, DTU 3/6/9), mono priors (DTU)
  audit     split-image audit of test-pose refinement + the matched baselines every other part compares
            with: COLMAP poses + VGGT init and VGGT poses, no prior, LLFF 3/6/9, 360 12/24, seed 0
            (Gaussians saved: these are the "key runs" in gaussians_key.zip)
  noise     controlled pose perturbation on COLMAP poses + VGGT init: rotation 0.1/0.3/1.0 deg,
            translation 1/3 % of camera spread, focal 2 %, and training-pose refinement at rotation
            1.0 deg and translation 3 %; LLFF 3/6/9, 360 12/24, seed 0
  dtu       DTU 3/6/9 views: reference poses + VGGT init, VGGT poses (both with the split-image audit,
            Gaussians saved), VGGT poses + training-pose refinement, mono prior on both pose sources
  conf      confidence diagnostic: VGGT depth unweighted / confidence / inverted / shuffled weights,
            VGGT poses, LLFF 3v (3 seeds) and 360 12v (seed 0); plus conf_visibility.py (CPU)
  recipe    honest baseline recipe, fixed in advance: VGGT poses + VGGT init + training-pose
            refinement (lr 1e-4) + unweighted VGGT depth at lambda 0.8 (chosen on LLFF 3v in the
            reviewer runs, so LLFF 3v is not a held-out setting), all 8 settings, seed 0, plus seeds
            1-2 at LLFF 3v and 360 12v
  fsgs      FSGS with COLMAP/reference vs VGGT poses (same VGGT init): LLFF 3/9, 360 12/24, DTU 3
  anysplat  AnySplat feed-forward, all 8 settings (aspect-preserving input), plus the official square
            crop at LLFF 3v and 360 12v
  geometry  Chamfer distance of every DTU run (CPU; needs the DTU ground truth fetched by the wrapper)
  corr      correlated-noise control, added after the noise results: rotation 0.3 / 1.0 deg and focal 2 %
            with every camera's error the same size as in part noise but agreeing between neighbouring
            cameras; LLFF 6/9, 360 12/24, seed 0 (90 runs)
  seeds     seeds 1-2 of the audit baselines (LLFF 3/9, 360 12/24) and of the two headline noise
            levels (rotation 0.3 deg, translation 3 %) at all 5 settings
  anysplat_white  the anysplat runs scored on a white background (AnySplat's own; added after the run)
  why       pose-geometry consistency test, added after the corr results: VGGT init unprojected through
            the (noisy) training cameras at exact / rot 0.3 deg / trans 3 % (LLFF 9v, 360 24v) and exact /
            rot 0.3 deg (LLFF 3v, 360 12v); reverse case VGGT poses + init through the exact COLMAP cameras
            (LLFF 9v, 360 24v); seed 0 (90 runs)
  matched   DTU 3/6/9 reference poses + VGGT init + training-pose refinement (45 runs)

Each part starts with a short smoke test (one run at 300 steps); a part whose smoke test fails is
skipped and the next one runs. Runs execute in a pool (2 per GPU; AnySplat 1 per GPU), each as its
own process; finished runs are skipped, so a restart resumes. Failed runs are retried twice at the
end of their part. summary.zip is rewritten after every part. With --max-cost no new run starts
once the estimated machine cost (elapsed hours x --rate) would pass the limit.

--test: the same parts on one GPU with one scene per dataset: a smoke run and one full-size run per
part, timed, then a projection of the full run's time and cost for 8 GPUs (test_report.md).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from fewview3d.anysplat import run_name as anysplat_run_name  # noqa: E402
from fewview3d.experiment import ExperimentConfig  # noqa: E402
from fewview3d.fsgs import METHOD_TAG  # noqa: E402
from fewview3d.registry import DATASETS, output_dir  # noqa: E402

PY = sys.executable
SETTINGS = [("llff", 3), ("llff", 6), ("llff", 9), ("mipnerf360", 12), ("mipnerf360", 24)]
DTU_SETTINGS = [("dtu", 3), ("dtu", 6), ("dtu", 9)]
NOISE = [dict(pose_noise_rot_deg=0.1), dict(pose_noise_rot_deg=0.3), dict(pose_noise_rot_deg=1.0),
         dict(pose_noise_trans=0.01), dict(pose_noise_trans=0.03), dict(pose_noise_focal=0.02),
         dict(pose_noise_rot_deg=1.0, optimize_train_poses=True), dict(pose_noise_trans=0.03, optimize_train_poses=True)]
# correlated control (added 2026-12-28, after the noise part's results): the same error sizes as three
# random-noise levels, but neighbouring cameras' errors agree (see perturb_cameras mode="corr")
CORR = [dict(pose_noise_rot_deg=0.3, pose_noise_mode="corr"), dict(pose_noise_rot_deg=1.0, pose_noise_mode="corr"),
        dict(pose_noise_focal=0.02, pose_noise_mode="corr")]
RECIPE = dict(optimize_train_poses=True, lambda_depth=0.8)  # with pose vggt, prior vggt
# minutes per run per process on an RTX 4090 with 2 processes per GPU (from the earlier sessions);
# replaced by the measured times of --test in its projection
MINUTES = {("llff", 3): 4.5, ("llff", 6): 5.0, ("llff", 9): 5.5, ("mipnerf360", 12): 5.5, ("mipnerf360", 24): 9.0,
           ("dtu", 3): 4.0, ("dtu", 6): 4.5, ("dtu", 9): 5.0, ("mipnerf360", 48): 14.0}
KIND_FACTOR = {"sweep": 1.0, "fsgs": 3.0, "anysplat": 0.6}


@dataclass
class Job:
    part: str
    kind: str  # sweep | fsgs | anysplat
    dataset: str
    scene: str
    views: int
    seed: int = 0
    pose: str = "colmap"
    prior: str = "none"
    init: str | None = None
    over: dict = field(default_factory=dict)  # ExperimentConfig overrides
    mode: str = "aspect"  # anysplat
    background: str = "black"  # anysplat scoring background

    def cfg(self) -> ExperimentConfig:
        kw = dict(pose_source=self.pose, depth_prior=self.prior, n_views=self.views, seed=self.seed, **self.over)
        if self.init:
            kw["init"] = self.init
        return ExperimentConfig(**kw)

    def out(self, work: Path) -> Path:
        if self.kind == "fsgs":
            c = ExperimentConfig(pose_source=self.pose, init="prior" if self.pose == "colmap" else "auto", n_views=self.views)
            return output_dir(work, self.dataset, self.scene, f"{c.run_name()}_{METHOD_TAG}")
        if self.kind == "anysplat":
            return output_dir(work, self.dataset, self.scene, anysplat_run_name(self.views, mode=self.mode,
                                                                                  background=self.background))
        return output_dir(work, self.dataset, self.scene, self.cfg().run_name())

    def minutes(self) -> float:
        m = MINUTES[(self.dataset, self.views)] * KIND_FACTOR[self.kind]
        if self.over.get("split_eval"):
            m += 2.0 if self.dataset == "mipnerf360" else 0.7
        return m * (1.1 if self.over.get("optimize_train_poses") else 1.0)


def flags(over: dict) -> list[str]:
    out = []
    for k, v in over.items():
        f = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out.append(f if v else "--no-" + f[2:])
        else:
            out += [f, str(v)]
    return out


def command(job: Job, a, smoke: bool = False, work: Path | None = None) -> list[str]:
    work = work or a.work_root
    common = ["--data-root", str(a.data_root), "--work-root", str(work), "--dataset", job.dataset, "--scenes", job.scene]
    if job.kind == "sweep":
        cell = f"{job.pose}:{job.prior}" + (f":{job.init}" if job.init else "")
        over = dict(job.over)
        over.setdefault("save_gaussians", False)
        over.setdefault("save_renders", job.part in ("audit", "dtu"))  # renders only for the figure runs
        if smoke:
            over.update(max_steps=300, pose_refine_steps=20)
        return [PY, str(HERE / "run_sweep.py"), *common, "--views", str(job.views), "--seeds", str(job.seed),
                "--cells", cell, *flags(over)]
    if job.kind == "fsgs":
        return [PY, str(HERE / "run_fsgs.py"), *common, "--views", str(job.views), "--poses", job.pose,
                "--fsgs-dir", str(a.fsgs_dir), "--fsgs-python", str(a.fsgs_python),
                *(["--iterations", "300", "--pose-refine-steps", "20"] if smoke else [])]
    return [str(a.anysplat_python), str(HERE / "run_anysplat.py"), *common, "--views", str(job.views),
            "--anysplat-dir", str(a.anysplat_dir), "--mode", job.mode, "--self-check", "--background", job.background,
            *(["--pose-refine-steps", "20"] if smoke else [])]


def scenes(dataset: str, test: bool) -> list[str]:
    if test:
        return {"llff": ["fern"], "mipnerf360": ["garden"], "dtu": ["scan8"]}[dataset]
    return DATASETS[dataset]["scenes"]


def build_parts(test: bool) -> dict[str, list[Job]]:
    P: dict[str, list[Job]] = {}

    def grid(part, settings, seeds=(0,), **kw):
        return [Job(part, "sweep", d, s, n, seed, **kw) for d, n in settings for s in scenes(d, test) for seed in seeds]

    P["audit"] = (grid("audit", SETTINGS, pose="colmap", init="prior", over=dict(split_eval=True, save_gaussians=True))
                  + grid("audit", SETTINGS, pose="vggt", over=dict(split_eval=True, save_gaussians=True)))
    P["noise"] = [j for nz in NOISE for j in grid("noise", SETTINGS, pose="colmap", init="prior", over=dict(nz))]
    # not at LLFF 3 views: with 3 cameras an error field that agrees between neighbours and sums to zero
    # cannot exist (neighbouring axes are 120 deg apart), so the control would not differ from random
    P["corr"] = [j for nz in CORR for j in grid("corr", SETTINGS[1:], pose="colmap", init="prior", over=dict(nz))]
    P["dtu"] = (grid("dtu", DTU_SETTINGS, pose="colmap", init="prior", over=dict(split_eval=True, save_gaussians=True))
                + grid("dtu", DTU_SETTINGS, pose="vggt", over=dict(split_eval=True, save_gaussians=True))
                + grid("dtu", DTU_SETTINGS, pose="vggt", over=dict(optimize_train_poses=True))
                + grid("dtu", DTU_SETTINGS, pose="colmap", prior="mono", init="prior")
                + grid("dtu", DTU_SETTINGS, pose="vggt", prior="mono"))
    conf = []
    for settings, seeds in (([("llff", 3)], (0, 1, 2)), ([("mipnerf360", 12)], (0,))):
        conf += grid("conf", settings, seeds, pose="vggt", prior="vggt")
        for mode in ("soft", "soft_inverted", "soft_shuffled"):
            conf += grid("conf", settings, seeds, pose="vggt", prior="vggt_conf", over=dict(conf_mode=mode))
    P["conf"] = conf
    P["recipe"] = (grid("recipe", SETTINGS + DTU_SETTINGS, pose="vggt", prior="vggt", over=dict(RECIPE))
                   + grid("recipe", [("llff", 3), ("mipnerf360", 12)], (1, 2), pose="vggt", prior="vggt", over=dict(RECIPE)))
    fs = [("llff", 3), ("llff", 9), ("mipnerf360", 12), ("mipnerf360", 24), ("dtu", 3)]
    P["fsgs"] = [Job("fsgs", "fsgs", d, s, n, pose=p) for p in ("colmap", "vggt") for d, n in fs for s in scenes(d, test)]
    P["anysplat"] = ([Job("anysplat", "anysplat", d, s, n, pose="anysplat") for d, n in SETTINGS + DTU_SETTINGS for s in scenes(d, test)]
                     + [Job("anysplat", "anysplat", d, s, n, pose="anysplat", mode="crop")
                        for d, n in [("llff", 3), ("mipnerf360", 12)] for s in scenes(d, test)])
    # pose-geometry consistency test ("why", added 2026-12-28 after the corr results; plan and rejection
    # criteria in docs/ICCV_EXPERIMENTS.md): the same noise as part noise, but the VGGT init unprojected
    # through the noisy training cameras, each with its zero-noise control; plus the reverse case
    why = []
    big, small = [("llff", 9), ("mipnerf360", 24)], [("llff", 3), ("mipnerf360", 12)]
    for nz in (dict(), dict(pose_noise_rot_deg=0.3), dict(pose_noise_trans=0.03)):
        why += grid("why", big, pose="colmap", init="prior", over=dict(nz, init_through="train"))
    for nz in (dict(), dict(pose_noise_rot_deg=0.3)):
        why += grid("why", small, pose="colmap", init="prior", over=dict(nz, init_through="train"))
    why += grid("why", big, pose="vggt", over=dict(init_through="colmap"))
    P["why"] = why
    # matched comparisons the claims need: reference/COLMAP poses with training-pose refinement on DTU
    # (VGGT + refinement was compared with unrefined reference poses only)
    P["matched"] = grid("matched", DTU_SETTINGS, pose="colmap", init="prior", over=dict(optimize_train_poses=True))
    # seeds 1-2 of the DTU pose-source cells (added 2026-12-28): the matched comparison (both pose sources with
    # training-pose refinement) first, then the fixed-pose cells; the same options as the seed-0 runs
    P["seeds_dtu_matched"] = (grid("seeds_dtu_matched", DTU_SETTINGS, (1, 2), pose="colmap", init="prior",
                                   over=dict(optimize_train_poses=True))
                              + grid("seeds_dtu_matched", DTU_SETTINGS, (1, 2), pose="vggt", over=dict(optimize_train_poses=True)))
    P["seeds_dtu_fixed"] = (grid("seeds_dtu_fixed", DTU_SETTINGS, (1, 2), pose="colmap", init="prior", over=dict(split_eval=True))
                            + grid("seeds_dtu_fixed", DTU_SETTINGS, (1, 2), pose="vggt", over=dict(split_eval=True)))
    # optional seeds 1-2 for two more seed-0 results of the main tables (added 2026-12-28, for the DTU
    # fixed-seed rerun, scripts/dtu_fixed_seeds_fresh.sh): the DTU mono-prior cells of part dtu (PSNR vs
    # geometry flip) and Mip-NeRF 360 at 48 views (part views48)
    P["seeds_dtu_mono"] = (grid("seeds_dtu_mono", DTU_SETTINGS, (1, 2), pose="colmap", prior="mono", init="prior")
                           + grid("seeds_dtu_mono", DTU_SETTINGS, (1, 2), pose="vggt", prior="mono"))
    # COLMAP on the training views only as the honest pose source (added 2026-12-29; poses from
    # scripts/colmap_train_poses.py, VGGT depth as init in its frame). 48 views first: the smoke test uses the
    # first job, and scenes whose training views were not all registered have no prior and fail on purpose.
    ct = [("mipnerf360", 48), ("mipnerf360", 24), ("mipnerf360", 12), ("llff", 9), ("llff", 6), ("llff", 3)]
    P["colmaptrain"] = (grid("colmaptrain", ct, pose="colmaptrain", over=dict(split_eval=True))
                        + grid("colmaptrain", [("mipnerf360", 48), ("mipnerf360", 24)], pose="colmaptrain",
                               over=dict(optimize_train_poses=True)))
    # depth-prior weight sweep at Mip-NeRF 360 12v (added 2026-12-28; the lambda claim rested on LLFF 3v only).
    # Needs the mono depth maps of the 12-view training images (scripts/queue2_iccv.sh computes them).
    lam = []
    for prior in ("mono", "vggt"):
        for ld in (0.05, 0.2, 0.8, 3.2):
            if prior == "vggt" and ld == 0.05:
                continue  # already run by part conf (unweighted VGGT depth, 360 12v, seed 0)
            lam += grid("lambda360", [("mipnerf360", 12)], pose="vggt", prior=prior,
                        over={} if ld == 0.05 else dict(lambda_depth=ld))
    P["lambda360"] = lam
    # one more view count at the high end (added 2026-12-28): Mip-NeRF 360 at 48 views. Needs the 48-view
    # splits and VGGT priors (scripts/queue2_iccv.sh makes them).
    v48 = [("mipnerf360", 48)]
    P["views48"] = (grid("views48", v48, pose="colmap", init="prior", over=dict(split_eval=True))
                    + grid("views48", v48, pose="vggt", over=dict(split_eval=True))
                    + grid("views48", v48, pose="vggt", over=dict(optimize_train_poses=True))
                    + grid("views48", v48, pose="colmap", init="prior", over=dict(optimize_train_poses=True)))
    P["seeds_views48"] = [j for seed in (1, 2) for j in (
        grid("seeds_views48", v48, (seed,), pose="colmap", init="prior", over=dict(split_eval=True))
        + grid("seeds_views48", v48, (seed,), pose="vggt", over=dict(split_eval=True))
        + grid("seeds_views48", v48, (seed,), pose="vggt", over=dict(optimize_train_poses=True))
        + grid("seeds_views48", v48, (seed,), pose="colmap", init="prior", over=dict(optimize_train_poses=True)))]
    # a third pose estimator from the pairwise-matching family (added 2026-12-28): MASt3R global alignment on
    # the training views (priors from estimate_vggt.py --model mast3r, see scripts/queue3_iccv.sh), the same
    # two cells as the DA3 check: its poses + its points, and COLMAP poses + the same MASt3R points
    m3 = [("llff", 3), ("llff", 9), ("mipnerf360", 12), ("mipnerf360", 24)]
    P["mast3r"] = (grid("mast3r", m3, pose="mast3r")
                   + grid("mast3r", m3, pose="colmap", init="prior", over=dict(mv_model="mast3r")))
    P["anysplat_white"] = [replace(j, part="anysplat_white", background="white") for j in P["anysplat"]]
    P["geometry"] = []
    key = [("llff", 3), ("llff", 9), ("mipnerf360", 12), ("mipnerf360", 24)]
    P["seeds"] = (grid("seeds", key, (1, 2), pose="colmap", init="prior", over=dict(split_eval=True))
                  + grid("seeds", key, (1, 2), pose="vggt", over=dict(split_eval=True))
                  + [j for nz in (dict(pose_noise_rot_deg=0.3), dict(pose_noise_trans=0.03))
                     for j in grid("seeds", SETTINGS, (1, 2), pose="colmap", init="prior", over=dict(nz))])
    return P


ORDER = ["audit", "noise", "dtu", "conf", "recipe", "fsgs", "anysplat", "anysplat_white", "geometry", "corr", "seeds", "why", "matched",
         "seeds_dtu_matched", "seeds_dtu_fixed", "lambda360", "views48",
         "mast3r", "seeds_dtu_mono", "seeds_views48", "colmaptrain"]


class Driver:
    def __init__(self, a):
        self.a = a
        self.t0 = time.time()
        self.log_dir = a.base / "logs_iccv"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.status: dict[str, str] = {}
        self.timing: dict[str, list[float]] = {}
        self.current = ""
        self.stop_flag = False
        self.progress = (0, 0, 0)

    # ------------------------------------------------------------------ cost / progress
    def hours(self) -> float:
        return (time.time() - self.t0) / 3600 + self.a.setup_hours

    def cost(self) -> float:
        return self.hours() * self.a.rate

    def say(self, msg: str) -> None:
        print(f"\n######## {time.strftime('%H:%M')} {msg}", flush=True)

    def line(self) -> str:
        done, total, running = self.progress
        lim = f" of limit ${self.a.max_cost:.2f}" if self.a.max_cost else ""
        return (f"[{time.strftime('%H:%M')}] elapsed {self.hours():.2f} h, est. cost ${self.cost():.2f}{lim} | "
                f"part {self.current}: {done}/{total} runs done, {running} running")

    def heartbeat(self) -> None:
        while True:
            time.sleep(300)
            print(self.line(), flush=True)

    def over_budget(self, margin_h: float = 0.15) -> bool:
        return bool(self.a.max_cost) and (self.hours() + margin_h) * self.a.rate >= self.a.max_cost

    # ------------------------------------------------------------------ pool
    def run_pool(self, jobs: list[Job], per_gpu: int, part: str) -> list[Job]:
        """Run jobs (skipping finished ones) on gpus x per_gpu slots; return the failed ones."""
        a = self.a
        todo = [j for j in jobs if not (j.out(a.work_root) / "results.json").exists()]
        total = len(jobs)
        slots = [(g, k) for g in range(a.gpus) for k in range(per_gpu)]
        free, running, failed = list(slots), {}, []
        log = open(self.log_dir / f"{part}.log", "a")
        while todo or running:
            while todo and free and not self.stop_flag:
                if self.over_budget():
                    self.say(f"COST LIMIT ${a.max_cost:.2f} reached: no new runs start")
                    self.stop_flag = True
                    break
                job, slot = todo.pop(0), free.pop(0)
                cmd = command(job, a)
                log.write(f"\n$ CUDA_VISIBLE_DEVICES={slot[0]} {' '.join(cmd)}\n")
                log.flush()
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(slot[0]), "PYTHONUNBUFFERED": "1"}
                running[subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)] = (job, slot, time.time())
            if self.stop_flag and not running:
                break
            time.sleep(2)
            for proc in [p for p in running if p.poll() is not None]:
                job, slot, t = running.pop(proc)
                free.append(slot)
                if proc.returncode == 0 and (job.out(a.work_root) / "results.json").exists():
                    self.timing.setdefault(f"{job.kind}:{job.dataset}:{job.views}", []).append((time.time() - t) / 60)
                else:
                    failed.append(job)
            self.progress = (sum((j.out(a.work_root) / "results.json").exists() for j in jobs), total, len(running))
        log.close()
        return failed

    def smoke(self, part: str, job: Job) -> bool:
        a = self.a
        sm = a.base / "smoke_iccv"
        for sub in ("splits", "priors"):
            src = a.work_root / sub / job.dataset / job.scene
            dst = sm / sub / job.dataset / job.scene
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src, dst)
        log = self.log_dir / f"smoke_{part}.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"}
        cmd = command(job, a, smoke=True, work=sm)
        with open(log, "w") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
        res = job.out(sm) / "results.json"
        ok = rc == 0 and res.exists()
        if ok:
            m = json.loads(res.read_text())["metrics"]
            self.say(f"SMOKE {part.upper()} OK: {job.dataset} {job.scene} {job.views}v PSNR {m['psnr']:.2f}")
        else:
            self.say(f"SMOKE {part.upper()} FAILED (see {log}): part {part} skipped")
            print("".join(open(log).readlines()[-12:]), flush=True)
        return ok

    # ------------------------------------------------------------------ parts
    def run_part(self, part: str, jobs: list[Job]) -> None:
        a = self.a
        self.current = part
        per_gpu = 1 if part.startswith("anysplat") else a.per_gpu
        if part == "geometry":
            self.geometry()
            return
        if part == "fsgs" and not a.fsgs_ok:
            self.status[part] = "skipped (FSGS install failed)"
            return
        if part.startswith("anysplat") and not a.anysplat_ok:
            self.status[part] = "skipped (AnySplat install failed)"
            return
        if not jobs:
            self.status[part] = "nothing to run"
            return
        est = sum(j.minutes() for j in jobs if not (j.out(a.work_root) / "results.json").exists()) / (a.gpus * per_gpu) / 60
        self.say(f"PART {part}: {len(jobs)} runs, about {est:.1f} h on {a.gpus} GPU(s) | {self.line()}")
        if part == "colmaptrain":  # only scenes whose training views COLMAP registered in full have a prior
            has = [j for j in jobs if (a.work_root / "priors" / j.dataset / j.scene / f"colmaptrain_{j.views}views.npz").exists()]
            self.say(f"colmaptrain: {len(jobs) - len(has)} of {len(jobs)} runs have no full COLMAP-train reconstruction: not run")
            jobs = has
            if not jobs:
                self.status[part] = "nothing to run (no full reconstruction)"
                return
        if not self.smoke(part, jobs[0]):
            self.status[part] = "skipped (smoke test failed)"
            return
        if a.test:
            # one full-size run, timed, for the projection
            failed = self.run_pool(jobs[:1], 1, part)
        else:
            failed = self.run_pool(jobs, per_gpu, part)
            for attempt in (1, 2):
                if not failed or self.stop_flag:
                    break
                self.say(f"retry {attempt}: {len(failed)} failed run(s) of part {part}")
                failed = self.run_pool(failed, per_gpu, part)
        done = sum((j.out(a.work_root) / "results.json").exists() for j in (jobs[:1] if a.test else jobs))
        self.status[part] = f"{done}/{1 if a.test else len(jobs)} runs" + (f", {len(failed)} failed" if failed else "")
        if part == "conf":
            for d, n in (("llff", 3), ("mipnerf360", 12)):
                subprocess.run([PY, str(HERE / "conf_visibility.py"), "--work-root", str(a.work_root), "--dataset", d,
                                "--views", str(n), "--out", str(a.base / f"conf_visibility_{d}_{n}v.md")], cwd=ROOT)

    def geometry(self) -> None:
        a = self.a
        gt = a.base / "dtu_gt"
        flag = a.base / "dtu_gt.ok"
        for _ in range(60):  # wait up to 30 min for the background download
            if flag.exists() or (a.base / "dtu_gt.failed").exists():
                break
            time.sleep(30)
        if not flag.exists():
            self.status["geometry"] = "skipped: DTU ground truth not available (geometry_points kept for later scoring)"
            return
        rc = subprocess.run([PY, str(HERE / "dtu_geometry.py"), "--work-root", str(a.work_root), "--gt-root", str(gt),
                             "--workers", str(min(32, os.cpu_count() or 8))], cwd=ROOT,
                            stdout=open(self.log_dir / "geometry.log", "w"), stderr=subprocess.STDOUT).returncode
        self.status["geometry"] = "done" if rc == 0 else "failed (see logs_iccv/geometry.log)"

    # ------------------------------------------------------------------ packing
    def pack(self) -> None:
        a = self.a
        res_dir = a.base / "results_iccv"
        subprocess.run([PY, str(HERE / "aggregate.py"), "--work-root", str(a.work_root), "--out", str(res_dir)],
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        (a.base / "iccv_status.json").write_text(json.dumps(
            {"status": self.status, "hours": self.hours(), "est_cost": self.cost(), "timing_minutes": self.timing}, indent=1))
        name = a.base / ("summary_test.zip" if a.test else "summary.zip")
        tmp = name.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in list(res_dir.glob("*")) + list(a.base.glob("conf_visibility_*.md")) + list(a.base.glob("*pose_errors*.txt")) + list(a.base.glob("install_*.log")) \
                    + list(a.base.glob("fetch_dtu*.log")) + list(a.base.glob("pose_consistency/*")) \
                    + [a.base / "iccv_status.json", a.base / "test_report.md"]:
                if f.is_file():
                    z.write(f, f.relative_to(a.base))
            for f in a.work_root.glob("outputs/*/*/*/results.json"):
                z.write(f, f.relative_to(a.base))
            for f in self.log_dir.glob("*.log"):
                z.writestr(str(f.relative_to(a.base)), "".join(open(f, errors="replace").readlines()[-400:]))
        tmp.replace(name)
        self.say(f"{name.name} updated ({len(list(a.work_root.glob('outputs/*/*/*/results.json')))} results) | {self.line()}")

    def pack_gaussians(self) -> None:
        """gaussians_key.zip: the audit (and DTU audit) runs' Gaussians as float16 .npz, for later re-evaluation."""
        import numpy as np
        import torch

        a = self.a
        out = a.base / "gaussians_key.zip"
        paths = sorted(a.work_root.glob("outputs/*/*/*/gaussians.pt"))
        if not paths:
            return
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for p in paths:
                g = torch.load(p, map_location="cpu")
                buf = __import__("io").BytesIO()
                np.savez_compressed(buf, **{k: v.numpy().astype(np.float16) for k, v in g.items()})
                rel = p.parent.relative_to(a.work_root)
                z.writestr(f"gaussians/{rel}/gaussians_fp16.npz", buf.getvalue())
                cams = json.loads((p.parent / "results.json").read_text())
                z.writestr(f"gaussians/{rel}/results.json", json.dumps(cams))
        self.say(f"gaussians_key.zip: {len(paths)} runs, {out.stat().st_size / 1e9:.2f} GB")

    def test_report(self) -> None:
        a = self.a
        lines = ["# Test-mode report", "", "| Part | Status |", "|---|---|"]
        lines += [f"| {p} | {s} |" for p, s in self.status.items()]
        measured = {k: sum(v) / len(v) for k, v in self.timing.items()}
        # project the full run with measured minutes where available (1 process per GPU in test mode;
        # 2 per GPU in the full run is assumed to give ~1.6x the throughput of 1)
        full = build_parts(test=False)
        lines += ["", "## Projection for the full run on 8 GPUs", "", f"| Part | Runs | Hours | Cost at ${a.full_rate:.2f}/h |", "|---|---|---|---|"]
        tot = 0.0
        for part in ORDER:
            jobs = full.get(part, [])
            mins = 0.0
            for j in jobs:
                k = f"{j.kind}:{j.dataset}:{j.views}"
                mins += (measured[k] * 2 / 1.6) if k in measured else j.minutes()
            per = 8 if part.startswith("anysplat") else 16
            h = mins / per / 60
            tot += h
            lines.append(f"| {part} | {len(jobs)} | {h:.2f} | ${h * a.full_rate:.2f} |")
        lines += [f"| **all parts** | | **{tot:.2f}** | **${tot * a.full_rate:.2f}** (plus about 0.7 h setup and 0.5 h smoke tests) |", "",
                  "Measured minutes per run in test mode (1 process on 1 GPU):", ""]
        lines += [f"- {k}: {v:.1f} min" for k, v in sorted(measured.items())]
        (a.base / "test_report.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=Path(os.environ.get("BASE", Path.home() / "mc")))
    p.add_argument("--work-root", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--parts", default=",".join(["prep"] + ORDER))
    p.add_argument("--test", action="store_true")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--per-gpu", type=int, default=2)
    p.add_argument("--rate", type=float, default=3.20, help="machine price per hour, for the cost estimate")
    p.add_argument("--full-rate", type=float, default=3.20, help="8-GPU machine price, for the test-mode projection")
    p.add_argument("--max-cost", type=float, default=0.0, help="stop starting runs at this estimated cost ($)")
    p.add_argument("--setup-hours", type=float, default=0.0, help="time already spent on setup, counted in the cost")
    p.add_argument("--fsgs-dir", type=Path, default=None)
    p.add_argument("--fsgs-python", type=Path, default=None)
    p.add_argument("--anysplat-dir", type=Path, default=None)
    p.add_argument("--anysplat-python", type=Path, default=None)
    a = p.parse_args()
    a.work_root = a.work_root or (a.base / ("runI_test" if a.test else "runI"))
    a.fsgs_dir = a.fsgs_dir or a.base / "FSGS"
    a.fsgs_python = a.fsgs_python or a.base / "fsgs_env/bin/python"
    a.anysplat_dir = a.anysplat_dir or a.base / "AnySplat"
    a.anysplat_python = a.anysplat_python or Path(PY)  # AnySplat's few extra packages go into the main venv
    a.fsgs_ok = (a.base / "fsgs.ok").exists()
    a.anysplat_ok = (a.base / "anysplat.ok").exists()
    if a.gpus is None:
        import torch

        a.gpus = 1 if a.test else max(1, torch.cuda.device_count())
    parts = [x.strip() for x in a.parts.split(",") if x.strip()]
    unknown = set(parts) - set(["prep"] + ORDER)
    if unknown:
        raise SystemExit(f"unknown parts {sorted(unknown)}; choose from prep,{','.join(ORDER)}")
    d = Driver(a)
    threading.Thread(target=d.heartbeat, daemon=True).start()
    d.say(f"ICCV runs: parts {parts}, {a.gpus} GPU(s), work root {a.work_root}, rate ${a.rate}/h"
          + (f", cost limit ${a.max_cost}" if a.max_cost else "") + (" [TEST MODE]" if a.test else ""))
    if "prep" in parts:
        d.current = "prep"
        rc = subprocess.run(["bash", str(HERE / "iccv_prep.sh"), str(a.work_root), str(a.data_root), "1" if a.test else "0"],
                            cwd=ROOT).returncode
        if rc != 0:
            d.say("PREP FAILED: splits or priors missing; stopping")
            d.status["prep"] = "failed"
            d.pack()
            raise SystemExit(1)
        d.status["prep"] = "done"
    all_parts = build_parts(a.test)
    for part in ORDER:
        if part not in parts:
            continue
        if d.stop_flag:
            d.status[part] = "not started (cost limit)"
            continue
        try:
            d.run_part(part, all_parts[part])
        except Exception as e:  # noqa: BLE001 - one broken part must not stop the rest
            d.status[part] = f"error: {type(e).__name__}: {e}"
            d.say(f"PART {part} raised {type(e).__name__}: {e}")
        d.pack()
    if a.test:
        d.test_report()
        d.pack()
    elif "audit" in parts or "dtu" in parts:
        try:
            d.pack_gaussians()
        except Exception as e:  # noqa: BLE001
            d.say(f"gaussians_key.zip failed: {e}")
    d.say("ALL DONE | " + d.line())
    for k, v in d.status.items():
        print(f"  {k:9s} {v}")


if __name__ == "__main__":
    main()
