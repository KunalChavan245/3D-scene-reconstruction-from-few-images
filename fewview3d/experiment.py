"""One experiment = one scene, one split, one pose source, one depth prior, one seed.

``run_experiment`` wires everything together and writes ``results.json``. The
two protocol axes the study is about are:

``pose_source``
    ``colmap``: the standard few-view protocol. Training and test poses come from
    COLMAP run on *all* images of the scene, so information from held-out views
    leaks into the training cameras (and, with ``init=sfm_all``, into the
    initial point cloud).

    ``vggt``: the honest protocol. Poses, intrinsics and the initial points come
    from a multi-view model that saw only the training views. Test cameras are
    mapped into that frame and refined photometrically at evaluation time.

    ``da3``: the same honest protocol with a second, independently trained model
    (Depth Anything 3) in place of VGGT, to check that the honest-pose results are
    not specific to one pose estimator. ``mv_model`` picks which model's point
    cloud a COLMAP-pose control run (``init=prior``) starts from.

``depth_prior``
    ``none``; ``mono`` (per-image relative inverse depth, Pearson loss);
    ``vggt`` (multi-view depth, L1 with every pixel weighted equally); or
    ``vggt_conf`` (the same multi-view depth, L1 weighted per pixel by VGGT's own
    confidence, see ``conf_mode``). ``vggt`` vs ``vggt_conf`` isolates what the
    confidence map adds.

Depth losses only use pixels the current render actually covers (alpha above
``depth_min_alpha``); an empty pixel has no meaningful rendered depth.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .dataset import SceneData
from .gaussians import create_optimizers, init_gaussians, random_points_in_bounds
from .geometry import (
    align_cameras_sim3,
    apply_sim3_to_c2w,
    camera_extent,
    invert_se3,
    perturb_cameras,
    pose_errors,
    scale_intrinsics,
    se3_exp,
    unproject_depth,
)
from .losses import confidence_depth_loss, confidence_weights, pearson_depth_loss, photometric_loss
from .metrics import image_metrics
from .pose_refine import refine_camera_pose
from .priors import MultiViewPrior, load_mono_prior, load_mv_prior, mv_prior_path, resize_map
from .render import pick_backend, render


POSEOPT_DEFAULT_LR = 1e-4
LAMBDA_DEPTH_DEFAULT = 0.05


@dataclass
class ExperimentConfig:
    # protocol
    pose_source: str = "colmap"  # colmap | vggt
    depth_prior: str = "none"  # none | mono | vggt | vggt_conf
    init: str = "auto"  # auto | sfm_all | sfm_train | random | prior
    n_views: int = 3
    seed: int = 0
    # depth loss
    lambda_depth: float = 0.05  # a non-default value is an ablation and goes into the run name
    depth_align: str = "auto"  # auto | none | scale | scale_shift
    conf_mode: str = "soft"  # none | threshold | soft | soft_inverted | soft_shuffled (vggt_conf only)
    conf_lo_q: float = 0.2
    conf_hi_q: float = 0.8
    depth_start_step: int = 0
    depth_min_alpha: float = 0.5  # depth losses ignore pixels with lower rendered opacity
    # optimisation
    max_steps: int = 10_000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    lambda_dssim: float = 0.2
    lr_means: float = 1.6e-4
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    optimize_train_poses: bool = False
    lr_pose: float = POSEOPT_DEFAULT_LR  # training-pose correction; translation in units of the scene size
    # densification (gsplat DefaultStrategy)
    refine_start: int = 500
    refine_stop_frac: float = 0.5
    refine_every: int = 100
    reset_every: int = 3000
    grow_grad2d: float = 2e-4
    prune_opa: float = 0.005
    # initialisation
    max_init_points: int = 100_000
    n_random_points: int = 10_000
    init_conf_q: float = 0.3
    sfm_min_views: int = 2
    mv_model: str = "vggt"  # vggt | da3 | mast3r: multi-view model behind init=prior with COLMAP poses (pose_source=da3 forces da3)
    # controlled pose perturbation (COLMAP poses only): known errors added to the training cameras,
    # which are then handled exactly like estimated poses (test cameras mapped through the same Sim(3))
    pose_noise_rot_deg: float = 0.0
    pose_noise_trans: float = 0.0  # fraction of the camera spread
    pose_noise_focal: float = 0.0  # relative focal error, random sign per camera
    pose_noise_mode: str = "random"  # random | corr (same sizes, errors agree between neighbouring cameras)
    # init=prior: which cameras the multi-view model's depth maps are unprojected through (pose-geometry
    # consistency test). "model": the model's own cameras (default; with COLMAP poses the cloud is then moved
    # into the COLMAP frame by one Sim(3), so it does not follow injected pose noise). "train": the training
    # cameras actually used (COLMAP poses only; with pose noise the init then agrees with the noisy poses, as
    # VGGT's init agrees with VGGT's poses). "colmap": the exact COLMAP cameras mapped into the model's frame
    # (estimated poses only; the reverse case: an init that agrees with the exact poses, not the model's).
    init_through: str = "model"  # model | train | colmap
    # evaluation
    test_pose_refine: str = "auto"  # auto (= on, for every pose source) | on | off
    pose_refine_steps: int = 200
    pose_refine_lr: float = 2e-3
    pose_refine_focal: bool = False  # also tune the test camera's focal length (diagnostic, see reeval_saved.py)
    split_eval: bool = False  # also run the split-image audit of test-pose refinement (see evaluate)
    with_lpips: bool = True
    save_renders: bool = True
    save_gaussians: bool = True  # write gaussians.pt (about 60 MB per run at 250k Gaussians)
    # runtime
    backend: str = "auto"  # auto | gsplat | torch
    device: str = "auto"
    # mid-run checkpointing (only when the run has an out_dir)
    ckpt_every: int = 1000  # save a resumable checkpoint every N steps; 0 turns it off
    resume: bool = True  # continue from out_dir/checkpoint.pt if it exists
    keep_checkpoint: bool = False  # keep checkpoint.pt after results.json is written

    def run_name(self) -> str:
        name = f"pose-{self.pose_source}_prior-{self.depth_prior}_{self.n_views}v_seed{self.seed}"
        # A non-default initialisation is a control run; its name says so (and keeps it out of the main tables).
        name += f"_init-{self.init}" if self.init != "auto" else ""
        if self.pose_source == "colmap" and self.mv_model != "vggt" and resolve_init(self) == "prior":
            name += f"_mv-{self.mv_model}"  # control run started from another model's point cloud
        if pose_noise_active(self):
            name += "_" + noise_label(self)  # controlled-perturbation run
        if self.init_through != "model":
            name += f"_initvia-{self.init_through}"  # init unprojected through other cameras (consistency test)
        if self.depth_prior == "vggt_conf" and self.conf_mode != "soft":
            name += f"_conf-{self.conf_mode}"  # confidence-weighting diagnostic
        if self.depth_prior != "none" and self.lambda_depth != LAMBDA_DEPTH_DEFAULT:
            name += f"_ld{self.lambda_depth:g}"  # depth-weight ablation
        if self.optimize_train_poses:
            # Refining the training poses is an ablation; like a control run, its name says so.
            name += "_poseopt" + (f"-lr{self.lr_pose:g}" if self.lr_pose != POSEOPT_DEFAULT_LR else "")
        return name


@dataclass
class Views:
    """A set of cameras with their images, on the training device."""

    images: torch.Tensor  # (N, H, W, 3) float in [0, 1]
    K: torch.Tensor  # (N, 3, 3)
    w2c: torch.Tensor  # (N, 4, 4)
    names: list[str]
    masks: torch.Tensor | None = None  # (N, H, W) bool: score only these pixels (DTU's object masks)


MULTIVIEW_PRIORS = ("vggt", "vggt_conf")
DEPTH_PRIORS = ("none", "mono", *MULTIVIEW_PRIORS)
# Multi-view models that can supply honest poses, an initial point cloud and multi-view depth.
MV_MODELS = ("vggt", "da3", "mast3r", "colmaptrain")  # colmaptrain: COLMAP on the training views only (scripts/colmap_train_poses.py)
POSE_SOURCES = ("colmap", *MV_MODELS)


def pose_noise_active(cfg: "ExperimentConfig") -> bool:
    return bool(cfg.pose_noise_rot_deg or cfg.pose_noise_trans or cfg.pose_noise_focal)


def noise_label(cfg: "ExperimentConfig") -> str:
    """``noise-r1-t0.03`` style label (only the non-zero components)."""
    parts = [f"{k}{v:g}" for k, v in (("r", cfg.pose_noise_rot_deg), ("t", cfg.pose_noise_trans),
                                      ("f", cfg.pose_noise_focal)) if v]
    return "noise-" + "-".join(parts) + ("" if cfg.pose_noise_mode == "random" else f"-{cfg.pose_noise_mode}")


def resolve_mv_model(cfg: "ExperimentConfig") -> str:
    """Which multi-view model's prior file this run reads (poses, point cloud and/or depth)."""
    if cfg.mv_model not in MV_MODELS:
        raise ValueError(f"unknown mv_model {cfg.mv_model!r}; choose from {MV_MODELS}")
    if cfg.pose_source in MV_MODELS:
        if cfg.mv_model not in ("vggt", cfg.pose_source):
            raise ValueError(f"pose_source={cfg.pose_source} reads its own prior; mv_model={cfg.mv_model!r} contradicts it")
        model = cfg.pose_source
    else:
        model = cfg.mv_model
    if model != "vggt" and cfg.depth_prior in MULTIVIEW_PRIORS:
        # The multi-view depth priors are named after VGGT; keep the labels honest rather than
        # silently feeding another model's depth under that name.
        raise ValueError(f"depth_prior={cfg.depth_prior!r} is VGGT depth; with {model} use none or mono")
    return model


def effective_conf_mode(cfg: "ExperimentConfig") -> str:
    """Plain ``vggt`` weights every pixel equally; only ``vggt_conf`` uses the confidence map."""
    return cfg.conf_mode if cfg.depth_prior == "vggt_conf" else "none"


@dataclass
class DepthPrior:
    kind: str  # "disparity" (relative inverse depth) or "depth"
    depth: torch.Tensor  # (N, H, W)
    conf: torch.Tensor | None = None


def _device(cfg: ExperimentConfig) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_views(images: np.ndarray, K: np.ndarray, w2c: np.ndarray, names: list[str], device) -> Views:
    return Views(
        images=torch.as_tensor(images, dtype=torch.float32, device=device) / 255.0,
        K=torch.as_tensor(K, dtype=torch.float32, device=device),
        w2c=torch.as_tensor(w2c, dtype=torch.float32, device=device),
        names=list(names),
    )


# --------------------------------------------------------------------------- #
# Protocol setup
# --------------------------------------------------------------------------- #
def resolve_init(cfg: ExperimentConfig) -> str:
    if cfg.init != "auto":
        return cfg.init
    return "prior" if cfg.pose_source in MV_MODELS else "sfm_train"


def resolve_depth_align(cfg: ExperimentConfig) -> str:
    """Multi-view depth shares the frame of the poses only if both come from the same model."""
    if cfg.depth_align != "auto":
        return cfg.depth_align
    return "none" if cfg.pose_source in MV_MODELS else "scale_shift"


def points_from_prior(prior: MultiViewPrior, images: np.ndarray, cfg: ExperimentConfig,
                      c2w: np.ndarray | None = None, K: np.ndarray | None = None, depth_scale: float = 1.0):
    """Unproject the confident part of the predicted depth maps into one coloured point cloud.

    By default each map goes through the model's own camera. ``c2w`` / ``K`` (at the prior's processing
    size) / ``depth_scale`` replace them, e.g. to unproject through other training cameras."""
    h, w = prior.proc_hw
    c2w = invert_se3(prior.w2c) if c2w is None else c2w
    K = prior.K if K is None else K
    xyz, rgb = [], []
    for i in range(len(prior.names)):
        pts = unproject_depth(prior.depth[i].astype(np.float64) * depth_scale, K[i], c2w[i]).reshape(-1, 3)
        img = torch.as_tensor(images[i], dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        col = torch.nn.functional.interpolate(img, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        col = col[0].permute(1, 2, 0).reshape(-1, 3).clamp(0, 1).numpy()
        conf = prior.conf[i].reshape(-1)
        keep = (conf >= np.quantile(conf, cfg.init_conf_q)) & (prior.depth[i].reshape(-1) > 0)
        xyz.append(pts[keep])
        rgb.append(col[keep])
    xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
    if len(xyz) > cfg.max_init_points:
        pick = np.random.default_rng(cfg.seed).choice(len(xyz), cfg.max_init_points, replace=False)
        xyz, rgb = xyz[pick], rgb[pick]
    return xyz, rgb


def _consistent_init(mv: MultiViewPrior, scene: SceneData, tr, c2w_tr: np.ndarray, K_tr: np.ndarray, cfg):  # noqa: D401
    """The model's depth maps, in COLMAP units, unprojected through the given training cameras: the init
    then agrees with those cameras (whatever their error), as the model's own init agrees with its poses."""
    s0, _, _ = align_cameras_sim3(invert_se3(mv.w2c), invert_se3(scene.w2c[tr]))  # model -> COLMAP scale
    h, w = mv.proc_hw
    K = scale_intrinsics(K_tr, w / scene.width, h / scene.height)
    return points_from_prior(mv, scene.images[tr], cfg, c2w=c2w_tr, K=K, depth_scale=s0)


def build_protocol(scene: SceneData, split: dict, cfg: ExperimentConfig, prior_dir: str | Path | None, device):
    """Return training views, test views (initial poses), init points, depth prior and diagnostics."""
    tr, te = split["train"], split["test"]
    train_names = [scene.names[i] for i in tr]
    H, W = scene.height, scene.width
    diag: dict = {}
    mv: MultiViewPrior | None = None
    if cfg.pose_source not in POSE_SOURCES:
        raise ValueError(f"unknown pose_source {cfg.pose_source!r}; choose from {POSE_SOURCES}")
    if pose_noise_active(cfg) and cfg.pose_source != "colmap":
        raise ValueError("pose noise is only defined on top of COLMAP poses (the controlled-perturbation study)")
    if cfg.init_through not in ("model", "train", "colmap"):
        raise ValueError(f"unknown init_through {cfg.init_through!r}; choose model, train or colmap")
    if cfg.init_through != "model" and resolve_init(cfg) != "prior":
        raise ValueError("init_through needs init=prior")
    if cfg.init_through == "train" and cfg.pose_source != "colmap":
        raise ValueError("init_through=train is for COLMAP poses (with or without injected noise)")
    if cfg.init_through == "colmap" and cfg.pose_source not in MV_MODELS:
        raise ValueError("init_through=colmap is for estimated poses (the reverse case)")
    if cfg.depth_prior not in DEPTH_PRIORS:
        raise ValueError(f"unknown depth_prior {cfg.depth_prior!r}; choose from {DEPTH_PRIORS}")
    init = resolve_init(cfg)
    model = resolve_mv_model(cfg)
    if cfg.pose_source in MV_MODELS or cfg.depth_prior in MULTIVIEW_PRIORS or init == "prior":
        if prior_dir is None:
            raise ValueError("a prior directory is required for estimated poses, a vggt depth prior or init=prior")
        mv = load_mv_prior(mv_prior_path(prior_dir, len(tr), model=model), expected_names=train_names)
        diag["mv_model"] = model

    if cfg.pose_source == "colmap":
        K_tr, w2c_tr = scene.K[tr], scene.w2c[tr]
        K_te, w2c_te = scene.K[te], scene.w2c[te]
        if init == "sfm_all":
            xyz, rgb = scene.points, scene.points_rgb / 255.0
        elif init == "sfm_train":
            mask = scene.points_seen_by(tr, cfg.sfm_min_views)
            xyz, rgb = scene.points[mask], scene.points_rgb[mask] / 255.0
            diag["sfm_points_total"] = int(len(scene.points))
        elif init == "random":
            xyz, rgb = random_points_in_bounds(scene.points, cfg.n_random_points, cfg.seed)
        elif init == "prior":
            # Control for the pose-leakage comparison: the same VGGT (or DA3) point cloud the honest protocol
            # starts from, moved into the COLMAP frame with the Sim(3) between the training cameras.
            xyz, rgb = points_from_prior(mv, scene.images[tr], cfg)
            s, R, t = align_cameras_sim3(invert_se3(mv.w2c), invert_se3(scene.w2c[tr]))
            xyz = s * xyz @ R.T + t
        else:
            raise ValueError(f"init={init!r} is not available with COLMAP poses")
        if pose_noise_active(cfg):
            # Controlled perturbation: the training cameras get errors of a known size and from here on
            # are treated exactly like estimated poses. The test cameras (and the initial points) are
            # mapped into their frame with the same Sim(3) the honest protocol uses, and the test
            # intrinsics are the mean training intrinsics, as for VGGT.
            gt_c2w_tr = invert_se3(scene.w2c[tr])
            pert_c2w, K_tr = perturb_cameras(gt_c2w_tr, K_tr, cfg.pose_noise_rot_deg, cfg.pose_noise_trans,
                                             cfg.pose_noise_focal, seed=1000 + cfg.seed, mode=cfg.pose_noise_mode)
            s, R, t = align_cameras_sim3(gt_c2w_tr, pert_c2w)
            xyz = s * np.asarray(xyz) @ R.T + t
            if cfg.init_through == "train":
                xyz, rgb = _consistent_init(mv, scene, tr, pert_c2w, K_tr, cfg)
            w2c_tr = invert_se3(pert_c2w)
            w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
            K_te = np.tile(K_tr.mean(axis=0), (len(te), 1, 1))
            diag["train_pose_error"] = pose_errors(pert_c2w, gt_c2w_tr)
            gt_focal = float(scene.K[tr][:, [0, 1], [0, 1]].mean())
            diag["focal_rel_error"] = float(np.abs(K_tr[:, [0, 1], [0, 1]].mean(1) - scene.K[tr][:, [0, 1], [0, 1]].mean(1)).mean() / gt_focal)
            diag["pose_noise"] = {"rot_deg": cfg.pose_noise_rot_deg, "trans": cfg.pose_noise_trans, "focal": cfg.pose_noise_focal,
                                  "mode": cfg.pose_noise_mode}
        elif cfg.init_through == "train":
            # zero-noise control of the consistency test: unprojected through the exact cameras
            xyz, rgb = _consistent_init(mv, scene, tr, invert_se3(scene.w2c[tr]), K_tr, cfg)
    elif cfg.pose_source in MV_MODELS:
        h, w = mv.proc_hw
        K_tr = scale_intrinsics(mv.K, W / w, H / h)
        w2c_tr = mv.w2c
        if init == "prior":
            xyz, rgb = points_from_prior(mv, scene.images[tr], cfg)
        elif init == "random":
            ref, _ = points_from_prior(mv, scene.images[tr], cfg)
            xyz, rgb = random_points_in_bounds(ref, cfg.n_random_points, cfg.seed)
        else:
            raise ValueError(f"init={init!r} would leak full-view SfM points into the honest protocol")
        # Map the ground-truth test cameras into the estimated frame (initial guess only).
        gt_c2w_tr, est_c2w_tr = invert_se3(scene.w2c[tr]), invert_se3(w2c_tr)
        s, R, t = align_cameras_sim3(gt_c2w_tr, est_c2w_tr)
        if cfg.init_through == "colmap":
            # reverse case: the model's depth through the exact COLMAP cameras (moved into the model's frame,
            # whose units the depth is already in), so the init agrees with the exact poses, not the model's
            K_ex = scale_intrinsics(scene.K[tr], w / W, h / H)
            xyz, rgb = points_from_prior(mv, scene.images[tr], cfg, c2w=apply_sim3_to_c2w(gt_c2w_tr, s, R, t), K=K_ex)
        w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
        K_te = np.tile(K_tr.mean(axis=0), (len(te), 1, 1))
        diag["train_pose_error"] = pose_errors(est_c2w_tr, gt_c2w_tr)
        gt_focal = float(scene.K[tr][:, [0, 1], [0, 1]].mean())
        diag["focal_rel_error"] = float(abs(K_tr[:, [0, 1], [0, 1]].mean() - gt_focal) / gt_focal)
    else:
        raise ValueError(f"unknown pose_source {cfg.pose_source!r}")
    if len(xyz) < 10:
        raise ValueError(f"only {len(xyz)} initial points; try init=sfm_all or a lower sfm_min_views")
    diag["n_init_points"] = int(len(xyz))
    diag["init"] = init

    train = _to_views(scene.images[tr], K_tr, w2c_tr, train_names, device)
    test = _to_views(scene.images[te], K_te, w2c_te, [scene.names[i] for i in te], device)
    masks = scene.extra.get("masks") or {}
    if masks and all(n in masks for n in test.names):
        test.masks = torch.as_tensor(np.stack([masks[n] for n in test.names]), device=device)
        diag["masked_metrics"] = True

    prior = None
    if cfg.depth_prior == "mono":
        maps = load_mono_prior(prior_dir, train_names)
        prior = DepthPrior("disparity", torch.stack([resize_map(m, H, W) for m in maps]).to(device))
    elif cfg.depth_prior in MULTIVIEW_PRIORS:
        depth = torch.stack([resize_map(d, H, W) for d in mv.depth]).to(device)
        conf = torch.stack([resize_map(c, H, W) for c in mv.conf]).to(device)
        prior = DepthPrior("depth", depth, conf)
        diag["conf_mode_used"] = effective_conf_mode(cfg)
        diag["depth_align_used"] = resolve_depth_align(cfg)
    return train, test, (xyz, rgb), prior, diag


# --------------------------------------------------------------------------- #
# Mid-run checkpoints
# --------------------------------------------------------------------------- #
CHECKPOINT_NAME = "checkpoint.pt"
CHECKPOINT_VERSION = 1

# Fields that do not change what training computes, so a checkpoint stays valid if they differ.
_RESUME_IGNORED = {
    "ckpt_every", "resume", "keep_checkpoint", "device", "backend",
    "test_pose_refine", "pose_refine_steps", "pose_refine_lr", "pose_refine_focal", "with_lpips", "save_renders", "save_gaussians",
    "split_eval",
}


def _training_fields(cfg: ExperimentConfig) -> dict:
    return {k: v for k, v in asdict(cfg).items() if k not in _RESUME_IGNORED}


def _to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    return x


def _to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return x


def save_checkpoint(path: Path, payload: dict) -> None:
    """Write atomically: a session that dies mid-write leaves the previous checkpoint intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, cfg: ExperimentConfig, backend: str) -> dict | None:
    """Return the checkpoint at ``path`` if it exists and matches ``cfg``, else None."""
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path} has checkpoint version {ckpt.get('version')}, expected {CHECKPOINT_VERSION}; "
                         "delete it or pass --no-resume")
    saved = ckpt["config"]
    now = _training_fields(cfg)
    diff = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
    if diff:
        detail = ", ".join(f"{k}: {saved.get(k)!r} -> {now.get(k)!r}" for k in diff)
        raise ValueError(f"{path} was written with different training settings ({detail}). "
                         "Delete it, use another --tag, or pass --no-resume to start over.")
    if ckpt["backend"] != backend:
        raise ValueError(f"{path} was trained with the {ckpt['backend']} backend, this run uses {backend}. "
                         "Delete it or pass --no-resume.")
    return ckpt


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def pose_twist(pose_delta: torch.Tensor, scene_scale: float) -> torch.Tensor:
    """Training-pose correction as an se(3) twist, with the translation in units of the scene size.

    Scaling the translation by the camera extent makes ``lr_pose`` mean the same thing
    for COLMAP scenes (arbitrary units) and VGGT scenes (normalised units).
    """
    return torch.cat([pose_delta[..., :3] * scene_scale, pose_delta[..., 3:]], dim=-1)


def opacity_reset_due(step: int, reset_every: int, refine_stop: int) -> bool:
    """3DGS resets opacities every ``reset_every`` steps while densification is running."""
    return reset_every > 0 and 0 < step < refine_stop and step % reset_every == 0


def train_gaussians(train: Views, init_points, cfg: ExperimentConfig, prior: DepthPrior | None = None, log=print,
                    ckpt_path: str | Path | None = None):
    """Optimise Gaussians on the training views. Returns (params, final train w2c, stats).

    With ``ckpt_path``, a resumable checkpoint (Gaussians, optimiser and densification
    state, train-pose deltas, step and RNG states) is written every ``cfg.ckpt_every``
    steps and after the last step, and training continues from it when it exists.
    """
    from gsplat import DefaultStrategy
    from gsplat.strategy.ops import reset_opa

    device = train.images.device
    backend = pick_backend(cfg.backend, device)
    max_sh = cfg.sh_degree if backend == "gsplat" else 0
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    N, H, W = train.images.shape[:3]

    scene_scale = camera_extent(invert_se3(train.w2c.cpu().numpy())) * 1.1
    xyz, rgb = init_points
    params = init_gaussians(xyz, rgb, sh_degree=max_sh, device=device, seed=cfg.seed)
    optimizers = create_optimizers(params, scene_scale, cfg)
    means_decay = 0.01 ** (1.0 / max(cfg.max_steps, 1))

    pose_delta, pose_opt = None, None
    if cfg.optimize_train_poses:
        pose_delta = torch.zeros(N, 6, device=device, requires_grad=True)
        pose_opt = torch.optim.Adam([pose_delta], lr=cfg.lr_pose)

    refine_stop = int(cfg.max_steps * cfg.refine_stop_frac)
    strategy = DefaultStrategy(
        prune_opa=cfg.prune_opa,
        grow_grad2d=cfg.grow_grad2d,
        refine_start_iter=cfg.refine_start,
        refine_stop_iter=refine_stop,
        refine_every=cfg.refine_every,
        reset_every=cfg.reset_every,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
    start_step, elapsed_before = 0, 0.0
    last = {}
    ckpt = load_checkpoint(ckpt_path, cfg, backend) if (ckpt_path is not None and cfg.resume) else None
    if ckpt is not None:
        # Densification changes the number of Gaussians, so rebuild params and optimisers at the saved size.
        params = torch.nn.ParameterDict(
            {k: torch.nn.Parameter(v.to(device)) for k, v in ckpt["params"].items()}
        )
        optimizers = create_optimizers(params, scene_scale, cfg)
        for name, opt in optimizers.items():
            opt.load_state_dict(ckpt["optimizers"][name])
        if pose_delta is not None:
            with torch.no_grad():
                pose_delta.copy_(ckpt["pose_delta"].to(device))
            pose_opt.load_state_dict(ckpt["pose_opt"])
        state = _to_device(ckpt["strategy_state"], device)
        rng.bit_generator.state = ckpt["numpy_rng"]
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device)
        start_step, elapsed_before, last = ckpt["step"], ckpt["train_seconds"], ckpt["last"]
        if log:
            log(f"resuming from {ckpt_path} at step {start_step}/{cfg.max_steps} "
                f"({params['means'].shape[0]} gaussians)")
        del ckpt

    def checkpoint(next_step: int) -> None:
        save_checkpoint(ckpt_path, {
            "version": CHECKPOINT_VERSION,
            "step": next_step,
            "config": _training_fields(cfg),
            "backend": backend,
            "params": {k: v.detach().cpu() for k, v in params.items()},
            "optimizers": {k: _to_cpu(opt.state_dict()) for k, opt in optimizers.items()},
            "pose_delta": None if pose_delta is None else pose_delta.detach().cpu(),
            "pose_opt": None if pose_opt is None else _to_cpu(pose_opt.state_dict()),
            "strategy_state": _to_cpu(state),
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "train_seconds": elapsed_before + time.time() - t0,
            "last": last,
        })

    weights = None
    if prior is not None and prior.kind == "depth":
        weights = torch.stack(
            [confidence_weights(None if prior.conf is None else prior.conf[i], prior.depth[i],
                                effective_conf_mode(cfg), cfg.conf_lo_q, cfg.conf_hi_q) for i in range(N)]
        )
    align = resolve_depth_align(cfg)

    n_resets = 0
    t0 = time.time()
    for step in range(start_step, cfg.max_steps):
        i = int(rng.integers(N))
        w2c = train.w2c[i]
        if pose_delta is not None:
            w2c = se3_exp(pose_twist(pose_delta[i], scene_scale)) @ w2c
        sh_deg = min(step // max(cfg.sh_degree_interval, 1), max_sh)
        rgb_r, depth_r, alpha_r, info = render(params, w2c[None], train.K[i][None], W, H, sh_degree=sh_deg,
                                               backend=backend)
        strategy.step_pre_backward(params, optimizers, state, step, info)

        loss_rgb = photometric_loss(rgb_r, train.images[i][None], cfg.lambda_dssim)
        loss = loss_rgb
        loss_d = None
        if prior is not None and cfg.lambda_depth > 0 and step >= cfg.depth_start_step:
            covered = (alpha_r[0].detach() > cfg.depth_min_alpha).to(depth_r.dtype)
            if prior.kind == "disparity":
                loss_d = pearson_depth_loss(depth_r[0], prior.depth[i], mask=covered)
            else:
                loss_d = confidence_depth_loss(depth_r[0], prior.depth[i], weights[i] * covered, align)
            loss = loss + cfg.lambda_depth * loss_d
        loss.backward()

        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if pose_opt is not None:
            if pose_delta.grad is not None:
                pose_delta.grad[0] = 0.0  # the first training camera stays fixed and anchors the frame
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
        for group in optimizers["means"].param_groups:
            group["lr"] *= means_decay
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if opacity_reset_due(step, cfg.reset_every, refine_stop):
            # gsplat 1.5.3 (the current PyPI release) writes this test as
            # ``step % reset_every == 0 & step > 0``, which Python parses as a chained
            # comparison that is always False, so its DefaultStrategy never resets
            # opacities. Do it here. reset_opa only clamps opacities to a ceiling and
            # zeroes their Adam moments, so a fixed gsplat resetting too is harmless.
            reset_opa(params, optimizers, state, value=cfg.prune_opa * 2.0)
            n_resets += 1
            if log:
                log(f"step {step:6d}  opacity reset ({params['means'].shape[0]} gaussians)")

        last = {"loss_rgb": loss_rgb.item(), "loss_depth": None if loss_d is None else loss_d.item()}
        if log and (step % max(cfg.max_steps // 10, 1) == 0 or step == cfg.max_steps - 1):
            log(f"step {step:6d}  rgb {last['loss_rgb']:.4f}  depth {last['loss_depth']}  "
                f"gaussians {params['means'].shape[0]}")
        if ckpt_path is not None and (
            step == cfg.max_steps - 1 or (cfg.ckpt_every > 0 and (step + 1) % cfg.ckpt_every == 0)
        ):
            checkpoint(step + 1)

    w2c_final = train.w2c
    if pose_delta is not None:
        with torch.no_grad():
            w2c_final = se3_exp(pose_twist(pose_delta, scene_scale)) @ train.w2c
    stats = {
        "train_seconds": elapsed_before + time.time() - t0,
        "resumed_from_step": start_step,
        "n_gaussians": int(params["means"].shape[0]),
        "opacity_resets": n_resets,  # in this process (a resumed run counts only its own)
        "scene_scale": scene_scale,
        "backend": backend,
        "sh_degree_used": max_sh,
        **{f"final_{k}": v for k, v in last.items()},
    }
    return params, w2c_final, stats


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _mean(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.mean(vals)) if vals else None


SPLIT_KEYS = tuple(f"{m}_split_{k}" for k in ("heldout", "seen", "none") for m in ("psnr", "ssim", "lpips"))


def split_image_audit(frozen, test: Views, i: int, w2c_full, K, cfg: ExperimentConfig, sh_deg: int, backend: str) -> dict:
    """Does test-pose refinement overfit the test image? Refine on one half, score the other.

    The image is split into left and right halves. For each half B: the camera is refined (from the
    same initial placement, same steps) using only the other half A, then half B is scored
    ("heldout"). Two references on the same half B: the camera refined on the whole image, as in the
    standard protocol ("seen"), and the unrefined camera ("none"). Each number is the mean over the
    two halves. If heldout is close to seen, refining on the test image does not inflate the score;
    if heldout falls towards none, the standard refinement fits the test image itself.
    Halves rather than a checkerboard: neighbouring pixels are correlated, so an interleaved mask
    would leak the scored pixels into the fit. DTU object masks are applied when present.
    """
    from .metrics import image_metrics

    H, W = test.images.shape[1:3]
    target = test.images[i]
    left = torch.zeros(H, W, dtype=torch.bool, device=target.device)
    left[:, : W // 2] = True
    obj = test.masks[i] if test.masks is not None else None
    scores = {k: [] for k in ("heldout", "seen", "none")}
    for fit_mask in (left, ~left):
        score_cols = slice(W // 2, W) if fit_mask is left else slice(0, W // 2)
        w2c_half, _ = refine_camera_pose(
            frozen, test.w2c[i], test.K[i], target, steps=cfg.pose_refine_steps, lr=cfg.pose_refine_lr,
            sh_degree=sh_deg, backend=backend, lambda_dssim=cfg.lambda_dssim,
            pixel_mask=fit_mask if obj is None else fit_mask & obj)
        for key, (pose, Kc) in (("heldout", (w2c_half, test.K[i])), ("seen", (w2c_full, K)), ("none", (test.w2c[i], test.K[i]))):
            with torch.no_grad():
                rgb, _, _, _ = render(frozen, pose[None], Kc[None], W, H, sh_degree=sh_deg, backend=backend)
            pred, gt = rgb[0][:, score_cols], target[:, score_cols]
            if obj is not None:
                m = obj[:, score_cols][..., None].float()
                pred, gt = pred * m, gt * m
            scores[key].append(image_metrics(pred, gt, with_lpips=cfg.with_lpips))
    out = {}
    for key, vals in scores.items():
        for m in ("psnr", "ssim", "lpips"):
            v = [x[m] for x in vals if x[m] is not None]
            out[f"{m}_split_{key}"] = float(np.mean(v)) if v else None
    return out


def evaluate(params, test: Views, cfg: ExperimentConfig, refine: bool, out_dir: Path | None = None) -> dict:
    """Render the test views and score them, optionally after photometric pose refinement."""
    device = test.images.device
    backend = pick_backend(cfg.backend, device)
    sh_deg = cfg.sh_degree if backend == "gsplat" else 0
    H, W = test.images.shape[1:3]
    frozen = {k: v.detach() for k, v in params.items()}
    per_image = []
    for i, name in enumerate(test.names):
        w2c, K = test.w2c[i], test.K[i]
        row = {"name": name}
        if refine:
            with torch.no_grad():
                rgb0, _, _, _ = render(frozen, w2c[None], test.K[i][None], W, H, sh_degree=sh_deg, backend=backend)
            row["psnr_before_refine"] = image_metrics(rgb0[0], test.images[i], with_lpips=False)["psnr"]
            w2c, info = refine_camera_pose(
                frozen, w2c, K, test.images[i], steps=cfg.pose_refine_steps, lr=cfg.pose_refine_lr,
                sh_degree=sh_deg, backend=backend, lambda_dssim=cfg.lambda_dssim, refine_focal=cfg.pose_refine_focal,
            )
            K = info.pop("K", K)
            row.update(info)
            if cfg.split_eval:
                row.update(split_image_audit(frozen, test, i, w2c, K, cfg, sh_deg, backend))
        with torch.no_grad():
            rgb, depth, _, _ = render(frozen, w2c[None], K[None], W, H, sh_degree=sh_deg, backend=backend)
        if test.masks is not None:
            # DTU protocol: object pixels only (background black in both); full-image scores kept too
            m = test.masks[i][..., None].float()
            row.update(image_metrics(rgb[0] * m, test.images[i] * m, with_lpips=cfg.with_lpips))
            row.update({f"{k}_full": v for k, v in image_metrics(rgb[0], test.images[i], with_lpips=False).items()
                        if v is not None})
            if "psnr_before_refine" in row:
                with torch.no_grad():
                    rgb0, _, _, _ = render(frozen, test.w2c[i][None], test.K[i][None], W, H, sh_degree=sh_deg,
                                           backend=backend)
                row["psnr_before_refine_full"] = row["psnr_before_refine"]
                row["psnr_before_refine"] = image_metrics(rgb0[0] * m, test.images[i] * m, with_lpips=False)["psnr"]
        else:
            row.update(image_metrics(rgb[0], test.images[i], with_lpips=cfg.with_lpips))
        per_image.append(row)
        if out_dir is not None and cfg.save_renders:
            _save_png(out_dir / "renders" / f"{Path(name).stem}.png", rgb[0])
            np.save(out_dir / "renders" / f"{Path(name).stem}_depth.npy", depth[0].cpu().numpy().astype(np.float32))
    keys = ("psnr", "ssim", "lpips", "psnr_before_refine", "focal_scale", "psnr_full", "ssim_full", "psnr_before_refine_full",
            *SPLIT_KEYS)
    summary = {k: _mean([r.get(k) for r in per_image]) for k in keys}
    summary = {k: v for k, v in summary.items() if v is not None or not k.endswith("_full")}
    summary = {k: v for k, v in summary.items() if v is not None or k != "focal_scale"}
    return {"mean": summary, "per_image": per_image, "pose_refined": refine}


def _save_png(path: Path, img: torch.Tensor) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(path)


def resolve_test_refine(cfg: ExperimentConfig) -> bool:
    """Refine test poses for every pose source by default, so both protocols are scored the same way.

    The score before refinement is stored too (``psnr_before_refine``); for COLMAP poses
    that is the usual number in the literature.
    """
    if cfg.test_pose_refine == "auto":
        return True
    return cfg.test_pose_refine == "on"


def save_geometry_points(params, scene: SceneData, split: dict, train: Views, w2c_final, cfg: ExperimentConfig,
                         out: Path, name: str = "geometry_points.npy") -> dict:
    """Back-project the trained scene from every camera into DTU's mm frame (see fewview3d/dtu.py).

    Every scene camera is placed in the run's frame with the Sim(3) between the reference training
    cameras and the run's (possibly refined) training cameras, the same placement as the test cameras.
    The Chamfer distance is computed later on the CPU by scripts/dtu_geometry.py.
    """
    from .dtu import gaussian_surface_points

    tr = split["train"]
    w2c_est = (w2c_final if cfg.optimize_train_poses and w2c_final is not None else train.w2c).detach().cpu().numpy()
    est_c2w, ref_c2w = invert_se3(w2c_est.astype(np.float64)), invert_se3(scene.w2c[tr])
    s, R, t = align_cameras_sim3(ref_c2w, est_c2w)
    w2c_all = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c), s, R, t))
    backend = pick_backend(cfg.backend, params["means"].device)
    frozen = {k: v.detach() for k, v in params.items()}
    pts = gaussian_surface_points(frozen, scene, w2c_all, (1.0 / s, R.T, -R.T @ t / s),
                                  cfg.sh_degree if backend == "gsplat" else 0, backend, seed=cfg.seed)
    np.save(out / name, pts)
    return {"file": name, "n_points": int(len(pts)), "sim3_scale": float(s)}


def run_experiment(
    scene: SceneData,
    split: dict,
    cfg: ExperimentConfig,
    out_dir: str | Path | None = None,
    prior_dir: str | Path | None = None,
    log=print,
) -> dict:
    """Train and evaluate one configuration. Writes ``results.json`` into ``out_dir`` if given."""
    device = _device(cfg)
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    train, test, init_points, prior, diag = build_protocol(scene, split, cfg, prior_dir, device)
    ckpt_path = out / CHECKPOINT_NAME if (out is not None and cfg.ckpt_every > 0) else None
    params, w2c_final, stats = train_gaussians(train, init_points, cfg, prior, log, ckpt_path=ckpt_path)

    if cfg.optimize_train_poses:
        # The scene followed the refined training cameras, so re-anchor the test cameras on them
        # (for either pose source: refined COLMAP cameras drift away from the COLMAP test cameras too).
        tr, te = split["train"], split["test"]
        est_c2w = invert_se3(w2c_final.cpu().numpy())
        gt_c2w = invert_se3(scene.w2c[tr])
        s, R, t = align_cameras_sim3(gt_c2w, est_c2w)
        w2c_te = invert_se3(apply_sim3_to_c2w(invert_se3(scene.w2c[te]), s, R, t))
        test.w2c = torch.as_tensor(w2c_te, dtype=torch.float32, device=device)
        diag["train_pose_error_after_opt"] = pose_errors(est_c2w, gt_c2w)

    metrics = evaluate(params, test, cfg, resolve_test_refine(cfg), out)
    if out is not None and scene.extra.get("dataset") == "dtu":
        diag["geometry_points"] = save_geometry_points(params, scene, split, train, w2c_final, cfg, out)
    result = {
        "scene": scene.name,
        "run": cfg.run_name(),
        "config": asdict(cfg),
        "train_views": train.names,
        "test_views": test.names,
        "resolution": [scene.width, scene.height],
        "diagnostics": diag,
        "stats": stats,
        "metrics": metrics["mean"],
        "pose_refined": metrics["pose_refined"],
        "per_image": metrics["per_image"],
        # The test cameras before test-pose refinement, so scripts/reeval_saved.py can re-score
        # a saved run (gaussians.pt) without rebuilding the protocol.
        "test_cameras": {"w2c": test.w2c.cpu().tolist(), "K": test.K.cpu().tolist()},
    }
    if out is not None:
        (out / "results.json").write_text(json.dumps(result, indent=2))
        if cfg.save_gaussians:
            torch.save({k: v.detach().cpu() for k, v in params.items()}, out / "gaussians.pt")
        if ckpt_path is not None and not cfg.keep_checkpoint:
            ckpt_path.unlink(missing_ok=True)
    if log:
        log(f"[{scene.name}] {cfg.run_name()}: {result['metrics']}")
    return result
