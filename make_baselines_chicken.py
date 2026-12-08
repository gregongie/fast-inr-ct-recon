#!/usr/bin/env python
"""Classical FBP, CGLS (and optionally TV) baselines for the chicken-bone scan.

Chicken-bone counterpart of ``make_baselines.py``: the projections are loaded
and preprocessed by ``prepare_chicken_data.py`` (center-of-rotation shift,
2 x 2 averaging, background normalization) and the reconstruction geometry is
the one used by ``inr_ct.py`` on the packed archive. The reconstruction
algorithms themselves are shared with ``make_baselines.py``:

* FBP  : ``leapct.FBP`` with a ramp filter
* CGLS : ``leapct.LS`` with an SQS preconditioner and a nonnegativity
  constraint, 100 iterations
* TV   : constrained total variation (``--tv``); at this volume size
  (0.86 gigavoxels) the TV solver needs far more GPU memory than for the
  walnut

Usage
-----
    python make_baselines_chicken.py \
        --data_dir /path/to/20220811_chicken_bone_dose_100 \
        --out_dir  baselines_chicken --undersampling_factor 12 \
        --z_cut 240 --z_cut_top 37 --r_margin 0

Outputs (in ``--out_dir``):
    fbp_full.npy          full-view FBP
    cgls_full.npy         full-view CGLS   (ground truth for prepare_chicken_data.py)
    fbp_sparse.npy        undersampled FBP
    cgls_sparse.npy       undersampled CGLS
    tv_sparse.npy, tv_metrics.npz          (with --tv)
    baseline_metrics.json masked and full MSE against the ground truth
"""

import os
import time
import json
import argparse

import numpy as np
import torch

from leapctype import tomographicModels

from inr_ct import build_fov_mask, build_measurement_mask
from make_baselines import reconstruct_tv, score, CGLS_ITERS, TV_ITERS, TV_SIGMA, TV_NU, TV_C
from prepare_chicken_data import load_projections, set_geometry


def fbp_cgls(leapct, g):
    """FBP and CGLS reconstructions of ``g`` (geometry already set)."""
    fbp = leapct.allocate_volume()
    t0 = time.time()
    leapct.FBP(g, fbp)
    t_fbp = time.time() - t0
    print(f"  FBP  time: {t_fbp:.1f} s", flush=True)

    cgls = leapct.allocate_volume()
    t0 = time.time()
    leapct.LS(g, cgls, CGLS_ITERS, preconditioner="SQS", nonnegativityConstraint=True)
    t_cgls = time.time() - t0
    print(f"  CGLS time: {t_cgls:.1f} s", flush=True)
    return np.asarray(fbp).copy(), np.asarray(cgls).copy(), t_fbp, t_cgls


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="folder with the *_.txt parameter file and the projection tifs")
    parser.add_argument("--out_dir", default="baselines_chicken")
    parser.add_argument("--undersampling_factor", type=int, default=12,
                        help="keep every k-th projection (12 -> 30 views)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip_full", action="store_true",
                        help="skip the full-view baselines (compute only sparse)")
    parser.add_argument("--gt_path", default=None,
                        help="ground-truth volume (.npy) for the MSE and the TV constraint; "
                             "default: the full-view CGLS of this run")
    parser.add_argument("--tv", action="store_true",
                        help="also compute the sparse-view TV baseline")
    parser.add_argument("--tv_iters", type=int, default=TV_ITERS)
    parser.add_argument("--tv_sigma", type=float, default=TV_SIGMA)
    parser.add_argument("--tv_nu", type=float, default=TV_NU)
    parser.add_argument("--tv_c", type=float, default=TV_C)
    parser.add_argument("--tv_eval_every", type=int, default=10)
    parser.add_argument("--z_cut", type=int, default=50,
                        help="axial slices dropped from each end for masked metrics")
    parser.add_argument("--z_cut_top", type=int, default=None,
                        help="axial slices dropped from the top end (default: --z_cut)")
    parser.add_argument("--r_margin", type=int, default=20,
                        help="in-plane radius reduction for masked metrics")
    args = parser.parse_args()

    leapct = tomographicModels()
    leapct.set_gpus([args.gpu])
    device = torch.device(f"cuda:{args.gpu}")
    os.makedirs(args.out_dir, exist_ok=True)

    g_full, angles_full, acq = load_projections(args.data_dir)
    print(f"full-view projections: {g_full.shape}", flush=True)

    cgls_full = None
    if not args.skip_full:
        print("full-view reconstruction (before undersampling)...", flush=True)
        set_geometry(leapct, acq, angles_full)
        fbp_full, cgls_full, _, _ = fbp_cgls(leapct, g_full)
        np.save(os.path.join(args.out_dir, "fbp_full.npy"), fbp_full)
        np.save(os.path.join(args.out_dir, "cgls_full.npy"), cgls_full)

    keep = list(range(0, g_full.shape[0], args.undersampling_factor))
    g_sparse = np.ascontiguousarray(g_full[keep])
    angles_sparse = np.ascontiguousarray(angles_full[keep])
    num_views = len(keep)
    del g_full

    print(f"undersampled reconstruction ({num_views} views)...", flush=True)
    dims = set_geometry(leapct, acq, angles_sparse)
    fbp_sparse, cgls_sparse, t_fbp, t_cgls = fbp_cgls(leapct, g_sparse)
    np.save(os.path.join(args.out_dir, "fbp_sparse.npy"), fbp_sparse)
    np.save(os.path.join(args.out_dir, "cgls_sparse.npy"), cgls_sparse)

    # ---- reference volume and the masked-metric mask (identical to inr_ct.py) ----
    if args.gt_path is not None:
        x_ref = np.load(args.gt_path).astype(np.float32)
    elif cgls_full is not None:
        x_ref = cgls_full
    else:
        x_ref = np.load(os.path.join(args.out_dir, "cgls_full.npy")).astype(np.float32)
    if tuple(x_ref.shape) != dims:
        raise ValueError(f"reference shape {x_ref.shape} does not match volume {dims}")
    _, fov_slice = build_fov_mask(leapct, dims, device)
    mse_mask = build_measurement_mask(fov_slice, dims, args.z_cut, args.r_margin, args.z_cut_top)
    # the MSE is computed on the CPU: at this volume size the comparison does not fit on a 24 GB GPU
    cpu = torch.device("cpu")
    x_ref_t = torch.from_numpy(np.ascontiguousarray(x_ref))

    metrics = {
        "fbp_sparse": dict(score(fbp_sparse, x_ref_t, mse_mask, cpu), time_s=t_fbp),
        "cgls_sparse": dict(score(cgls_sparse, x_ref_t, mse_mask, cpu), time_s=t_cgls),
    }

    if args.tv:
        del fbp_sparse, cgls_sparse
        print(f"TV reconstruction ({num_views} views, {args.tv_iters} iterations)...", flush=True)
        tv_sparse, rec = reconstruct_tv(
            leapct, g_sparse, x_ref, mse_mask, device,
            sigma=args.tv_sigma, nu=args.tv_nu, c=args.tv_c, iters=args.tv_iters,
            eval_every=args.tv_eval_every)
        np.save(os.path.join(args.out_dir, "tv_sparse.npy"), tv_sparse)
        np.savez(os.path.join(args.out_dir, "tv_metrics.npz"), **rec)
        metrics["tv_sparse"] = dict(score(tv_sparse, x_ref_t, mse_mask, cpu),
                                    time_s=float(rec["times"][-1]))

    for name, m in metrics.items():
        print(f"  {name:12s} masked MSE {m['image_mse_masked']:.4e}  "
              f"full MSE {m['image_mse']:.4e}  time {m['time_s']:.1f} s", flush=True)
    with open(os.path.join(args.out_dir, "baseline_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"saved baselines to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
