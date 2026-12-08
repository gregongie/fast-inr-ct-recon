#!/usr/bin/env python
"""Compute classical FBP, CGLS and TV baselines for the Walnut cone-beam CT scan.

Same as ``make_baselines.py`` except for the TV solver in ``reconstruct_tv``,
which now solves the problem stated in the paper,

    min_x 0.5*||Px - y||^2  subject to  TV(x) <= gamma,

with the diagonally preconditioned primal-dual algorithm of Pock and Chambolle
(2011), as used for constrained TV by Sidky et al. (2012). Two changes:

* The q update used ``r.add(u_r)`` and ``z.add(u_z)``, which return new tensors
  that were discarded, so the dual variables never entered the primal update.
  They are now in place (``add_``).
* The dual update of the data term is the prox of the conjugate of
  0.5*||a - y||^2: u_r <- (u_r + sigma*Omega*(Px - y)) / (1 + sigma*Omega).
  Without the division by 1 + sigma*Omega, the data term would act as the
  constraint Px = y instead of a least-squares term.

sigma and nu change only the convergence speed, not the solution; c sets the
TV bound and therefore the solution.

Two families of baselines are produced:

* Before undersampling (full 1200-view scan): the reference reconstructions,
  including the ground-truth CGLS volume used to score the INR methods.
* After undersampling (the sparse subset used for reconstruction): the
  classical baselines that the INR methods are compared against.

All use the same operators as the reconstruction experiments:

* FBP  : ``leapct.FBP`` with a ramp filter
* CGLS : ``leapct.LS`` with an SQS preconditioner and a nonnegativity
  constraint, 100 iterations
* TV   : (sparse only, ``--tv``) constrained total variation,
         min ||Px - y||^2 s.t. TV(x) <= gamma with gamma = c * TV(x_ref),
         solved with a diagonally preconditioned primal-dual
         (Chambolle-Pock) iteration

Run this once to generate the baselines; it is independent of the INR training
in ``inr_ct.py``.

Usage
-----
    python make_baselines_tvfix.py \
        --data_dir /path/to/Walnut1/Projections/tubeV2 \
        --out_dir  baselines_tvfix \
        --undersampling_factor 10 --tv \
        --skip_full --gt_path baselines/cgls_full.npy

Outputs (in ``--out_dir``):
    fbp_full.npy          full-view FBP
    cgls_full.npy         full-view CGLS   (ground truth)
    fbp_sparse.npy        undersampled FBP
    cgls_sparse.npy       undersampled CGLS
    tv_sparse.npy         undersampled TV            (with --tv)
    tv_metrics.npz        TV cost / MSE vs. iteration and time (with --tv)
    baseline_metrics.json masked and full MSE against the ground truth
                          (the same mask as the INR metrics: --z_cut, --r_margin)
"""

import os
import time
import json
import argparse

import numpy as np
import imageio.v2 as imageio
import torch

from leapctype import tomographicModels

from inr_ct import build_fov_mask, build_measurement_mask, masked_mse


# --- fixed acquisition constants for the Walnut1 tubeV2 scan --------------------
NUM_ANGLES_FULL = 1200
NUM_ROWS = 972
NUM_COLS = 768
PIXEL_SIZE = 0.149600
SOD = 66.010880
SDD = 199.011551
FOV_DIAMETER = 0.049620 * NUM_COLS
RAMP_FILTER = 10
SCALE_FACTOR = 1.536
CGLS_ITERS = 100

# --- TV baseline defaults ----------------------------------------------------------
TV_ITERS = 5000
TV_SIGMA = 0.001     # primal-dual step-size balance
TV_NU = 5.0          # operator balancing parameter (larger = tighter TV constraint)
TV_C = 0.6           # gamma = TV_C * TV(reference volume)
TV_NORMK2 = 12.0     # squared operator norm of the 3D finite-difference operator


def load_flatfielded_projections(leapct, data_dir):
    """Load, flat-field, and orient the full-view projection stack."""
    dark = np.asarray(imageio.imread(os.path.join(data_dir, "di000000.tif")))
    flat = 0.5 * (
        np.asarray(imageio.imread(os.path.join(data_dir, "io000000.tif")))
        + np.asarray(imageio.imread(os.path.join(data_dir, "io000001.tif")))
    )
    g = leapct.load_projections(os.path.join(data_dir, "scan.tif"))
    g = (g - dark) / (flat - dark)
    g = -np.log(g)
    g = np.transpose(g, (0, 2, 1))
    g = np.flip(g, axis=1)
    g = np.ascontiguousarray(g, dtype=np.float32)
    g = g[:-1]                              # drop the duplicated last projection
    return g


def set_geometry(leapct, num_angles, angles):
    """Configure the cone-beam projector and reconstruction volume."""
    leapct.set_conebeam(
        num_angles, NUM_ROWS, NUM_COLS, PIXEL_SIZE, PIXEL_SIZE,
        NUM_ROWS / 2, NUM_COLS / 2, angles, SOD, SDD,
    )
    leapct.set_default_volume(SCALE_FACTOR)
    leapct.set_diameterFOV(FOV_DIAMETER)
    leapct.set_rampFilter(RAMP_FILTER)


def reconstruct(leapct, g, num_angles, angles):
    """Return (FBP, CGLS) reconstructions and their run times for the given projections."""
    set_geometry(leapct, num_angles, angles)

    fbp = leapct.allocate_volume()
    t0 = time.time()
    leapct.FBP(g, fbp)
    t_fbp = time.time() - t0
    print(f"  FBP  time: {t_fbp:.1f} s", flush=True)

    cgls = leapct.allocate_volume()
    t0 = time.time()
    leapct.LS(g, cgls, CGLS_ITERS, preconditioner="SQS",
              nonnegativityConstraint=True)
    t_cgls = time.time() - t0
    print(f"  CGLS time: {t_cgls:.1f} s", flush=True)

    return np.asarray(fbp).copy(), np.asarray(cgls).copy(), t_fbp, t_cgls


# ==============================================================================
# TV baseline
# ==============================================================================
def K(leapct, x, z, scale=1.0):
    """In place: z <- z + scale * K(x), forward finite differences along each axis.

    x: [nz, ny, nx] volume (masked to the field of view in place)
    z: [3, nz, ny, nx] difference array
    """
    leapct.windowFOV(x)  # mask voxels outside the field of view
    z[0].add_(scale * (torch.roll(x, -1, 0) - x))
    z[1].add_(scale * (torch.roll(x, -1, 1) - x))
    z[2].add_(scale * (torch.roll(x, -1, 2) - x))


def Kt(leapct, x, z, scale=1.0):
    """In place: x <- x + scale * Kt(z), negative divergence via backward differences."""
    x.add_(scale * (torch.roll(z[0], 1, 0) - z[0]))
    x.add_(scale * (torch.roll(z[1], 1, 1) - z[1]))
    x.add_(scale * (torch.roll(z[2], 1, 2) - z[2]))
    leapct.windowFOV(x)


def shrink(q, mu, tol=1e-4, max_iter=100):
    """In place projection of q onto the L2,1 ball of radius mu (shrinkage with a
    bisection search for the threshold)."""
    norm_q = torch.norm(q, dim=0)
    if norm_q.sum() <= mu:
        return

    # binary search for lambda
    low, high = 0.0, norm_q.max().item()
    for _ in range(max_iter):
        lam = (low + high) / 2
        shrink_factor = torch.clamp(norm_q - lam, min=0.0)
        if shrink_factor.sum() > mu:
            low = lam
        else:
            high = lam
        if high - low < tol:
            break

    scale = torch.clamp(1 - lam / (norm_q), min=0.0)
    q.mul_(scale)


def reconstruct_tv(leapct, g, x_ref, mse_mask, device, sigma, nu, c, iters,
                   eval_every=10, print_every=50):
    """Constrained-TV reconstruction of the projections ``g``.

    Solves min ||Px - y||^2 subject to TV(x) <= gamma, gamma = c * TV(x_ref),
    with a diagonally preconditioned primal-dual iteration (Omega / Theta are
    the row / column sum preconditioners of the stacked operator [P; nu K]).
    Each iteration updates the duals u_r (data, prox of the conjugate of
    0.5*||a - y||^2) and u_z (projection onto the TV ball), then takes the primal
    step x <- x - Theta/sigma * [P; nu K]^T (2*u_new - u_old).
    The geometry must already be set (``set_geometry``). Returns the volume
    (CPU numpy) and a dict of per-evaluation metrics; the clock is paused
    during metric evaluation, as in ``inr_ct.py``.
    """
    y = torch.from_numpy(np.ascontiguousarray(g)).to(device)
    x_ref_t = torch.from_numpy(np.ascontiguousarray(x_ref, dtype=np.float32)).to(device)
    mask_t = mse_mask.to(device)

    # weighting array Omega = 1 / |P(1)| (zero where no ray passes)
    x = leapct.allocateVolume_gpu()
    x = torch.ones_like(x)
    Omega = leapct.allocateProjections_gpu()
    leapct.project(Omega, x)
    Omega.abs_()
    Omega.reciprocal_()
    Omega.masked_fill_(torch.isinf(Omega), 0.0)

    # weighting array Theta = 1 / (Pt(1) + normK2 * nu^2)
    Theta = leapct.allocateVolume_gpu()
    leapct.backproject(torch.ones_like(Omega), Theta)
    Theta.add_(TV_NORMK2 * (nu ** 2))
    Theta.reciprocal_()

    # Data term F1(a) = 0.5*||a - y||^2. With the dual step sigma*Omega, its dual
    # update (prox of the conjugate F1*) is
    #   u_r <- (u_r + sigma*Omega*(Px - y)) / (1 + sigma*Omega),
    # i.e. u_r <- u_r + W_r*(Px - y - u_r) with W_r = sigma*Omega / (1 + sigma*Omega).
    # W_r is computed in place in the Omega buffer.
    W_r = Omega.mul_(sigma)
    W_r.div_(W_r + 1.0)
    del Omega

    # TV constraint from the reference volume
    z = torch.zeros((3, *x.shape), dtype=x.dtype, device=x.device)
    x_tmp = x_ref_t.clone()
    K(leapct, x_tmp, z)
    gamma0 = torch.norm(z, dim=0).sum().item()
    gamma = c * gamma0
    del x_tmp
    print(f"  TV constraint value: {gamma:.4f}  (c={c}, TV(ref)={gamma0:.4f})", flush=True)

    # primal variable
    x.zero_()
    # split variables
    r = leapct.allocateProjections_gpu()
    q = torch.zeros_like(x)
    z.zero_()
    # dual variables
    u_r = torch.zeros_like(y)
    u_z = torch.zeros_like(z)

    rec = {k: [] for k in ("iters", "times", "cost", "tv", "image_mse", "image_mse_masked")}

    def record(it, elapsed, cost, tvx):
        rec["iters"].append(it)
        rec["times"].append(elapsed)
        rec["cost"].append(cost)
        rec["tv"].append(tvx)
        rec["image_mse"].append(torch.mean((x - x_ref_t) ** 2).item())
        rec["image_mse_masked"].append(masked_mse(x, x_ref_t, mask_t))

    elapsed = 0.0
    cost = tvx = float("nan")
    for k in range(iters):
        torch.cuda.synchronize(device)
        t0 = time.time()

        # r: increment of the data dual variable u_r
        leapct.project(r, x)                 # r <- Px
        r.sub_(y)                            # r <- Px - y
        cost = (r ** 2).sum().item()         # least-squares cost
        r.sub_(u_r)                          # r <- Px - y - u_r
        r.mul_(W_r)                          # r <- W_r*(Px - y - u_r)

        # z: increment of the TV dual variable u_z
        z.zero_()
        K(leapct, x, z, scale=1.0)           # z <- K(x)
        tvx = torch.norm(z, dim=0).sum().item()   # TV norm of the iterate
        z.mul_(nu)                           # z <- nu*K(x)
        z.add_(u_z, alpha=1.0 / sigma)       # z <- nu*K(x) + u_z/sigma
        shrink(z, gamma * nu)                # projection onto the TV ball
        z.mul_(-1.0)
        K(leapct, x, z, scale=nu)            # z <- nu*K(x) - z
        z.mul_(sigma)                        # z <- sigma*(nu*K(x) - z)

        # dual variable updates
        u_r.add_(r)                          # u_r <- (u_r + sigma*Omega*(Px-y)) / (1 + sigma*Omega)
        u_z.add_(z)                          # u_z <- u_z + sigma*(nu*K(x) - z)

        # q update: adjoints of the extrapolated duals, increment + new dual
        # = 2*u_new - u_old (in place; make_baselines.py had r.add / z.add, no-ops)
        q.zero_()
        r.add_(u_r)                          # r <- r + u_r
        leapct.backproject(r, q)             # q <- Pt(r + u_r)
        z.add_(u_z)                          # z <- z + u_z
        Kt(leapct, q, z, scale=nu)           # q <- Pt(r + u_r) + nu*Kt(z + u_z)
        q.mul_(Theta)
        q.mul_(1.0 / sigma)                  # q <- Theta*q/sigma

        # x update
        x.sub_(q)

        torch.cuda.synchronize(device)
        elapsed += time.time() - t0

        if (k + 1) % eval_every == 0 or k == iters - 1:
            record(k + 1, elapsed, cost, tvx)
        if (k + 1) % print_every == 0 or k == iters - 1:
            print(f"  TV iter {k + 1:5d}  t {elapsed:7.1f}s  cost {cost:.4e}  "
                  f"TV {tvx:.4e}  gamma {gamma:.4e}  "
                  f"image_mse_masked {rec['image_mse_masked'][-1] if rec['image_mse_masked'] else float('nan'):.4e}", flush=True)

    rec = {k: np.asarray(v) for k, v in rec.items()}
    rec.update(gamma=np.array(gamma), sigma=np.array(sigma), nu=np.array(nu), c=np.array(c))
    return x.cpu().numpy(), rec


def score(vol, x_ref_t, mse_mask, device):
    """Masked and full-volume MSE of a numpy volume against the reference."""
    v = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32)).to(device)
    full = torch.mean((v - x_ref_t) ** 2).item()
    masked = masked_mse(v, x_ref_t, mse_mask.to(device))
    del v
    return {"image_mse_masked": masked, "image_mse": full}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="folder with scan.tif and the flat/dark fields")
    parser.add_argument("--out_dir", default="baselines")
    parser.add_argument("--undersampling_factor", type=int, default=10,
                        help="keep every k-th projection (10 -> 120 views)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip_full", action="store_true",
                        help="skip the full-view baselines (compute only sparse)")
    parser.add_argument("--gt_path", default=None,
                        help="ground-truth volume (.npy) used for the MSE and the TV "
                             "constraint; default: the full-view CGLS of this run")
    parser.add_argument("--tv", action="store_true",
                        help="also compute the sparse-view TV baseline")
    parser.add_argument("--tv_iters", type=int, default=TV_ITERS)
    parser.add_argument("--tv_sigma", type=float, default=TV_SIGMA)
    parser.add_argument("--tv_nu", type=float, default=TV_NU)
    parser.add_argument("--tv_c", type=float, default=TV_C)
    parser.add_argument("--tv_eval_every", type=int, default=10,
                        help="TV metric evaluation period (iterations)")
    parser.add_argument("--z_cut", type=int, default=50,
                        help="axial slices dropped from each end for masked metrics")
    parser.add_argument("--r_margin", type=int, default=20,
                        help="in-plane radius reduction for masked metrics")
    args = parser.parse_args()

    leapct = tomographicModels()
    leapct.set_gpus([args.gpu])
    device = torch.device(f"cuda:{args.gpu}")
    os.makedirs(args.out_dir, exist_ok=True)

    g_full = load_flatfielded_projections(leapct, args.data_dir)
    angles_full = leapct.setAngleArray(NUM_ANGLES_FULL, 360.0)

    cgls_full = None
    if not args.skip_full:
        print("full-view reconstruction (before undersampling)...", flush=True)
        fbp_full, cgls_full, _, _ = reconstruct(leapct, g_full, NUM_ANGLES_FULL, angles_full)
        np.save(os.path.join(args.out_dir, "fbp_full.npy"), fbp_full)
        np.save(os.path.join(args.out_dir, "cgls_full.npy"), cgls_full)

    keep = list(range(0, NUM_ANGLES_FULL, args.undersampling_factor))
    g_sparse = np.ascontiguousarray(g_full[keep])
    angles_sparse = angles_full[keep]
    num_views = len(keep)

    print(f"undersampled reconstruction ({num_views} views)...", flush=True)
    fbp_sparse, cgls_sparse, t_fbp, t_cgls = reconstruct(
        leapct, g_sparse, num_views, angles_sparse)
    np.save(os.path.join(args.out_dir, "fbp_sparse.npy"), fbp_sparse)
    np.save(os.path.join(args.out_dir, "cgls_sparse.npy"), cgls_sparse)

    # ---- reference volume and the masked-metric mask (identical to inr_ct.py) ----
    if args.gt_path is not None:
        x_ref = np.load(args.gt_path).astype(np.float32)
    elif cgls_full is not None:
        x_ref = cgls_full
    else:
        x_ref = np.load(os.path.join(args.out_dir, "cgls_full.npy")).astype(np.float32)
    dims = tuple(int(d) for d in leapct.get_volume_dim())
    if tuple(x_ref.shape) != dims:
        raise ValueError(f"reference shape {x_ref.shape} does not match volume {dims}")
    _, fov_slice = build_fov_mask(leapct, dims, device)
    mse_mask = build_measurement_mask(fov_slice, dims, args.z_cut, args.r_margin)
    x_ref_t = torch.from_numpy(np.ascontiguousarray(x_ref)).to(device)

    metrics = {
        "fbp_sparse": dict(score(fbp_sparse, x_ref_t, mse_mask, device), time_s=t_fbp),
        "cgls_sparse": dict(score(cgls_sparse, x_ref_t, mse_mask, device), time_s=t_cgls),
    }

    if args.tv:
        print(f"TV reconstruction ({num_views} views, {args.tv_iters} iterations)...", flush=True)
        tv_sparse, rec = reconstruct_tv(
            leapct, g_sparse, x_ref, mse_mask, device,
            sigma=args.tv_sigma, nu=args.tv_nu, c=args.tv_c, iters=args.tv_iters,
            eval_every=args.tv_eval_every)
        np.save(os.path.join(args.out_dir, "tv_sparse.npy"), tv_sparse)
        np.savez(os.path.join(args.out_dir, "tv_metrics.npz"), **rec)
        metrics["tv_sparse"] = dict(score(tv_sparse, x_ref_t, mse_mask, device),
                                    time_s=float(rec["times"][-1]))

    for name, m in metrics.items():
        print(f"  {name:12s} masked MSE {m['image_mse_masked']:.4e}  "
              f"full MSE {m['image_mse']:.4e}  time {m['time_s']:.1f} s", flush=True)
    with open(os.path.join(args.out_dir, "baseline_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"saved baselines to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
