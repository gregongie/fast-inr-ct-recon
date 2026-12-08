#!/usr/bin/env python
"""Implicit-neural-representation reconstruction for sparse-view cone-beam CT.

Reconstructs a CT volume by fitting an implicit neural representation (INR)
to sparse-view projection data. Any of the four architectures can be used with
any of the four methods.

Architectures
    ffn      Fourier-feature network (Tancik et al., 2020)
    hash     multi-resolution hash encoding (Mueller et al., 2022)
    siren    sinusoidal representation network (Sitzmann et al., 2020)
    wire     wavelet implicit representation (Saragadam et al., 2023)

Methods
    admm_ls    ADMM with the least-squares (LS) loss
    admm_fls   ADMM with the filtered least-squares (FLS) loss
    gradapprox stochastic gradient approximation, LS or FLS loss (--data_term)
    raytracing ray tracing with the LS loss on minibatches of rays

Example
    python inr_ct.py --method admm_fls --arch wire --data walnut_data.npz \
        --gpu 0 --out_dir results/wire_admm_fls

The network hyperparameters default to the values of the walnut experiments in
the paper (ARCH_DEFAULTS) and can be changed from the command line. README.md
lists the settings of every run in the paper.
"""

import os
import time
import json
import argparse
import threading
import subprocess

import numpy as np
import torch
from torch import nn

from leapctype import tomographicModels


# ==============================================================================
# Architecture defaults
#
# Network hyperparameters and initial learning rate of each architecture, as
# used for the walnut experiments in the paper (lr is the ADMM value; the other
# methods' learning rates are listed in the README). Every entry can be changed
# with the command-line option of the same name.
# ==============================================================================
ARCH_DEFAULTS = {
    "ffn":   dict(depth=7, width=512, num_features=512, sigma=5.0,  lr=1e-3),
    "hash":  dict(depth=3, width=128, log2_hashmap=14, n_levels=16,
                  features_per_level=2, base_resolution=16, max_resolution=256,
                  lr=1e-3),
    "siren": dict(depth=5, width=512, omega=30.0, lr=5e-5),
    "wire":  dict(depth=4, width=256, omega=10.0, sigma=10.0, lr=5e-3),
}

# Default number of ADMM outer iterations per architecture (--outer). The runs
# in the paper pass --inner and --outer explicitly, see the README.
ADMM_OUTER_DEFAULTS = {"ffn": 200, "hash": 200, "siren": 100, "wire": 100}


# ==============================================================================
# Networks
# ==============================================================================
def fourier_feature_map(x, B):
    """Map coordinates to Fourier features: [sin(2 pi x B^T), cos(2 pi x B^T)]."""
    x_proj = (2.0 * np.pi * x) @ B.T
    return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class ReLUNetwork(nn.Module):
    """Plain ReLU multilayer perceptron used as the Fourier-feature backbone."""

    def __init__(self, in_features, depth, width):
        super().__init__()
        layers = [nn.Linear(in_features, width), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SineLayer(nn.Module):
    """Sinusoidal layer with the SIREN weight initialization."""

    def __init__(self, in_features, out_features, is_first=False, omega=30.0):
        super().__init__()
        self.omega = omega
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = np.sqrt(6.0 / self.in_features) / self.omega
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega * self.linear(x))


class Siren(nn.Module):
    """Sinusoidal representation network with a linear output layer."""

    def __init__(self, in_features, depth, width, omega=30.0):
        super().__init__()
        hidden_layers = depth - 2
        layers = [SineLayer(in_features, width, is_first=True, omega=omega)]
        for _ in range(hidden_layers):
            layers.append(SineLayer(width, width, omega=omega))
        final = nn.Linear(width, 1)
        with torch.no_grad():
            bound = np.sqrt(6.0 / width) / omega
            final.weight.uniform_(-bound, bound)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ComplexGaborLayer(nn.Module):
    """Complex Gabor wavelet layer used by WIRE."""

    def __init__(self, in_features, out_features, is_first=False,
                 omega=10.0, sigma=10.0):
        super().__init__()
        self.omega = omega
        self.sigma = sigma
        self.is_first = is_first
        dtype = torch.float if is_first else torch.cfloat
        self.linear = nn.Linear(in_features, out_features, dtype=dtype)

    def forward(self, x):
        lin = self.linear(x)
        return torch.exp(1j * self.omega * lin - (self.sigma * lin).abs().square())


class Wire(nn.Module):
    """Wavelet implicit representation with complex Gabor activations.

    The requested width is divided by sqrt(2) so that the complex-valued
    network has a parameter count comparable to a real-valued network of the
    same nominal width.
    """

    def __init__(self, in_features, depth, width, omega=10.0, sigma=10.0):
        super().__init__()
        hidden_layers = depth
        width = int(width / np.sqrt(2))
        layers = [ComplexGaborLayer(in_features, width, is_first=True,
                                    omega=omega, sigma=sigma)]
        for _ in range(hidden_layers):
            layers.append(ComplexGaborLayer(width, width, omega=omega, sigma=sigma))
        layers.append(nn.Linear(width, 1, dtype=torch.cfloat))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).real


def build_network(arch, cfg, device):
    """Instantiate a network and return an ``inr(coords) -> [N, 1]`` callable."""
    torch.manual_seed(cfg["seed"])

    if arch == "ffn":
        B = (cfg["sigma"] * torch.randn((cfg["num_features"], 3))).to(device)
        cfg["_ffn_B"] = B          # retained so the fixed encoding can be saved
        net = ReLUNetwork(2 * cfg["num_features"], cfg["depth"], cfg["width"]).to(device)
        inr = lambda x: net(fourier_feature_map(x, B))

    elif arch == "hash":
        import tinycudann as tcnn
        per_level_scale = np.exp(
            (np.log(cfg["max_resolution"]) - np.log(cfg["base_resolution"]))
            / (cfg["n_levels"] - 1)
        )
        encoding_config = {
            "otype": "HashGrid",
            "n_levels": cfg["n_levels"],
            "n_features_per_level": cfg["features_per_level"],
            "log2_hashmap_size": cfg["log2_hashmap"],
            "base_resolution": cfg["base_resolution"],
            "per_level_scale": per_level_scale,
        }
        network_config = {
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "None",
            "n_neurons": cfg["width"],
            "n_hidden_layers": cfg["depth"],
        }
        net = tcnn.NetworkWithInputEncoding(
            n_input_dims=3, n_output_dims=1,
            encoding_config=encoding_config, network_config=network_config,
        ).to(device)
        inr = lambda x: net(x).float()

    elif arch == "siren":
        net = Siren(3, cfg["depth"], cfg["width"], omega=cfg["omega"]).to(device)
        inr = lambda x: net(x)

    elif arch == "wire":
        net = Wire(3, cfg["depth"], cfg["width"],
                   omega=cfg["omega"], sigma=cfg["sigma"]).to(device)
        inr = lambda x: net(x)

    else:
        raise ValueError(f"unknown architecture: {arch}")

    if cfg["nonneg"]:
        base_inr = inr
        inr = lambda x: torch.nn.functional.relu(base_inr(x))

    params = [p for p in net.parameters() if p.requires_grad]
    # complex-valued networks (WIRE) are incompatible with the AMP GradScaler,
    # so the scaler is bypassed for them
    cfg["_use_scaler"] = not any(p.is_complex() for p in params)
    return net, inr, params


# ==============================================================================
# Volume masks and index bookkeeping
# ==============================================================================
class MaskIndices:
    """Flat volume indices of the field-of-view mask.

    For a cone-beam geometry the field-of-view mask is a cylinder along the
    z-axis, so every axial slice has the same in-plane mask. Only the 2D index
    set of one slice is stored and the 3D flat indices are computed from it
    when needed, so no index array of the size of the volume is kept.
    """

    def __init__(self, idx2d, dims):
        self.idx2d = idx2d
        self.n2d = idx2d.shape[0]
        self.slice_stride = dims[1] * dims[2]
        self.shape = (dims[0] * self.n2d,)
        self.device = idx2d.device

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            key = torch.arange(start, stop, step, device=self.device)
        iz = torch.div(key, self.n2d, rounding_mode="floor")
        return iz * self.slice_stride + self.idx2d[(key - iz * self.n2d).long()]


def build_fov_mask(leapct, dims, device):
    """Return the field-of-view training mask as a :class:`MaskIndices`."""
    mask = torch.ones(dims)
    mask = leapct.windowFOV(mask).bool()
    assert bool((mask == mask[0:1]).all()), "field-of-view mask varies along z"
    idx2d = torch.where(mask[0].flatten())[0].to(torch.int32).to(device)
    return MaskIndices(idx2d, dims), mask[0].clone()


def build_measurement_mask(fov_slice, dims, z_cut, r_margin, z_cut_top=None):
    """Boolean 3D mask of the region in which the masked metrics are evaluated.

    In-plane, the region is the field of view restricted to a disk whose radius
    is ``r_margin`` voxels less than half the volume width, which excludes the
    ring artifact at the field-of-view boundary. Along z, the first ``z_cut``
    and the last ``z_cut_top`` slices are dropped (``z_cut`` at both ends if
    ``z_cut_top`` is None). The mask is not used for training.
    """
    dimz, dimy, dimx = dims
    yy, xx = torch.meshgrid(torch.arange(dimy), torch.arange(dimx), indexing="ij")
    r_fov = min(dimy, dimx) / 2.0
    rr = torch.sqrt((yy - (dimy - 1) / 2.0) ** 2 + (xx - (dimx - 1) / 2.0) ** 2)
    inplane = fov_slice & (rr <= (r_fov - r_margin))

    mse_mask = torch.zeros(dims, dtype=torch.bool)
    z_top = z_cut if z_cut_top is None else z_cut_top
    mse_mask[z_cut:dimz - z_top] = inplane
    return mse_mask


def flat_idx_to_coords(idx, dims):
    """Map flat volume indices to normalized [0, 1] coordinates."""
    iz = idx % dims[2]
    iy = (idx // dims[2]) % dims[1]
    ix = idx // (dims[2] * dims[1])
    return torch.stack([
        ix.float() / (dims[0] - 1),
        iy.float() / (dims[1] - 1),
        iz.float() / (dims[2] - 1),
    ], dim=-1)


def render_inr(inr, x, mask_indices, batch_size, dims):
    """Evaluate the network over the masked voxels and write the result into x."""
    x_flat = x.view(-1)
    ncoords = mask_indices.shape[0]
    with torch.no_grad():
        k = 0
        while k < ncoords:
            k_end = min(k + batch_size, ncoords)
            coords = flat_idx_to_coords(mask_indices[k:k_end], dims)
            x_flat[mask_indices[k:k_end]] = inr(coords)[:, 0]
            k = k_end


RENDER_CHUNK_CPU = 2 ** 16   # coordinates per chunk when rendering into a CPU volume


def render_inr_cpu(inr, x_cpu, mask_indices, dims, chunk=RENDER_CHUNK_CPU):
    """Evaluate the network over the masked voxels on the GPU and write the result
    into the CPU volume x_cpu, chunk by chunk (no volume-sized array on the GPU)."""
    x_flat = x_cpu.view(-1)
    ncoords = mask_indices.shape[0]
    torch.cuda.empty_cache()   # evaluation memory must not add to the training memory
    with torch.no_grad():
        k = 0
        while k < ncoords:
            k_end = min(k + chunk, ncoords)
            idx = mask_indices[k:k_end]
            coords = flat_idx_to_coords(idx, dims)
            x_flat[idx.cpu()] = inr(coords)[:, 0].float().cpu()
            k = k_end
    torch.cuda.empty_cache()


# ==============================================================================
# Loss / residual helpers
# ==============================================================================
@torch.no_grad()
def mse_chunked(a, b, chunk_size=2 ** 20):
    """Memory-lean mean squared error over the whole volume."""
    a_flat, b_flat = a.view(-1), b.view(-1)
    n = a_flat.shape[0]
    acc = torch.zeros((), device=a.device, dtype=torch.float64)
    for k in range(0, n, chunk_size):
        diff = a_flat[k:k + chunk_size].sub(b_flat[k:k + chunk_size])
        acc += diff.pow_(2).sum()
    return (acc / n).item()


@torch.no_grad()
def mean_square_chunked(a, chunk_size=2 ** 20):
    """Memory-lean mean of squares over the whole volume."""
    a_flat = a.view(-1)
    n = a_flat.shape[0]
    acc = torch.zeros((), device=a.device, dtype=torch.float64)
    for k in range(0, n, chunk_size):
        acc += a_flat[k:k + chunk_size].pow(2).sum()
    return (acc / n).item()


@torch.no_grad()
def masked_mse(a, b, mask):
    """Mean squared error restricted to ``mask`` (both tensors on the same device)."""
    diff = (a - b)[mask]
    return diff.pow(2).mean().item()


def compute_residual(leapct, x, y, r, w, use_filter):
    """Set r to the (optionally filtered) projection residual P x - y in place."""
    leapct.project(r, x)
    r.sub_(y)
    if use_filter:
        w.copy_(r)
        leapct.filterProjections(r)


def compute_data_loss(x, y, r, w, use_filter):
    """Return the least-squares or filtered least-squares data-fit value."""
    if use_filter:
        return torch.dot(w.view(-1), r.view(-1)).item() / r.numel()
    return mean_square_chunked(r)


# ==============================================================================
# Learning-rate schedules
# ==============================================================================
def loglinear_final_lr(lr_start, lr_final, outer_maxiter, ref_outer_maxiter=50):
    """Terminal LR of a log-linear decay reaching ``lr_final`` at the reference
    horizon and continuing with the same slope beyond it."""
    if ref_outer_maxiter <= 1:
        return lr_final
    slope = (np.log(lr_final) - np.log(lr_start)) / (ref_outer_maxiter - 1)
    return float(np.exp(np.log(lr_start) + slope * (outer_maxiter - 1)))


def make_loglinear_scheduler(optimizer, total_steps, lr_start, lr_final):
    """Log-linear LR schedule over ``total_steps`` inner steps."""
    if total_steps <= 1:
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: lr_final / lr_start)

    log_start, log_final = np.log(lr_start), np.log(lr_final)

    def lr_lambda(step):
        step = min(step, total_steps - 1)
        frac = step / (total_steps - 1)
        return float(np.exp(log_start + (log_final - log_start) * frac)) / lr_start

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_plateau_scheduler(optimizer, max_iters, patience=None):
    """Reduce-on-plateau schedule shared by the single-loop methods."""
    if patience is None:
        patience = max(1, int(0.05 * max_iters))
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience)


# ==============================================================================
# Metric recorder
#
# Stores the requested metrics with the iteration index and the elapsed training
# time of each evaluation. A metric that is not available at an evaluation is
# stored as NaN.
# ==============================================================================
class MetricRecorder:
    AVAILABLE = [
        "image_mse",         # full-volume MSE(x, x0)
        "image_mse_masked",  # masked MSE(x, x0)
        "q_mse",             # full-volume MSE(q, x0)   (ADMM only)
        "q_mse_masked",      # masked MSE(q, x0)        (ADMM only)
        "x_q_mse",           # MSE(x, q)                (ADMM only)
        "data_mse",          # data-fit residual MSE(P x, y)
    ]

    def __init__(self, metrics):
        self.metrics = list(metrics)
        self.iters = []
        self.times = []
        self.values = {m: [] for m in self.metrics}

    def record(self, it, elapsed, **kwargs):
        self.iters.append(it)
        self.times.append(elapsed)
        for m in self.metrics:
            self.values[m].append(kwargs.get(m, np.nan))

    def as_dict(self):
        out = {"iters": np.array(self.iters), "times": np.array(self.times)}
        for m in self.metrics:
            out[m] = np.array(self.values[m])
        return out


# ==============================================================================
# CGLS inner solver (used by the ADMM x-update)
# ==============================================================================
def cgls(leapct, x, y, z, mu, maxit, tol, r, s, p, qq, use_filter=False, w=None):
    """Solve  min_x 0.5||P x - y||^2 + 0.5 mu ||x - z||^2  by CGLS.

    With ``use_filter=True`` the filtered variant
    ``0.5 (P x - y)^T F (P x - y) + 0.5 mu ||x - z||^2`` is solved, where F is
    the ramp filtering operator. ``x`` is modified in place; ``r, s, p, qq`` and
    (for the filtered variant) ``w`` are pre-allocated work buffers.
    """
    leapct.project(r, x)
    r.neg_()
    r.add_(y)
    if use_filter:
        leapct.filterProjections(r)

    leapct.backproject(r, s)
    s.add_(z, alpha=mu)
    s.add_(x, alpha=-mu)
    p.copy_(s)

    gamma = torch.dot(s.view(-1), s.view(-1))
    norms0 = gamma.sqrt()

    k = 0
    while k < maxit:
        k += 1
        leapct.project(qq, p)
        if use_filter:
            w.copy_(qq)
            leapct.filterProjections(w)
            fq = w
        else:
            fq = qq

        delta = torch.dot(qq.view(-1), fq.view(-1)) + mu * torch.dot(p.view(-1), p.view(-1))
        if delta == 0:
            break
        alpha = (gamma / delta).item()

        x.add_(p, alpha=alpha)
        r.add_(fq, alpha=-alpha)

        leapct.backproject(r, s)
        s.add_(z, alpha=mu)
        s.add_(x, alpha=-mu)

        gamma_new = torch.dot(s.view(-1), s.view(-1))
        if (gamma_new.sqrt() <= norms0 * tol) or (gamma_new == 0):
            break
        beta = (gamma_new / gamma).item()
        gamma = gamma_new
        p.mul_(beta)
        p.add_(s)


# ==============================================================================
# INR sub-problem for ADMM (q-update)
# ==============================================================================
def train_inr_q(inr, target, q, mask_indices, params, optimizer, scaler,
                niter, batch_size, dims, device, use_scaler=True, scheduler=None):
    """Fit the network to ``target`` over the masked voxels and render into q."""
    target_flat = target.view(-1)
    ncoords = mask_indices.shape[0]
    for _ in range(niter):
        optimizer.zero_grad()
        idx = torch.randint(0, ncoords, (batch_size,), device=device)
        coords = flat_idx_to_coords(mask_indices[idx], dims)
        pred = inr(coords).flatten()
        ref = target_flat[mask_indices[idx]]
        loss = torch.mean((pred - ref) ** 2)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
    render_inr(inr, q, mask_indices, batch_size, dims)


# ==============================================================================
# Peak GPU memory tracking (--track_memory)
#
# A background thread polls nvidia-smi every --mem_period seconds and keeps the
# maximum GPU memory used by this process. It only reads a counter, so it does
# not affect training.
# ==============================================================================
class GPUMemorySampler:
    def __init__(self, gpu_index, period=10.0):
        self.gpu_index = gpu_index
        self.period = period
        self.peak_mb = 0
        self._stop = threading.Event()
        self._thread = None

    def _query(self):
        # GPU memory (MiB) used by this process, not the total of the device, so
        # other jobs on the same GPU are not counted. Returns 0 if the process
        # is not listed (yet).
        try:
            out = subprocess.check_output(
                ["nvidia-smi",
                 "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"],
                encoding="utf-8")
        except Exception:
            return 0
        import os
        pids = {os.getpid()}
        total = 0
        for line in out.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            try:
                pid = int(parts[0]); mem = int(parts[1])
            except (ValueError, IndexError):
                continue
            if pid in pids:
                total += mem
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._query())
            self._stop.wait(self.period)

    def start(self):
        self.peak_mb = self._query()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2 * self.period)
        self.peak_mb = max(self.peak_mb, self._query())
        return self.peak_mb


# ==============================================================================
# Reconstruction methods
#
# Each method returns (reconstruction on the CPU, MetricRecorder). Only the
# training is timed: the clock is stopped during every metric evaluation.
# ==============================================================================
def run_admm(leapct, inr, params, cfg, y, x0_cpu, mask_indices, mse_mask, dims, device):
    """ADMM reconstruction with an LS or FLS data term."""
    use_filter = (cfg["method"] == "admm_fls")
    batch_size = mask_indices.shape[0] // cfg["usf"]

    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    scaler = torch.amp.GradScaler()
    total_inner = cfg["outer"] * cfg["inner"]
    lr_final = loglinear_final_lr(cfg["lr"], cfg["lr_final"], cfg["outer"],
                                  cfg["lr_ref"])
    scheduler = make_loglinear_scheduler(optimizer, total_inner, cfg["lr"], lr_final)

    # volume buffers
    x = leapct.allocateVolume_gpu()
    q = leapct.allocateVolume_gpu()
    u = leapct.allocateVolume_gpu()
    p = leapct.allocateVolume_gpu()
    r = leapct.allocateProjections_gpu()
    qq = leapct.allocateProjections_gpu()
    w = leapct.allocateProjections_gpu() if use_filter else None

    # extra scratch buffers for the CGLS solve. The faster (default) x-update
    # gives CGLS its own volume buffer; the memory-lean variant instead reuses
    # the u buffer and stages u on the CPU across the solve.
    if cfg["memory_efficient"]:
        s_cgls = None
        u_cpu = torch.empty_like(u, device="cpu")
    else:
        s_cgls = leapct.allocateVolume_gpu()

    x_cpu = torch.empty_like(x, device="cpu")
    q_cpu = torch.empty_like(q, device="cpu")
    mse_mask_cpu = mse_mask  # kept on CPU alongside x0

    for buf in (x, q, u, p, r, qq):
        buf.zero_()
    if use_filter:
        w.zero_()

    rec = MetricRecorder(cfg["metrics"])
    elapsed = 0.0

    # ---- t = 0: the untrained network, before any training step (same value for every
    # method of an architecture). It is the only reconstruction that exists at t = 0, so
    # it is logged as both x and q. Clock not running; rendering uses no randomness. ----
    render_inr(inr, q, mask_indices, batch_size, dims)
    q_cpu.copy_(q)
    q.zero_()
    metrics0 = {}
    for key in ("image_mse", "q_mse"):
        if key in cfg["metrics"]:
            metrics0[key] = mse_chunked(q_cpu, x0_cpu)
    for key in ("image_mse_masked", "q_mse_masked"):
        if key in cfg["metrics"]:
            metrics0[key] = masked_mse(q_cpu, x0_cpu, mse_mask_cpu)
    rec.record(0, 0.0, **metrics0)
    _print_progress(cfg, 0, 0.0, metrics0)

    for outer in range(cfg["outer"]):
        torch.cuda.synchronize(device)
        t0 = time.time()

        # ---- x-update: solve the regularized data-fit sub-problem ----
        q.sub_(u)
        if cfg["memory_efficient"]:
            u_cpu.copy_(u)
            cgls(leapct, x, y, q, cfg["mu"], cfg["cgls"], cfg["cgls_tol"],
                 r, u, p, qq, use_filter=use_filter, w=w)   # u reused as scratch
            u.copy_(u_cpu)
        else:
            cgls(leapct, x, y, q, cfg["mu"], cfg["cgls"], cfg["cgls_tol"],
                 r, s_cgls, p, qq, use_filter=use_filter, w=w)

        # ---- q-update: fit the network to the consensus variable ----
        u.add_(x)
        train_inr_q(inr, u, q, mask_indices, params, optimizer, scaler,
                    cfg["inner"], batch_size, dims, device,
                    use_scaler=cfg["_use_scaler"], scheduler=scheduler)
        if cfg["memory_efficient"]:
            # release cached training memory so LEAP can allocate its projector
            torch.cuda.empty_cache()

        # ---- u-update: dual ascent ----
        u.sub_(q)

        torch.cuda.synchronize(device)
        elapsed += time.time() - t0

        # ---- metric evaluation (clock paused) ----
        metrics = {}
        need = cfg["metrics"]
        if use_filter and ("data_mse" in need):
            compute_residual(leapct, x, y, r, w, use_filter=True)
        if "data_mse" in need:
            metrics["data_mse"] = compute_data_loss(x, y, r, w, use_filter)
        x_cpu.copy_(x)
        if "image_mse" in need:
            metrics["image_mse"] = mse_chunked(x_cpu, x0_cpu)
        if "image_mse_masked" in need:
            metrics["image_mse_masked"] = masked_mse(x_cpu, x0_cpu, mse_mask_cpu)
        if any(m in need for m in ("q_mse", "q_mse_masked", "x_q_mse")):
            q_cpu.copy_(q)
        if "q_mse" in need:
            metrics["q_mse"] = mse_chunked(q_cpu, x0_cpu)
        if "q_mse_masked" in need:
            metrics["q_mse_masked"] = masked_mse(q_cpu, x0_cpu, mse_mask_cpu)
        x_q = None
        if "x_q_mse" in need:
            x_q = masked_mse(x_cpu, q_cpu, mse_mask_cpu)
            metrics["x_q_mse"] = x_q

        rec.record(outer + 1, elapsed, **metrics)      # outer iterations completed
        _print_progress(cfg, outer + 1, elapsed, metrics)

        # ---- consensus stopping criterion on the masked x - q gap ----
        if cfg["exit_tol"] is not None:
            gap = x_q if x_q is not None else masked_mse(
                x_cpu, q.cpu(), mse_mask_cpu)
            if gap <= cfg["exit_tol"]:
                print(f"exit: masked MSE(x, q) = {gap:.4e} <= "
                      f"{cfg['exit_tol']:.0e} at outer {outer}", flush=True)
                break

    x_cpu.copy_(x)
    return x_cpu, rec


def run_single_loop(leapct, inr, params, cfg, y, x0_cpu, mask_indices, mse_mask,
                    dims, device, raytracer=None):
    """Single-loop reconstruction: gradient approximation or ray tracing.

    With ``raytracer`` set, gradients flow through the differentiable ray tracer.
    Otherwise the adjoint (backprojected residual) is used as a gradient
    surrogate. The two share optimizer, scheduler, metric handling, and timing.
    """
    use_filter = (cfg.get("use_filter", False))
    # minibatch size: voxel coordinates for the gradient approximation, detector
    # rays for ray tracing
    if raytracer is not None:
        batch_size = cfg["ray_batch"]
    else:
        batch_size = mask_indices.shape[0] // cfg["usf"]

    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    scheduler = make_plateau_scheduler(optimizer, cfg["iters"], cfg.get("plateau_patience"))
    scaler = torch.amp.GradScaler(init_scale=1.0)

    if raytracer is None:
        x = leapct.allocateVolume_gpu()
        r = leapct.allocateProjections_gpu()
        w = leapct.allocateProjections_gpu() if use_filter else None
        x_cpu = torch.empty_like(x, device="cpu")
    else:
        # ray tracing needs no volume on the GPU; the volume is rendered into CPU memory
        # only to evaluate the image MSE
        x = r = w = None
        x_cpu = torch.zeros(dims, dtype=torch.float32)

    # the gradient approximation is trained on y / y_scale (set in main); its
    # output is multiplied by y_scale for evaluation
    y_scale = cfg.get("y_scale", 1.0)

    rec = MetricRecorder(cfg["metrics"])
    elapsed = 0.0
    eval_every = cfg["eval_every"]

    # ---- t = 0: the untrained network, before any training step. Logged without the
    # gradapprox output scaling, so it is the same value for every method of an
    # architecture. The clock is not running and rendering uses no randomness. ----
    if raytracer is None:
        render_inr(inr, x, mask_indices, batch_size, dims)
        x_cpu.copy_(x)
    else:
        render_inr_cpu(inr, x_cpu, mask_indices, dims)
    metrics0 = {}
    if "image_mse" in cfg["metrics"]:
        metrics0["image_mse"] = mse_chunked(x_cpu, x0_cpu)
    if "image_mse_masked" in cfg["metrics"]:
        metrics0["image_mse_masked"] = masked_mse(x_cpu, x0_cpu, mse_mask)
    rec.record(0, 0.0, **metrics0)
    _print_progress(cfg, 0, 0.0, metrics0)

    for it in range(cfg["iters"]):
        torch.cuda.synchronize(device)
        t0 = time.time()

        if raytracer is not None:
            idx = raytracer.random_indices(batch_size)
            pred = raytracer(inr, idx)
            ref = y.reshape(-1)[idx]
            loss = torch.mean((pred - ref) ** 2)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step(loss.item())
            data_val = loss.item()
        else:
            # adjoint gradient surrogate
            render_inr(inr, x, mask_indices, batch_size, dims)
            compute_residual(leapct, x, y, r, w, use_filter=use_filter)
            data_val = compute_data_loss(x, y, r, w, use_filter)
            leapct.backproject(r, x)

            idx = torch.randint(0, mask_indices.shape[0], (batch_size,), device=device)
            coords = flat_idx_to_coords(mask_indices[idx], dims)
            pred = inr(coords)[:, 0]
            surrogate = x.view(-1)[mask_indices[idx]]
            surrogate.mul_(cfg["usf"])
            pseudo_loss = (pred * surrogate).sum()

            optimizer.zero_grad()
            if cfg["_use_scaler"]:
                scaler.scale(pseudo_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                pseudo_loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
            scheduler.step(data_val)

        torch.cuda.synchronize(device)
        elapsed += time.time() - t0

        if (it + 1) % eval_every == 0 or it == cfg["iters"] - 1:
            metrics = {"data_mse": data_val}
            if raytracer is None:
                render_inr(inr, x, mask_indices, batch_size, dims)
                x_cpu.copy_(x)
            else:
                render_inr_cpu(inr, x_cpu, mask_indices, dims)
            if y_scale != 1.0:
                x_cpu.mul_(y_scale)
            if "image_mse" in cfg["metrics"]:
                metrics["image_mse"] = mse_chunked(x_cpu, x0_cpu)
            if "image_mse_masked" in cfg["metrics"]:
                metrics["image_mse_masked"] = masked_mse(x_cpu, x0_cpu, mse_mask)
            rec.record(it + 1, elapsed, **metrics)       # iterations completed
            _print_progress(cfg, it + 1, elapsed, metrics)

    if raytracer is None:
        render_inr(inr, x, mask_indices, batch_size, dims)
        x_cpu.copy_(x)
    else:
        render_inr_cpu(inr, x_cpu, mask_indices, dims)
    if y_scale != 1.0:
        x_cpu.mul_(y_scale)
    return x_cpu, rec


def _print_progress(cfg, it, elapsed, metrics):
    parts = [f"{cfg['method']}/{cfg['arch']}", f"it {it}", f"t {elapsed:.1f}s"]
    for key in ("image_mse", "image_mse_masked", "x_q_mse", "data_mse"):
        if key in metrics and metrics[key] == metrics[key]:  # skip NaN
            parts.append(f"{key} {metrics[key]:.4e}")
    print("  ".join(parts), flush=True)


# ==============================================================================
# Geometry / data
# ==============================================================================
def setup_geometry(leapct, geom, scale_factor):
    """Configure the cone-beam projector and reconstruction volume."""
    angles = geom["angles"]
    leapct.set_conebeam(
        int(geom["numAngles"]), int(geom["numRows"]), int(geom["numCols"]),
        float(geom["pixelSize"]), float(geom["pixelSize"]),
        float(geom.get("centerRow", int(geom["numRows"]) / 2)),
        float(geom.get("centerCol", int(geom["numCols"]) / 2)),
        angles, float(geom["sod"]), float(geom["sdd"]),
    )
    leapct.set_default_volume(scale_factor)
    dimz, dimy, dimx = leapct.get_volume_dim()
    return (int(dimz), int(dimy), int(dimx))


def load_dataset(path):
    """Load a dataset archive written by ``prepare_walnut_data.py`` or
    ``prepare_chicken_data.py``."""
    data = np.load(path, allow_pickle=True)
    x0 = torch.from_numpy(data["x0"]).float()
    y = torch.from_numpy(data["y"]).float()
    geom = data["geom"].item()
    vol = data["vol"].item()
    return x0, y, geom, vol


# ==============================================================================
# Configuration
# ==============================================================================
def build_config(args):
    """Merge architecture defaults with command-line overrides into one config."""
    cfg = dict(ARCH_DEFAULTS[args.arch])
    cfg.update(dict(
        method=args.method,
        arch=args.arch,
        seed=args.seed,
        nonneg=args.nonneg,
        usf=args.usf,
        mu=args.mu,
        cgls=args.cgls,
        cgls_tol=0.0,
        inner=args.inner,
        lr_final=args.lr_final,
        lr_ref=args.lr_ref,
        memory_efficient=args.memory_efficient,
        eval_every=args.eval_every,
        metrics=_resolve_metrics(args),
    ))
    # any ARCH_DEFAULTS hyperparameter can be overridden from the command line
    for k in sorted({k for d in ARCH_DEFAULTS.values() for k in d}):
        v = getattr(args, k, None)
        if v is None:
            continue
        if k not in ARCH_DEFAULTS[args.arch]:
            raise ValueError(f"--{k} is not a hyperparameter of arch {args.arch}")
        cfg[k] = v

    if cfg["lr_final"] is None:
        cfg["lr_final"] = cfg["lr"] / 10.0
    if args.method in ("admm_ls", "admm_fls"):
        cfg["outer"] = args.outer if args.outer is not None \
            else ADMM_OUTER_DEFAULTS[args.arch]
        cfg["exit_tol"] = None if args.no_exit else args.exit_tol
    else:
        cfg["iters"] = args.iters
        cfg["use_filter"] = (args.data_term == "fls")
        cfg["ray_batch"] = args.ray_batch
        # gradient approximation uses 2% of iterations as plateau patience
        if args.method == "gradapprox" and args.plateau_patience is None:
            cfg["plateau_patience"] = max(1, int(0.02 * args.iters))
        else:
            cfg["plateau_patience"] = args.plateau_patience
    return cfg


def _resolve_metrics(args):
    """Select which metrics to record, dropping any that the method cannot produce."""
    if args.metrics:
        requested = args.metrics
    else:
        requested = MetricRecorder.AVAILABLE
    admm_only = {"q_mse", "q_mse_masked", "x_q_mse"}
    if args.method not in ("admm_ls", "admm_fls"):
        requested = [m for m in requested if m not in admm_only]
    return requested


# ==============================================================================
# Entry point
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--method", required=True,
                        choices=["admm_ls", "admm_fls", "gradapprox", "raytracing"])
    parser.add_argument("--arch", required=True,
                        choices=["ffn", "hash", "siren", "wire"])
    parser.add_argument("--data", required=True, help="packed dataset (.npz)")
    parser.add_argument("--out_dir", default=None,
                        help="output directory; if omitted, "
                             "results/<tag><num_views>views_<arch>_<method>_<settings>")
    parser.add_argument("--tag", default="final_TCI_walnut",
                        help="prefix for the auto-generated output directory")
    parser.add_argument("--num_views", type=int, default=120,
                        help="number of projection views, used only to label the "
                             "output directory; the actual view count is fixed when "
                             "packing the data (prepare_walnut_data.py "
                             "--undersampling_factor)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_volume", action="store_true",
                        help="also save the full reconstructed volume (large); "
                             "by default only the network weights are stored")

    # shared optimization
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--nonneg", action="store_true",
                        help="enforce a nonnegative reconstruction")
    parser.add_argument("--usf", type=int, default=512,
                        help="voxel-batch undersampling factor (batch = ncoords / usf)")
    parser.add_argument("--lr", type=float, default=None,
                        help="initial learning rate (defaults to the architecture value)")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--num_features", type=int, default=None,
                        help="Fourier-feature count (FFN only)")
    parser.add_argument("--max_resolution", type=int, default=None,
                        help="finest hash-grid resolution N_max (hash only; default 256)")
    parser.add_argument("--sigma", type=float, default=None,
                        help="Fourier-feature sigma (FFN) or WIRE sigma")

    # ADMM
    parser.add_argument("--mu", type=float, default=3.0)
    parser.add_argument("--cgls", type=int, default=5, help="CGLS inner iterations")
    parser.add_argument("--inner", type=int, default=1000,
                        help="network iterations per ADMM outer iteration")
    parser.add_argument("--outer", type=int, default=None,
                        help="ADMM outer iterations (defaults per architecture)")
    parser.add_argument("--lr_final", type=float, default=None,
                        help="terminal LR of the log-linear schedule (default lr/10)")
    parser.add_argument("--lr_ref", type=int, default=50,
                        help="reference horizon for the log-linear schedule")
    parser.add_argument("--exit_tol", type=float, default=1e-10,
                        help="stop when masked MSE(x, q) falls below this value")
    parser.add_argument("--no_exit", action="store_true",
                        help="disable the consensus stopping criterion")
    parser.add_argument("--memory_efficient", action="store_true",
                        help="use the memory-lean ADMM x-update (slower)")

    # single-loop methods
    parser.add_argument("--iters", type=int, default=100000,
                        help="iterations for gradient approximation / ray tracing")
    parser.add_argument("--data_term", choices=["ls", "fls"], default="fls",
                        help="loss of the gradient approximation (ray tracing always "
                             "uses LS)")
    parser.add_argument("--ray_batch", type=int, default=2048,
                        help="number of detector rays per iteration (ray tracing)")

    # metrics / logging
    parser.add_argument("--metrics", nargs="*", default=None,
                        choices=MetricRecorder.AVAILABLE,
                        help="metrics to record (default: all applicable)")
    parser.add_argument("--eval_every", type=int, default=1000,
                        help="metric evaluation period for the single-loop methods")
    parser.add_argument("--z_cut", type=int, default=50,
                        help="axial slices dropped from each end for masked metrics")
    parser.add_argument("--z_cut_top", type=int, default=None,
                        help="axial slices dropped from the top end (default: --z_cut)")
    parser.add_argument("--r_margin", type=int, default=20,
                        help="in-plane radius reduction for masked metrics")
    parser.add_argument("--track_memory", action="store_true",
                        help="record peak GPU memory (nvidia-smi sampler)")
    parser.add_argument("--mem_period", type=float, default=10.0,
                        help="sampling period in seconds for --track_memory")
    parser.add_argument("--plateau_patience", type=int, default=None,
                        help="patience of the plateau LR schedule (default: 5%% of iters "
                             "for ray tracing, 2%% for gradapprox)")

    for k, v in sorted({k: v for d in ARCH_DEFAULTS.values() for k, v in d.items()}.items()):
        if "--" + k not in parser._option_string_actions:
            parser.add_argument("--" + k, type=type(v), default=None,
                                help=f"override the ARCH_DEFAULTS value of {k}")
    args = parser.parse_args()

    if args.out_dir is None:
        name = _auto_dir_name(args)
        args.out_dir = os.path.join("results", name)

    device = torch.device(f"cuda:{args.gpu}")
    leapct = tomographicModels()
    leapct.set_gpus([args.gpu])

    cfg = build_config(args)

    x0, y, geom, vol = load_dataset(args.data)
    scale_factor = float(vol["scale_factor"])
    dims = setup_geometry(leapct, geom, scale_factor)
    if tuple(x0.shape) != tuple(dims):
        raise ValueError(
            f"ground-truth shape {tuple(x0.shape)} does not match volume {tuple(dims)}")
    y = y.to(device)

    # the gradient approximation is trained on the sinogram divided by its root mean square
    if args.method == "gradapprox":
        cfg["y_scale"] = float(y.square().mean().sqrt().item())
        y = y / cfg["y_scale"]

    mask_indices, fov_slice = build_fov_mask(leapct, dims, device)
    mse_mask = build_measurement_mask(fov_slice.cpu(), dims, args.z_cut, args.r_margin,
                                      args.z_cut_top)
    x0_cpu = x0  # kept on CPU

    net, inr, params = build_network(args.arch, cfg, device)

    print(f"method={args.method}  arch={args.arch}  volume={tuple(dims)}  "
          f"nonneg={args.nonneg}", flush=True)

    _mem_sampler = None
    if getattr(args, "track_memory", False):
        torch.cuda.reset_peak_memory_stats(device)
        _mem_sampler = GPUMemorySampler(args.gpu, period=args.mem_period).start()

    if args.method in ("admm_ls", "admm_fls"):
        recon, rec = run_admm(leapct, inr, params, cfg, y, x0_cpu,
                              mask_indices, mse_mask, dims, device)
    elif args.method == "gradapprox":
        recon, rec = run_single_loop(leapct, inr, params, cfg, y, x0_cpu,
                                     mask_indices, mse_mask, dims, device)
    else:  # raytracing
        from leap_raytracing import ConebeamRayTracer
        raytracer = ConebeamRayTracer(
            leapct, coord_range=(0, 1), normalization="per_axis", device=device)
        recon, rec = run_single_loop(leapct, inr, params, cfg, y, x0_cpu,
                                     mask_indices, mse_mask, dims, device,
                                     raytracer=raytracer)

    _peak_mb = None
    if _mem_sampler is not None:
        _peak_mb = _mem_sampler.stop()
        print(f"peak GPU memory: {_peak_mb} MiB", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)

    # Save the network weights instead of the reconstructed volume; the volume
    # can be rendered from them with ``render_from_weights.py``.
    checkpoint = {
        "state_dict": net.state_dict(),
        "arch": args.arch,
        "config": {k: v for k, v in cfg.items() if _jsonable(v)},
    }
    # The Fourier-feature architecture needs its (fixed) random projection
    # matrix to reproduce the encoding; store it alongside the weights.
    if args.arch == "ffn":
        checkpoint["ffn_B"] = cfg["_ffn_B"].cpu()
    torch.save(checkpoint, os.path.join(args.out_dir, "network.pt"))

    _metrics_out = rec.as_dict()
    if _peak_mb is not None:
        _metrics_out["peak_mem_mb"] = np.array(_peak_mb)
    np.savez(os.path.join(args.out_dir, "metrics.npz"), **_metrics_out)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump({k: (v if _jsonable(v) else str(v)) for k, v in cfg.items()},
                  f, indent=2)

    # Optionally also store the volume itself (large) for direct inspection.
    if args.save_volume:
        np.save(os.path.join(args.out_dir, "reconstruction.npy"), recon.numpy())

    print(f"saved network and metrics to {args.out_dir}", flush=True)


def _auto_dir_name(args):
    """Build a descriptive output directory name from the key hyperparameters."""
    parts = [f"{args.tag}{args.num_views}views", args.arch, args.method]
    if args.method in ("admm_ls", "admm_fls"):
        outer = args.outer if args.outer is not None else ADMM_OUTER_DEFAULTS[args.arch]
        parts.append(f"mu{_fmt(args.mu)}")
        parts.append(f"cgls{args.cgls}")
        parts.append(f"in{args.inner}")
        parts.append(f"out{outer}")
    else:
        parts.append(f"it{args.iters}")
        parts.append(f"data{args.data_term}")
    lr = args.lr if args.lr is not None else ARCH_DEFAULTS[args.arch]["lr"]
    parts.append(f"lr{_fmt(lr)}")
    if args.arch == "ffn":
        nf = args.num_features if getattr(args,"num_features",None) is not None else ARCH_DEFAULTS["ffn"]["num_features"]
        parts.append(f"ff{nf}")
    depth = args.depth if args.depth is not None else ARCH_DEFAULTS[args.arch]["depth"]
    width = args.width if args.width is not None else ARCH_DEFAULTS[args.arch]["width"]
    parts.append(f"d{depth}")
    parts.append(f"w{width}")
    if args.nonneg:
        parts.append("nonneg")
    return "_".join(parts)


def _fmt(x):
    """Compact string for a numeric hyperparameter used in directory names."""
    if float(x) == int(x):
        return str(int(x))
    return format(float(x), "g").replace("-", "m").replace(".", "p")


def _jsonable(v):
    return isinstance(v, (int, float, str, bool, list, type(None)))


if __name__ == "__main__":
    main()
