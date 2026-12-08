#!/usr/bin/env python
"""Peak GPU memory of direct auto-differentiation.

Trains the INR (``--arch hash`` by default) by backpropagating the least-squares
loss through the LEAP projector (``leaptorch``) and through the network evaluated
on all voxels of the field of view, and records the peak GPU memory of the
process. It uses the network, geometry, mask and memory sampler of ``inr_ct.py``,
so the result can be compared with the ``--track_memory`` value of the other
methods. A run that does not fit on the GPU ends with status "OOM".

    python memtest_autodiff.py --data walnut_data.npz --out_dir results/mem_autodiff
"""
import argparse, json, os, time
import numpy as np
import torch
from leapctype import tomographicModels
from leaptorch import Projector
from inr_ct import (ARCH_DEFAULTS, build_network, build_fov_mask, flat_idx_to_coords,
                    setup_geometry, load_dataset, GPUMemorySampler)

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--arch", default="hash")
p.add_argument("--iters", type=int, default=10)
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
assert not os.path.exists(os.path.join(args.out_dir, "metrics.json")), "out_dir already has results"
os.makedirs(args.out_dir, exist_ok=True)

device = torch.device(f"cuda:{args.gpu}")
proj = Projector(forward_project=True, use_static=True, use_gpu=True, gpu_device=device, batch_size=1)
leapct = proj.leapct
leapct.set_gpus([args.gpu])
x0, y, geom, vol = load_dataset(args.data)
dims = tuple(int(d) for d in setup_geometry(leapct, geom, float(vol["scale_factor"])))
proj.allocate_batch_data()      # leaptorch buffers for the geometry set above
y = y.to(device)

cfg = dict(ARCH_DEFAULTS[args.arch], seed=args.seed, nonneg=False)
net, inr, params = build_network(args.arch, cfg, device)
mask_indices, _ = build_fov_mask(leapct, dims, device)
idx = mask_indices[0:len(mask_indices)]
coords = flat_idx_to_coords(idx, dims)
optimizer = torch.optim.Adam(params, lr=cfg["lr"])
print(f"volume {dims}, {len(idx)} masked voxels, arch {args.arch}, {args.iters} iterations", flush=True)

sampler = GPUMemorySampler(args.gpu, period=1.0)
sampler.start()
torch.cuda.reset_peak_memory_stats(device)
t0 = time.time()
status = "ok"
try:
    for it in range(args.iters):
        x = torch.zeros(dims, device=device)
        x.view(-1)[idx.long()] = inr(coords).squeeze(-1).float()
        loss = 0.5 * ((proj(x.unsqueeze(0)) - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"iteration {it}  loss {loss.item():.4e}  t {time.time() - t0:.1f}s", flush=True)
except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
    if "OUT_OF_MEMORY" not in str(e) and "out of memory" not in str(e):
        raise
    status = "OOM"
    print("CUDA out of memory", flush=True)
sampler.stop()
peak_smi = sampler.peak_mb
peak_torch = torch.cuda.max_memory_allocated(device) / 2 ** 20
print(f"peak GPU memory: {peak_smi} MiB (nvidia-smi)   torch max_allocated: {peak_torch:.0f} MiB   status {status}", flush=True)
json.dump(dict(dims=dims, iters=args.iters, status=status, peak_mem_mb=peak_smi, torch_max_allocated_mb=peak_torch),
          open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=2)
