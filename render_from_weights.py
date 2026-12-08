#!/usr/bin/env python
"""Render a reconstruction volume from saved network weights.

``inr_ct.py`` stores the trained network (``network.pt``) instead of the
reconstructed volume. This script loads the network and evaluates it on the
voxel grid. For ray tracing and the gradient approximation the result is the
volume that ``--save_volume`` stores; for ADMM it is the network output q,
whereas ``--save_volume`` stores the auxiliary volume x.

Usage
-----
    python render_from_weights.py \
        --checkpoint results/wire_admm_fls/network.pt \
        --data walnut_data.npz \
        --gpu 0 \
        --out results/wire_admm_fls/reconstruction.npy
"""

import argparse

import numpy as np
import torch

from leapctype import tomographicModels

from inr_ct import (
    build_network, build_fov_mask, render_inr,
    setup_geometry, load_dataset, fourier_feature_map,
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="network.pt to load")
    parser.add_argument("--data", required=True, help="packed dataset (.npz)")
    parser.add_argument("--out", required=True, help="output volume (.npy)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--usf", type=int, default=512,
                        help="voxel-batch undersampling factor for rendering")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    leapct = tomographicModels()
    leapct.set_gpus([args.gpu])

    # geometry and volume grid (the sinogram is not needed)
    _, _, geom, vol = load_dataset(args.data)
    dims = setup_geometry(leapct, geom, float(vol["scale_factor"]))

    checkpoint = torch.load(args.checkpoint, map_location=device)
    arch = checkpoint["arch"]
    cfg = checkpoint["config"]
    cfg.setdefault("seed", 1)
    cfg.setdefault("nonneg", cfg.get("nonneg", False))

    # rebuild the network graph, then load the trained weights
    net, inr, _ = build_network(arch, cfg, device)

    if arch == "ffn":
        # rebind the forward pass to the exact fixed projection matrix that was
        # used during training, so the encoding is reproduced identically
        B = checkpoint["ffn_B"].to(device)
        base = lambda x: net(fourier_feature_map(x, B))
        inr = ((lambda x: torch.nn.functional.relu(base(x)))
               if cfg.get("nonneg", False) else base)

    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    mask_indices, _ = build_fov_mask(leapct, dims, device)
    batch_size = mask_indices.shape[0] // args.usf

    x = leapct.allocateVolume_gpu()
    x.zero_()
    render_inr(inr, x, mask_indices, batch_size, dims)

    np.save(args.out, x.cpu().numpy() * float(cfg.get("y_scale", 1.0)))  # gradapprox: undo y / y_scale
    print(f"rendered volume {tuple(dims)} -> {args.out}")


if __name__ == "__main__":
    main()
