"""Full-gradient reference for the gradient approximation.

Same as ``--method gradapprox`` of ``inr_ct.py``, except that in every iteration the
gradient is accumulated over all voxel minibatches before the optimizer step, instead
of being computed from one random minibatch. It takes the arguments of ``inr_ct.py``
(``--usf`` sets the minibatch size). Pass ``--out_dir``, because the automatic
directory name is the same as for ``inr_ct.py``:

    python inr_ct_fullgrad.py --method gradapprox --data_term fls --arch hash \
        --data walnut_data.npz --iters 3000 --eval_every 10 \
        --out_dir results/hash_gradfull_fls
"""
import time, torch, inr_ct
from inr_ct import (render_inr, compute_residual, compute_data_loss, flat_idx_to_coords,
                    make_plateau_scheduler, MetricRecorder, mse_chunked, masked_mse, _print_progress)

def run_single_loop_full(leapct, inr, params, cfg, y, x0_cpu, mask_indices, mse_mask,
                         dims, device, raytracer=None):
    assert raytracer is None, "full-gradient variant is for gradapprox only"
    use_filter = cfg.get("use_filter", False)
    batch_size = mask_indices.shape[0] // cfg["usf"]
    optimizer = torch.optim.Adam(params, lr=cfg["lr"])
    scheduler = make_plateau_scheduler(optimizer, cfg["iters"], cfg.get("plateau_patience"))
    scaler = torch.amp.GradScaler(init_scale=1.0)
    x = leapct.allocateVolume_gpu(); r = leapct.allocateProjections_gpu()
    w = leapct.allocateProjections_gpu() if use_filter else None
    x_cpu = torch.empty_like(x, device="cpu")
    y_scale = cfg.get("y_scale", 1.0)
    rec = MetricRecorder(cfg["metrics"]); elapsed = 0.0; eval_every = cfg["eval_every"]
    n = mask_indices.shape[0]
    render_inr(inr, x, mask_indices, batch_size, dims); x_cpu.copy_(x)
    m0 = {}
    if "image_mse" in cfg["metrics"]: m0["image_mse"] = mse_chunked(x_cpu, x0_cpu)
    if "image_mse_masked" in cfg["metrics"]: m0["image_mse_masked"] = masked_mse(x_cpu, x0_cpu, mse_mask)
    rec.record(0, 0.0, **m0); _print_progress(cfg, 0, 0.0, m0)
    for it in range(cfg["iters"]):
        torch.cuda.synchronize(device); t0 = time.time()
        render_inr(inr, x, mask_indices, batch_size, dims)
        compute_residual(leapct, x, y, r, w, use_filter=use_filter)
        data_val = compute_data_loss(x, y, r, w, use_filter)
        leapct.backproject(r, x)
        optimizer.zero_grad()
        k = 0
        while k < n:
            k_end = min(k + batch_size, n)
            coords = flat_idx_to_coords(mask_indices[k:k_end], dims)
            pred = inr(coords)[:, 0]
            surrogate = x.view(-1)[mask_indices[k:k_end]]
            pseudo_loss = (pred * surrogate).sum()
            if cfg["_use_scaler"]: scaler.scale(pseudo_loss).backward()
            else: pseudo_loss.backward()
            k = k_end
        if cfg["_use_scaler"]:
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer); scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0); optimizer.step()
        scheduler.step(data_val)
        torch.cuda.synchronize(device); elapsed += time.time() - t0
        if (it + 1) % eval_every == 0 or it == cfg["iters"] - 1:
            metrics = {"data_mse": data_val}
            render_inr(inr, x, mask_indices, batch_size, dims); x_cpu.copy_(x)
            if y_scale != 1.0: x_cpu.mul_(y_scale)
            if "image_mse" in cfg["metrics"]: metrics["image_mse"] = mse_chunked(x_cpu, x0_cpu)
            if "image_mse_masked" in cfg["metrics"]: metrics["image_mse_masked"] = masked_mse(x_cpu, x0_cpu, mse_mask)
            rec.record(it + 1, elapsed, **metrics); _print_progress(cfg, it + 1, elapsed, metrics)
    render_inr(inr, x, mask_indices, batch_size, dims); x_cpu.copy_(x)
    if y_scale != 1.0: x_cpu.mul_(y_scale)
    return x_cpu, rec

inr_ct.run_single_loop = run_single_loop_full
if __name__ == "__main__":
    inr_ct.main()
