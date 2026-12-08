# Fast and Memory-efficient Optimization of Implicit Neural Representations for 3D CT Reconstruction

Code to reproduce the results in the paper "Fast and Memory-efficient Optimization of Implicit Neural
Representations for 3D CT Reconstruction" by Mahrokh Najaf and Gregory Ongie.

The code reconstructs a 3D volume from sparse-view cone-beam CT projections
with an implicit neural representation (INR). Any of the four architectures
can be used with any of the four methods.

| `--method` | Description |
|---|---|
| `raytracing` | ray tracing with the least squares (LS) loss on minibatches of rays |
| `gradapprox` | stochastic gradient approximation with the LS or the filtered least squares (FLS) loss (`--data_term ls` or `fls`) |
| `admm_ls`    | ADMM with the LS loss |
| `admm_fls`   | ADMM with the FLS loss |

| `--arch` | Network |
|---|---|
| `ffn`   | Fourier feature network (Tancik et al., 2020) |
| `hash`  | Hash Encoding (Müller et al., 2022), tiny-cuda-nn implementation |
| `siren` | SIREN (Sitzmann et al., 2020) |
| `wire`  | WIRE (Saragadam et al., 2023) |

## Files

| File | Purpose |
|---|---|
| `inr_ct.py` | main script: all architectures and methods |
| `inr_ct_fullgrad.py` | full-gradient reference for the gradient approximation: the gradient is accumulated over all minibatches in every iteration |
| `leap_raytracing.py` | our ray tracing projector for a LEAP cone-beam geometry, used by `--method raytracing` |
| `render_from_weights.py` | computes the reconstructed volume from saved network weights |
| `prepare_walnut_data.py`, `prepare_chicken_data.py` | pack a scan into one `.npz` archive |
| `make_baselines.py` | walnut: reference volume and FBP, CGLS and TV baselines |
| `make_baselines_chicken.py` | chicken bone: reference volume and FBP and CGLS baselines |
| `memtest_autodiff.py` | peak GPU memory of direct auto-differentiation |

## Requirements

- NVIDIA GPU (the experiments in the paper were run on one RTX 4090 with 24 GB)
- Python 3.9 or later
- PyTorch 2.3 or later with CUDA
- [LEAP](https://github.com/LLNL/LEAP): `leapctype`, and `leaptorch` for `memtest_autodiff.py`
- [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) (`tinycudann`), only for `--arch hash`
- `numpy`, `imageio`

## Data

The scans are not included. Each scan is packed into one `.npz` archive with
the sparse-view projections, the scan geometry and the reference volume. The
reference volume is the CGLS reconstruction from all views. It is used only to
compute the image MSE. Run all commands from this folder.

### Walnut

Download `Walnut1.zip` of

> H. Der Sarkissian et al., "A cone-beam X-ray computed tomography data
> collection designed for machine learning", Scientific Data 6, 215 (2019).
> https://doi.org/10.5281/zenodo.2686726

The paper uses the scan in `Walnut1/Projections/tubeV2` (1200 views).

To generate the baseline reconstructions and prepare the 120-view subsampled version of this data, run the following bash script:

```bash
W=/path/to/Walnut1/Projections/tubeV2

# reference volume (baselines/cgls_full.npy) and the 120-view FBP, CGLS and TV baselines
python make_baselines.py --data_dir $W --out_dir baselines --tv

# 120 views (every 10th view)
python prepare_walnut_data.py --data_dir $W --gt_path baselines/cgls_full.npy --out walnut_data.npz

# 60, 200 and 400 views (every 20th, 6th and 3rd view)
for K in 20 6 3; do
    python prepare_walnut_data.py --data_dir $W --gt_path baselines/cgls_full.npy \
        --undersampling_factor $K --out walnut_data_$((1200 / K))views.npz
done
```

### Chicken bone

Download `20220811_chicken_bone_dose_100.zip` of

> A. Meaney, "Cone-Beam Computed Tomography Dataset of a Chicken Bone Imaged
> at 4 Different Dose Levels", Zenodo (2022).
> https://doi.org/10.5281/zenodo.6990764

To generate the baseline reconstructions and prepare the 30-view subsampled version of this data, run the following bash script:

```bash
C=/path/to/20220811_chicken_bone_dose_100

# reference volume (baselines_chicken/cgls_full.npy) and the 30-view FBP and CGLS baselines
python make_baselines_chicken.py --data_dir $C --out_dir baselines_chicken \
    --z_cut 240 --z_cut_top 37 --r_margin 0

# 30 views (every 12th view)
python prepare_chicken_data.py --data_dir $C --gt_path baselines_chicken/cgls_full.npy \
    --out chicken_data_30views.npz
```

<!-- CGLS is 100 iterations of the LEAP least squares solver with the SQS
preconditioner and the nonnegativity constraint. TV (`--tv`) is the constrained
TV reconstruction of the paper: 5000 iterations, with the TV bound set to 0.8
times the TV of the reference volume. The baseline scripts also write
`baseline_metrics.json` with the MSE of the baselines in the same evaluation
region as the INR runs. -->

## General Usage

```bash
python inr_ct.py --method admm_fls --arch wire --data walnut_data.npz --gpu 0
```

The results are written to `--out_dir`. Without `--out_dir`, the directory name
is built from the main settings, for example

    results/final_TCI_walnut120views_wire_admm_fls_mu3_cgls5_in1000_out100_lr0p005_d4_w256

`--tag` and `--num_views` set the first part of this name (`--num_views` is
only a label). Runs that differ only in other settings, such as `--usf`,
`--seed` or `--ray_batch`, get the same name, so pass `--out_dir` for them.
For ray tracing the name contains `datafls`, but ray tracing always uses the
LS loss: `--data_term` applies only to `gradapprox`.

Main options (`python inr_ct.py --help` lists all of them):

| Option | Meaning |
|---|---|
| `--lr` | initial learning rate (defaults: 1e-3 for `ffn` and `hash`, 5e-5 for `siren`, 5e-3 for `wire`) |
| `--usf` | undersampling factor USF of the gradient approximation and of ADMM: a minibatch has n/USF coordinates, where n is the number of voxels in the field of view (default 512) |
| `--nonneg` | nonnegativity constraint: a ReLU on the network output (off by default) |
| `--seed` | random seed (default 1) |
| `--mu`, `--cgls` | ADMM: penalty parameter (default 3) and CGLS iterations per outer iteration (default 5) |
| `--inner`, `--outer` | ADMM: network iterations per outer iteration (default 1000) and number of outer iterations (defaults: 200 for `ffn` and `hash`, 100 for `siren` and `wire`) |
| `--exit_tol`, `--no_exit` | ADMM stops when the MSE between x and q in the evaluation region is below `--exit_tol` (default 1e-10); `--no_exit` turns this off |
| `--memory_efficient` | ADMM with four instead of five volumes on the GPU |
| `--iters` | iterations of ray tracing and of the gradient approximation (default 100,000) |
| `--ray_batch` | rays per iteration of ray tracing (default 2048) |
| `--eval_every` | ray tracing and gradient approximation: evaluate the metrics every this many iterations (default 1000); ADMM evaluates after every outer iteration |
| `--z_cut`, `--z_cut_top`, `--r_margin` | evaluation region: number of slices left out at the two ends of the volume (defaults: 50 at both ends), and number of voxels by which its radius is smaller than half the volume width (default 20) |
| `--track_memory`, `--mem_period` | record the peak GPU memory, sampled every `--mem_period` seconds (default 10) |
| `--save_volume` | also save the reconstructed volume |

Network settings and their defaults (the values used for the walnut):

| `--arch` | Options |
|---|---|
| `ffn`   | `--depth` 7, `--width` 512, `--num_features` 512 (number of frequencies), `--sigma` 5 (their standard deviation) |
| `hash`  | `--depth` 3, `--width` 128, `--n_levels` 16, `--features_per_level` 2, `--log2_hashmap` 14 (table size 2^14), `--base_resolution` 16, `--max_resolution` 256 |
| `siren` | `--depth` 5, `--width` 512, `--omega` 30 |
| `wire`  | `--depth` 4, `--width` 256, `--omega` 10, `--sigma` 10 (the scale s0) |

The depth is the total number of layers for `ffn` and `siren` and the number of
hidden layers for `hash` and `wire`. WIRE divides the width by √2 (256 to 181)
because its weights are complex.

All methods use Adam and clip the gradient norm to 1. ADMM decreases the
learning rate log-linearly: it reaches one tenth of the initial value at outer
iteration 50 and continues at the same rate (`--lr_final`, `--lr_ref`). Ray
tracing and the gradient approximation halve the learning rate when the loss
has not improved for 5% (ray tracing) or 2% (gradient approximation) of the
iterations (`--plateau_patience`). The gradient approximation is trained on the
projections divided by their root mean square (`y_scale` in `config.json`). Its
output is multiplied by the same factor for the image metrics; its `data_mse`
is in the scaled units.

## Experiments in the paper

### Walnut, 120 views

| | FFN | Hash Encoding | SIREN | WIRE |
|---|---|---|---|---|
| Ray tracing: learning rate, iterations | 1e-3, 100,000 | 1e-3, 200,000 | 5e-5, 100,000 | 1e-4, 100,000 |
| Gradient approximation: learning rate, iterations | 1e-3, 1,000 | 1e-3, 3,000 | 1e-4, 1,000 | 1e-3, 1,000 |
| ADMM: learning rate, inner × outer iterations | 1e-3, 100 × 200 | 1e-3, 100 × 400 | 5e-5, 1000 × 100 | 5e-3, 1000 × 100 |

μ is 100 for ADMM-LS and 3 for ADMM-FLS. All runs use the default network
settings, USF 512, 5 CGLS iterations, 512 rays per iteration, no nonnegativity
constraint and the default evaluation region (`--z_cut 50 --r_margin 20`).

```bash
D="--data walnut_data.npz --gpu 0 --track_memory"

# FFN
python inr_ct.py --arch ffn --method raytracing --lr 1e-3 --iters 100000 --ray_batch 512 $D
python inr_ct.py --arch ffn --method gradapprox --data_term ls  --lr 1e-3 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch ffn --method gradapprox --data_term fls --lr 1e-3 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch ffn --method admm_ls  --mu 100 --lr 1e-3 --inner 100 --outer 200 $D
python inr_ct.py --arch ffn --method admm_fls --mu 3   --lr 1e-3 --inner 100 --outer 200 $D

# Hash Encoding
python inr_ct.py --arch hash --method raytracing --lr 1e-3 --iters 200000 --ray_batch 512 $D
python inr_ct.py --arch hash --method gradapprox --data_term ls  --lr 1e-3 --iters 3000 --eval_every 10 $D
python inr_ct.py --arch hash --method gradapprox --data_term fls --lr 1e-3 --iters 3000 --eval_every 10 $D
python inr_ct.py --arch hash --method admm_ls  --mu 100 --lr 1e-3 --inner 100 --outer 400 $D
python inr_ct.py --arch hash --method admm_fls --mu 3   --lr 1e-3 --inner 100 --outer 400 $D

# SIREN
python inr_ct.py --arch siren --method raytracing --lr 5e-5 --iters 100000 --ray_batch 512 $D
python inr_ct.py --arch siren --method gradapprox --data_term ls  --lr 1e-4 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch siren --method gradapprox --data_term fls --lr 1e-4 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch siren --method admm_ls  --mu 100 --lr 5e-5 --inner 1000 --outer 100 $D
python inr_ct.py --arch siren --method admm_fls --mu 3   --lr 5e-5 --inner 1000 --outer 100 $D

# WIRE
python inr_ct.py --arch wire --method raytracing --lr 1e-4 --iters 100000 --ray_batch 512 $D
python inr_ct.py --arch wire --method gradapprox --data_term ls  --lr 1e-3 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch wire --method gradapprox --data_term fls --lr 1e-3 --iters 1000 --eval_every 10 $D
python inr_ct.py --arch wire --method admm_ls  --mu 100 --lr 5e-3 --inner 1000 --outer 100 $D
python inr_ct.py --arch wire --method admm_fls --mu 3   --lr 5e-3 --inner 1000 --outer 100 $D
```

### Number of views

Hash Encoding, ADMM-FLS and ray tracing with 4096 rays per iteration and
100,000 iterations, for 60, 120, 200 and 400 views. For 120 views, ADMM-FLS
uses the settings of the run above.

```bash
python inr_ct.py --arch hash --method raytracing --lr 1e-3 --iters 100000 --ray_batch 4096 \
    --data walnut_data.npz --gpu 0 --track_memory

for V in 60 200 400; do
    D="--data walnut_data_${V}views.npz --num_views $V --gpu 0 --track_memory"
    python inr_ct.py --arch hash --method admm_fls --mu 3 --lr 1e-3 --inner 100 --outer 400 $D
    python inr_ct.py --arch hash --method raytracing --lr 1e-3 --iters 100000 --ray_batch 4096 $D
done
```

### Minibatch size of the gradient approximation

Hash Encoding with the FLS loss for USF 128, 256, 512 and 1024, five seeds
each, and the full gradient.

```bash
G="--arch hash --method gradapprox --data_term fls --lr 1e-3 --iters 3000 --eval_every 10"
D="--data walnut_data.npz --gpu 0 --track_memory"

for USF in 128 256 512 1024; do
    for SEED in 1 2 3 4 5; do
        python inr_ct.py $G --usf $USF --seed $SEED $D --out_dir results/gradapprox_usf${USF}_seed${SEED}
    done
done

python inr_ct_fullgrad.py $G $D --out_dir results/gradapprox_full_gradient
```

### Chicken bone, 30 views

FFN with depth 8, width 256 and 128 frequencies, without the nonnegativity
constraint. Hash Encoding with the walnut settings, resolutions from 16 to 512
and the nonnegativity constraint. ADMM-FLS uses USF 4096 and
`--memory_efficient`.

```bash
D="--data chicken_data_30views.npz --gpu 0 --track_memory --z_cut 240 --z_cut_top 37 --r_margin 0"
FFN="--arch ffn --depth 8 --width 256 --num_features 128"
HASHENC="--arch hash --max_resolution 512 --nonneg"
ADMM="--method admm_fls --mu 3 --lr 1e-3 --inner 100 --outer 100 --usf 4096 --memory_efficient"
RAY="--method raytracing --lr 1e-3 --iters 50000"

python inr_ct.py $FFN $ADMM $D --out_dir results/chicken_ffn_admm_fls
python inr_ct.py $FFN $RAY --ray_batch 1024 $D --out_dir results/chicken_ffn_raytracing
python inr_ct.py $HASHENC $ADMM $D --out_dir results/chicken_hash_admm_fls
python inr_ct.py $HASHENC $RAY --ray_batch 6144 $D --out_dir results/chicken_hash_raytracing
```

### Memory versus volume size

Peak GPU memory of direct auto-differentiation, the gradient approximation and
ADMM for Hash Encoding at three volume sizes: the LEAP volume scale is 6.0, 3.0
and 1.536 (the walnut archive). The archives of the two smaller volumes have
the same projections and zeros as the reference volume, so the MSE of these
runs has no meaning.

```bash
python - <<'EOF'
import numpy as np
from leapctype import tomographicModels
from inr_ct import setup_geometry

data = np.load("walnut_data.npz", allow_pickle=True)
for scale, name in ((6.0, "walnut_data_s6p0.npz"), (3.0, "walnut_data_s3p0.npz")):
    dims = setup_geometry(tomographicModels(), data["geom"].item(), scale)
    np.savez(name, x0=np.zeros(dims, dtype=np.float32), y=data["y"], geom=data["geom"],
             vol=np.array({"scale_factor": scale}, dtype=object))
    print(name, dims)
EOF

for A in walnut_data_s6p0 walnut_data_s3p0 walnut_data; do
    python memtest_autodiff.py --data $A.npz --out_dir results/mem_autodiff_$A
    python inr_ct.py --arch hash --method gradapprox --data_term fls --iters 30 --eval_every 10 \
        --data $A.npz --track_memory --mem_period 1 --out_dir results/mem_gradapprox_$A
    python inr_ct.py --arch hash --method admm_fls --inner 100 --outer 3 \
        --data $A.npz --track_memory --mem_period 1 --out_dir results/mem_admm_fls_$A
done
```

## Output files

Each run of `inr_ct.py` writes

- `network.pt`: the network weights.
- `metrics.npz`: the metrics below, with `iters` (iterations completed, outer
  iterations for ADMM) and `times` (training time in seconds). The first entry
  is the untrained network. With `--track_memory`, `peak_mem_mb` is the peak
  GPU memory of the process in MiB, as reported by `nvidia-smi`.
- `config.json`: the settings of the run.

| Key | Quantity |
|---|---|
| `image_mse_masked` | MSE between x and the reference volume in the evaluation region |
| `image_mse` | the same over the whole volume |
| `q_mse_masked`, `q_mse` | the same for q (ADMM only) |
| `x_q_mse` | MSE between x and q in the evaluation region (ADMM only) |
| `data_mse` | value of the data loss; for ray tracing, of the current minibatch |

For ray tracing and the gradient approximation, x is the network evaluated on
the voxel grid, and the paper reports `image_mse_masked`. For ADMM, q is the
network evaluated on the voxel grid and x is the auxiliary volume, and the
paper reports `q_mse_masked`.

The training time does not include the metric evaluations: the clock is
stopped during them.

The reconstructed volume is not saved by default. To compute it from the saved
network, with the archive that was used for the run:

```bash
RUN=results/final_TCI_walnut120views_wire_admm_fls_mu3_cgls5_in1000_out100_lr0p005_d4_w256
python render_from_weights.py --checkpoint $RUN/network.pt --data walnut_data.npz --gpu 0 \
    --out $RUN/reconstruction.npy
```

For ADMM this gives q. `--save_volume` saves x at the end of the run instead.
