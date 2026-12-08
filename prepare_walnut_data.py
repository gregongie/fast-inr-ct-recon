#!/usr/bin/env python
"""Prepare the Walnut #1 cone-beam CT dataset into a single ``.npz`` file.

The reconstruction experiments in ``inr_ct.py`` expect a single archive that
bundles the ground-truth volume, the undersampled sinogram, and the scan
geometry. This script builds that archive from the publicly available raw
projection data.

The raw Walnut dataset is not redistributed with this code. Download it from:

    Der Sarkissian et al., "A cone-beam X-ray computed tomography data
    collection designed for machine learning", Sci. Data 6, 215 (2019).
    https://doi.org/10.5281/zenodo.2686726   (Walnut1)

After downloading, point ``--data_dir`` at the folder that contains the
projections (``scan_*.tif``), ``scan_geom_corrected.geom`` and the flat/dark
fields (``io000000.tif``, ``io000001.tif``, ``di000000.tif``).

Usage
-----
    python prepare_walnut_data.py \
        --data_dir /path/to/Walnut1/Projections/tubeV2 \
        --gt_path  baselines/cgls_full.npy \
        --out      walnut_data.npz

The ground truth (``--gt_path``) is the full-view CGLS reconstruction produced
by ``make_baselines.py``; it is used only to report reconstruction error and
never enters training.
"""

import os
import argparse

import numpy as np
import imageio.v2 as imageio

from leapctype import tomographicModels


# --- fixed acquisition constants for the Walnut1 tubeV2 scan --------------------
NUM_ANGLES_FULL = 1200          # projections in the full scan
NUM_ROWS = 972                  # detector rows
NUM_COLS = 768                  # detector columns
PIXEL_SIZE = 0.149600           # detector pixel size [mm]
SOD = 66.010880                 # source-to-object distance [mm]
SDD = 199.011551                # source-to-detector distance [mm]
FOV_DIAMETER = 0.049620 * NUM_COLS
RAMP_FILTER = 10
SCALE_FACTOR = 1.536            # volume scale: yields a 633 x 500 x 500 grid


def build_sinogram(leapct, data_dir, undersampling_factor):
    """Load, flat-field, and undersample the raw Walnut projections."""
    # the geometry file is read only to check that the scan folder is complete;
    # the projection angles are uniform over 360 degrees
    geom = np.genfromtxt(
        os.path.join(data_dir, "scan_geom_corrected.geom"), dtype=np.float32
    )
    _ = geom

    angles_full = leapct.setAngleArray(NUM_ANGLES_FULL, 360.0)
    leapct.set_conebeam(
        NUM_ANGLES_FULL, NUM_ROWS, NUM_COLS, PIXEL_SIZE, PIXEL_SIZE,
        NUM_ROWS / 2, NUM_COLS / 2, angles_full, SOD, SDD,
    )
    leapct.set_default_volume(SCALE_FACTOR)

    dark = np.asarray(imageio.imread(os.path.join(data_dir, "di000000.tif")))
    flat = 0.5 * (
        np.asarray(imageio.imread(os.path.join(data_dir, "io000000.tif")))
        + np.asarray(imageio.imread(os.path.join(data_dir, "io000001.tif")))
    )

    g = leapct.load_projections(os.path.join(data_dir, "scan.tif"))
    g = (g - dark) / (flat - dark)          # flat-field normalization
    g = -np.log(g)                          # linear attenuation

    g = np.transpose(g, (0, 2, 1))
    g = np.flip(g, axis=1)
    g = np.ascontiguousarray(g, dtype=np.float32)

    leapct.set_diameterFOV(FOV_DIAMETER)
    leapct.set_rampFilter(RAMP_FILTER)

    g = g[:-1]                              # drop the duplicated last projection

    # undersample to the sparse-view sinogram used for reconstruction
    keep = list(range(0, NUM_ANGLES_FULL, undersampling_factor))
    g = g[keep]
    angles_sparse = angles_full[keep]
    return g, angles_sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="folder with scan.tif, geom, and flat/dark fields")
    parser.add_argument("--gt_path", required=True,
                        help="ground-truth volume (.npy), full-view reconstruction")
    parser.add_argument("--out", default="walnut_data.npz",
                        help="output archive path")
    parser.add_argument("--undersampling_factor", type=int, default=10,
                        help="keep every k-th projection (10 -> 120 views)")
    args = parser.parse_args()

    leapct = tomographicModels()

    sinogram, angles = build_sinogram(leapct, args.data_dir, args.undersampling_factor)
    num_angles = sinogram.shape[0]

    x0 = np.load(args.gt_path).astype(np.float32)

    geom = {
        "numAngles": num_angles,
        "numRows": NUM_ROWS,
        "numCols": NUM_COLS,
        "pixelSize": PIXEL_SIZE,
        "sod": SOD,
        "sdd": SDD,
        "angles": angles.astype(np.float32),
    }
    vol = {"scale_factor": SCALE_FACTOR}

    np.savez(
        args.out,
        x0=x0,
        y=sinogram.astype(np.float32),
        geom=np.array(geom, dtype=object),
        vol=np.array(vol, dtype=object),
    )
    print(f"wrote {args.out}: sinogram {sinogram.shape}, volume {x0.shape}")


if __name__ == "__main__":
    main()
