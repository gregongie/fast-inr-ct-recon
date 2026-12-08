#!/usr/bin/env python
"""Prepare the chicken-bone cone-beam CT dataset into a single ``.npz`` file.

Produces the same archive format as ``prepare_walnut_data.py``, so
``inr_ct.py`` runs on it unchanged.

Dataset: ``20220811_chicken_bone_dose_100`` (Industrial Mathematics Computed
Tomography Laboratory, University of Helsinki): 361 projections over 360
degrees in 1-degree steps (the last one repeats the first and is dropped),
Hamamatsu C7942CA-22 flat panel with 2368 x 2240 pixels of 0.05 mm,
source-origin distance 210.66 mm, source-detector distance 553.74 mm. The
acquisition parameters are read from the ``*_.txt`` file shipped with the
scan. The raw data is not redistributed with this code. Download it from:

    A. Meaney, "Cone-Beam Computed Tomography Dataset of a Chicken Bone Imaged
    at 4 Different Dose Levels", Zenodo (2022).
    https://doi.org/10.5281/zenodo.6990764   (20220811_chicken_bone_dose_100.zip)

Preprocessing of every projection (this is where the chicken-bone pipeline
differs from the walnut one):

* center-of-rotation correction: the raw image is rolled by ``COR_SHIFT``
  (-4) pixels along the detector columns;
* 2 x 2 pixel averaging -> 1184 x 1120 pixels of 0.1 mm;
* flat-field normalization by the mean of the 64 x 64 top-left background
  patch (no separate flat/dark fields), then ``-log``.

Geometry: LEAP cone-beam with the detector center at ``(numRows - 1) / 2,
(numCols - 1) / 2`` (stored in the archive as ``centerRow`` / ``centerCol``)
and the LEAP default volume with scale 1.2.

Usage
-----
    python prepare_chicken_data.py \
        --data_dir /path/to/20220811_chicken_bone_dose_100 \
        --gt_path  baselines_chicken/cgls_full.npy \
        --out      chicken_data_30views.npz --undersampling_factor 12

The ground truth (``--gt_path``) is the full-view CGLS reconstruction produced
by ``make_baselines_chicken.py``; it is used only to report reconstruction
error and never enters training.
"""

import os
import argparse
import configparser

import numpy as np
import imageio.v2 as imageio

from leapctype import tomographicModels


# --- fixed settings for the chicken-bone scan ---------------------------------------
PROJECT = "20220811_chicken_bone_dose_100_"   # file-name prefix of the scan
DOWNSAMPLE = 2            # 2 x 2 detector pixel averaging
COR_SHIFT = -4            # center-of-rotation correction (raw pixels, columns)
BACKGROUND_PATCH = 64     # top-left patch (averaged pixels) used as the flat field
SCALE_FACTOR = 1.2        # LEAP default-volume scale
RAMP_FILTER = 10


def read_acquisition(data_dir):
    """Read the scan parameters from the ``*_.txt`` parameter file."""
    params = configparser.ConfigParser()
    params.read(os.path.join(data_dir, PROJECT + ".txt"))
    return dict(
        num_images=int(params["ACQUISITION"]["NumberImages"]),
        angle_first=float(params["ACQUISITION"]["AngleFirst"]),
        angle_interval=float(params["ACQUISITION"]["AngleInterval"]),
        pixel_size_raw=float(params["DETECTOR"]["PixelSize"]),
        sod=float(params["GEOMETRY"]["DistanceSourceOrigin"]),
        sdd=float(params["GEOMETRY"]["DistanceSourceDetector"]),
    )


def load_projections(data_dir):
    """Load and preprocess the full projection stack.

    Returns ``(g, angles, acq)`` with ``g`` of shape
    ``(num_images - 1, numRows, numCols)`` (the duplicated last projection is
    dropped), the projection angles in degrees, and the acquisition
    parameters with the averaged detector size added.
    """
    acq = read_acquisition(data_dir)
    first = np.asarray(imageio.imread(os.path.join(data_dir, PROJECT + "0001.tif")))
    rows_raw, cols_raw = first.shape
    num_rows = rows_raw // DOWNSAMPLE
    num_cols = cols_raw // DOWNSAMPLE
    acq.update(num_rows=num_rows, num_cols=num_cols,
               pixel_size=acq["pixel_size_raw"] * DOWNSAMPLE)

    num_images = acq["num_images"]
    g = np.empty((num_images, num_rows, num_cols), dtype=np.float32)
    for i in range(num_images):
        I = np.asarray(imageio.imread(
            os.path.join(data_dir, PROJECT + str(i + 1).zfill(4) + ".tif")), dtype=np.float32)
        I = np.roll(I, shift=COR_SHIFT, axis=1)
        I = I.reshape(num_rows, DOWNSAMPLE, num_cols, DOWNSAMPLE).mean(axis=(1, 3), dtype=np.float32)
        background = I[0:BACKGROUND_PATCH, 0:BACKGROUND_PATCH]
        I = -np.log(np.maximum(I / np.mean(background), 1.0e-6))
        g[i] = I
    g = np.ascontiguousarray(g[:-1], dtype=np.float32)     # drop the duplicated last projection

    num_angles = num_images - 1
    angles = (acq["angle_first"] + np.arange(num_angles, dtype=np.float32) * acq["angle_interval"]
              ).astype(np.float32)
    return g, angles, acq


def set_geometry(leapct, acq, angles):
    """Configure the LEAP cone-beam projector and the reconstruction volume."""
    num_rows, num_cols = acq["num_rows"], acq["num_cols"]
    leapct.set_conebeam(
        len(angles), num_rows, num_cols, acq["pixel_size"], acq["pixel_size"],
        0.5 * (num_rows - 1), 0.5 * (num_cols - 1), angles, acq["sod"], acq["sdd"],
    )
    leapct.set_default_volume(SCALE_FACTOR)
    leapct.set_rampFilter(RAMP_FILTER)
    return tuple(int(d) for d in leapct.get_volume_dim())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True,
                        help="folder with the *_.txt parameter file and the projection tifs")
    parser.add_argument("--gt_path", required=True,
                        help="ground-truth volume (.npy), full-view CGLS reconstruction")
    parser.add_argument("--out", default="chicken_data.npz", help="output archive path")
    parser.add_argument("--undersampling_factor", type=int, default=12,
                        help="keep every k-th projection (12 -> 30 views)")
    args = parser.parse_args()

    leapct = tomographicModels()

    g, angles, acq = load_projections(args.data_dir)
    print(f"full-view projections: {g.shape}")

    keep = list(range(0, g.shape[0], args.undersampling_factor))
    g = np.ascontiguousarray(g[keep])
    angles = np.ascontiguousarray(angles[keep])
    dims = set_geometry(leapct, acq, angles)

    x0 = np.load(args.gt_path).astype(np.float32)
    if tuple(x0.shape) != dims:
        raise ValueError(f"ground-truth shape {x0.shape} does not match the volume {dims}")

    geom = {
        "numAngles": g.shape[0],
        "numRows": acq["num_rows"],
        "numCols": acq["num_cols"],
        "pixelSize": acq["pixel_size"],
        "sod": acq["sod"],
        "sdd": acq["sdd"],
        "angles": angles.astype(np.float32),
        "centerRow": 0.5 * (acq["num_rows"] - 1),
        "centerCol": 0.5 * (acq["num_cols"] - 1),
    }
    vol = {"scale_factor": SCALE_FACTOR}

    np.savez(args.out, x0=x0, y=g.astype(np.float32),
             geom=np.array(geom, dtype=object), vol=np.array(vol, dtype=object))
    print(f"wrote {args.out}: sinogram {g.shape}, volume {x0.shape}")


if __name__ == "__main__":
    main()
