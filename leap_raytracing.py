"""
leap_raytracing.py
==================

A lightweight PyTorch "compatibility layer" for LEAP that turns a LEAP
cone-beam geometry into a differentiable *ray-tracing* projector for implicit
neural representations (INRs).

Motivation
----------
The usual way to forward-project an INR with LEAP is to evaluate the INR on a
dense voxel grid and then apply LEAP's (voxel-based) projection operator.  An
alternative, "gridless" model directly approximates each ray integral by
sampling the INR at uniformly spaced points along the ray and summing.  This
module builds that ray-tracing projector *automatically* from a LEAP cone-beam
geometry, so the two models can be compared on identical geometry.

Given a configured LEAP model (``leapct``, e.g. ``proj.leapct`` from
``leaptorch.Projector``), you get a callable::

    R = ConebeamRayTracer(leapct)
    z = R(inr, ind)          # ray-traced projections at sinogram indices `ind`

where ``inr`` is a function handle mapping normalized coordinates of shape
``(M, 3)`` to attenuation values of shape ``(M,)`` or ``(M, 1)``.

Geometry (derived directly from LEAP's documented cone-beam operator)
---------------------------------------------------------------------
LEAP places the origin at the center of rotation.  With

    theta(phi)      = ( cos phi,  sin phi, 0)
    theta_perp(phi) = (-sin phi,  cos phi, 0)
    zhat            = ( 0,        0,       1)

and, for detector column ``c`` and row ``r``,

    s = (c - centerCol) * pixelWidth       # column position on detector (mm)
    t = (r - centerRow) * pixelHeight       # row    position on detector (mm)

the source and (source->detector) ray direction for angle ``phi`` are

    source    = sod*theta - tau*theta_perp
    direction = -sdd*theta + s*theta_perp + t*zhat

(The ``tau`` offset cancels in the direction, so it only shifts the source.)
This is read straight off LEAP's ``set_conebeam`` forward-projection formula.

IMPORTANT (LEAP axis convention): LEAP's *actual* forward projector ``P`` is
transposed in-plane relative to the documented formula above -- its detector
column axis follows the volume's +x (array ``ix``) and its ray/depth axis
follows +y.  By default (``leap_transpose=True``) we build the rays in this
array frame (equivalently ``theta=(sin, -cos, 0)``, ``theta_perp=(cos, sin,
0)``) so that a sinogram index ``(view, row, col)`` matches the ray LEAP's ``P``
integrates -- essential when comparing against an INR trained with ``P``.

Coordinate conventions
-----------------------
INRs here take *normalized* coordinates, not physical mm.  The physical ->
normalized affine map and the axis ordering are configurable:

* ``coord_range``  : ``(-1, 1)`` (default) or ``(0, 1)``.
* ``coord_order``  : ``'zyx'`` (default, matches the ``get_mgrid`` convention in
  ``forbild_inr_exp.ipynb``) or ``'xyz'``.
* ``normalization``: how the physical volume box maps onto ``coord_range``.
  ``'match_grid'`` (default) reproduces the notebook's ``get_mgrid`` exactly:
  the *largest* voxel dimension spans the full range and the others are scaled
  proportionally (aspect-ratio preserving).  ``'per_axis'`` maps each axis'
  voxel extent onto the full range independently (a cube in normalized space).

Only circular cone-beam geometries are supported (flat or curved detector,
including ``tau``).  Helical scans and modular-beam geometries are not.

Author: Greg Ongie & Claude Code. 
"""

import math
from typing import Callable, Optional, Sequence, Tuple, Union

import torch


# --------------------------------------------------------------------------- #
#  Small helpers                                                              #
# --------------------------------------------------------------------------- #
def _axis_permutation(coord_order: str) -> Tuple[int, int, int]:
    """Return the column permutation taking an (x, y, z) triple to `coord_order`."""
    coord_order = coord_order.lower()
    lut = {"x": 0, "y": 1, "z": 2}
    if sorted(coord_order) != ["x", "y", "z"]:
        raise ValueError(f"coord_order must be a permutation of 'xyz', got {coord_order!r}")
    return tuple(lut[c] for c in coord_order)


# --------------------------------------------------------------------------- #
#  Main class                                                                 #
# --------------------------------------------------------------------------- #
class ConebeamRayTracer:
    r"""Differentiable ray-tracing forward projector for an INR on a LEAP geometry.

    Parameters
    ----------
    leapct :
        A configured LEAP ``tomographicModels`` instance (e.g. ``proj.leapct``).
        Its cone-beam geometry *and* volume must already be set (as in the
        notebook: ``set_conebeam(...)`` followed by ``set_default_volume()``).
    n_samples : int, optional
        Number of INR evaluations per ray.  If ``None``, a geometry-based default
        is used: roughly one sample per voxel along the *longest chord that fits
        in the integration domain*.  For ``fov='cylinder'`` that chord is the FOV
        diameter (``ceil(hypot(2*rFOV, numZ*voxelHeight) / min(voxelWidth,
        voxelHeight))``); for ``fov='box'`` it is the box diagonal.  The cylinder
        default is smaller (cheaper) since no ray can span the box corners.
    coord_range : (float, float)
        Target range of the normalized INR coordinates.  ``(-1, 1)`` or ``(0, 1)``.
    coord_order : str
        Axis order of the coordinates fed to the INR: ``'zyx'`` (default) or
        ``'xyz'`` (any permutation of ``'xyz'`` is accepted).
    normalization : str or dict
        Physical -> normalized mapping.  ``'match_grid'`` (default) or
        ``'per_axis'`` (see module docstring).  Alternatively pass a dict
        ``{'center': (cx, cy, cz), 'half_extent': (hx, hy, hz)}`` (in mm, xyz
        order) to specify the map explicitly; a physical point ``p`` maps to
        ``(p - center) / half_extent`` before being rescaled to ``coord_range``.
    fov : str
        Integration domain along each ray.  ``'cylinder'`` (default) restricts
        sampling to LEAP's cylindrical field of view (``get_diameterFOV``)
        intersected with the z-slab, so the INR is never evaluated outside the
        reconstructable FOV (matches LEAP's ``windowFOV`` convention and avoids
        wasted/ill-posed samples in the box corners).  ``'box'`` uses the full
        rectangular volume bounding box instead -- this is the domain LEAP's
        voxel projector ``P`` actually integrates over, so use it for an exact
        match to ``P`` (the two agree except in the box corners).
    chunk : int, optional
        Maximum number of rays evaluated through the INR at once (bounds peak
        memory: peak points ~= ``chunk * n_samples``).  If ``None``, chosen so
        that ``chunk * n_samples ~= 4_194_304``.  Only affects memory/speed, not
        results.
    device, dtype :
        Device/dtype for the cached geometry tensors.  Default: inferred from
        ``leapct`` GPU setting / ``torch.float32``.
    leap_transpose : bool
        If ``True`` (default), build rays in LEAP's *actual* in-plane frame,
        which is transposed (rotated -90 deg) relative to LEAP's documented
        ``theta(phi)=(cos,sin)`` formula.  This is required for the ray tracer to
        reproduce LEAP's voxel projector ``P`` (and hence to be comparable to an
        INR trained against ``P``); verified to corr ~= 0.9999 vs ``P``.  Set to
        ``False`` only if you want the literal documented geometry.

    Call
    ----
    ``z = tracer(inr, ind)`` where ``ind`` selects which sinogram pixels to
    project:

    * ``ind is None``      -> **all** rays; returns shape ``(numAngles, numRows, numCols)``.
    * ``ind`` an ``int``   -> a **single view**; returns shape ``(numRows, numCols)``.
    * ``ind`` a LongTensor -> those **flat** sinogram indices
      (``view*numRows*numCols + row*numCols + col``); returns ``ind.shape``.

    Helper index generators are provided: :meth:`all_indices`,
    :meth:`view_indices`, and :meth:`random_indices`.
    """

    # ---- construction ---------------------------------------------------- #
    def __init__(
        self,
        leapct,
        n_samples: Optional[int] = None,
        coord_range: Tuple[float, float] = (-1.0, 1.0),
        coord_order: str = "zyx",
        normalization: Union[str, dict] = "match_grid",
        fov: str = "cylinder",
        chunk: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        leap_transpose: bool = True,
    ):
        geom = leapct.get_geometry()
        if geom not in ("CONE", "CONE-PARALLEL"):
            raise ValueError(
                f"ConebeamRayTracer only supports cone-beam geometries, got {geom!r}."
            )
        if abs(float(leapct.get_helicalPitch())) > 0.0:
            raise NotImplementedError("Helical cone-beam is not supported.")

        self.leapct = leapct
        self.dtype = dtype
        if device is None:
            # leapct (tomographicModels) does not expose its device; fall back to
            # CUDA when available. Pass `device=...` explicitly to be certain.
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = torch.device(device)

        # --- pull geometry from LEAP ------------------------------------- #
        self.numAngles = int(leapct.get_numAngles())
        self.numRows = int(leapct.get_numRows())
        self.numCols = int(leapct.get_numCols())
        self.sod = float(leapct.get_sod())
        self.sdd = float(leapct.get_sdd())
        self.tau = float(leapct.get_tau())
        self.pixelWidth = float(leapct.get_pixelWidth())
        self.pixelHeight = float(leapct.get_pixelHeight())
        self.centerRow = float(leapct.get_centerRow())
        self.centerCol = float(leapct.get_centerCol())
        self.curved = (geom == "CONE") and self._is_curved(leapct)

        # --- volume geometry --------------------------------------------- #
        self.numX = int(leapct.get_numX())
        self.numY = int(leapct.get_numY())
        self.numZ = int(leapct.get_numZ())
        self.voxelWidth = float(leapct.get_voxelWidth())
        self.voxelHeight = float(leapct.get_voxelHeight())
        self.offsetX = float(leapct.get_offsetX())
        self.offsetY = float(leapct.get_offsetY())
        # z is centered on get_z0()..; center of z-grid:
        self.offsetZ = float(leapct.get_offsetZ())

        if self.numX <= 0 or self.numZ <= 0:
            raise ValueError("Volume is not set; call leapct.set_default_volume() first.")

        self.coord_range = (float(coord_range[0]), float(coord_range[1]))
        self.coord_perm = _axis_permutation(coord_order)
        self.coord_order = coord_order.lower()
        self.leap_transpose = bool(leap_transpose)
        self.fov = fov.lower()
        if self.fov not in ("box", "cylinder"):
            raise ValueError("fov must be 'box' or 'cylinder'.")

        self._build_geometry_tensors()
        self._build_normalization(normalization)
        self._build_fov()

        # --- ray sampling ------------------------------------------------- #
        # Default: ~1 sample per voxel along the LONGEST chord that fits in the
        # integration domain.  For fov='cylinder' the longest ray spans the FOV
        # diameter (2*fov_radius), NOT the box diagonal -- so this is smaller
        # (and cheaper) than the box-diagonal estimate whenever the FOV is
        # inscribed in the volume.
        if n_samples is None:
            if self.fov == "cylinder":
                in_plane = 2.0 * self.fov_radius
            else:
                in_plane = math.hypot(self.numX * self.voxelWidth, self.numY * self.voxelWidth)
            max_chord = math.hypot(in_plane, self.numZ * self.voxelHeight)
            min_voxel = min(self.voxelWidth, self.voxelHeight)
            n_samples = int(math.ceil(max_chord / min_voxel))
        self.n_samples = int(n_samples)

        if chunk is None:
            chunk = max(1, (1 << 22) // self.n_samples)
        self.chunk = int(chunk)

    # ---- geometry tensors ------------------------------------------------ #
    @staticmethod
    def _is_curved(leapct) -> bool:
        # LEAP defaults to flat detectors.
        fn = getattr(leapct, "get_detectorType", None)
        if fn is not None:
            try:
                return str(fn()).upper() == "CURVED"
            except Exception:
                pass
        return False

    def _build_geometry_tensors(self):
        dev, dt = self.device, self.dtype
        phis_deg = torch.as_tensor(self.leapct.get_angles(), device=dev, dtype=dt)
        phis = phis_deg * (math.pi / 180.0)
        cos, sin = torch.cos(phis), torch.sin(phis)
        zeros = torch.zeros_like(cos)
        # theta(phi), theta_perp(phi): (A, 3) in the volume's (x_samples, y_samples)
        # physical frame.
        #
        # LEAP's *documented* cone-beam operator uses theta=(cos, sin, 0),
        # perp=(-sin, cos, 0).  However, its actual forward projector P is
        # transposed in-plane relative to that convention: empirically (verified
        # with single-voxel markers, see diagnostic_geometry.py) P's detector
        # *column* axis follows the volume's +x (array ix) and its ray/depth axis
        # follows +y.  Equivalently, the rays P integrates are, in the volume's
        # own physical frame, rotated by -90 deg from the documented formula.
        # We build the rays in this array frame so that ray tracing reproduces P
        # (a full 8-way dihedral sweep, diagnostic_v2.py, selects exactly this
        # transform: corr ~= 0.9999 vs P at multiple views).  Pass
        # leap_transpose=False to use the literal documented geometry instead.
        if self.leap_transpose:
            self.theta = torch.stack([sin, -cos, zeros], dim=1)
            self.perp = torch.stack([cos, sin, zeros], dim=1)
        else:
            self.theta = torch.stack([cos, sin, zeros], dim=1)
            self.perp = torch.stack([-sin, cos, zeros], dim=1)
        self.zhat = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=dt)
        # source per view: sod*theta - tau*perp  (helical z-offset assumed 0)
        self.src = self.sod * self.theta - self.tau * self.perp  # (A, 3)
        # detector column/row physical positions
        cols = torch.arange(self.numCols, device=dev, dtype=dt)
        rows = torch.arange(self.numRows, device=dev, dtype=dt)
        self.s_of_col = (cols - self.centerCol) * self.pixelWidth   # (C,)
        self.t_of_row = (rows - self.centerRow) * self.pixelHeight  # (R,)
        if self.curved:
            # curved detector: column index -> angle alpha; column direction on
            # the arc is (sin alpha)*(-theta rotated)... handled in _ray_dirs.
            self.col_alpha = (cols - self.centerCol) * math.atan(self.pixelWidth / self.sdd)

    def _build_normalization(self, normalization):
        # Build center (mm) and half_extent (mm) in xyz such that
        #   c_[-1,1] = (p - center) / half_extent
        spacing = torch.tensor(
            [self.voxelWidth, self.voxelWidth, self.voxelHeight], device=self.device, dtype=self.dtype
        )
        nvox = torch.tensor([self.numX, self.numY, self.numZ], device=self.device, dtype=self.dtype)
        center = torch.tensor(
            [self.offsetX, self.offsetY, self.offsetZ], device=self.device, dtype=self.dtype
        )

        if isinstance(normalization, dict):
            center = torch.as_tensor(normalization["center"], device=self.device, dtype=self.dtype)
            half = torch.as_tensor(normalization["half_extent"], device=self.device, dtype=self.dtype)
        elif normalization == "per_axis":
            # each axis' voxel-center extent -> full range
            half = 0.5 * (nvox - 1.0) * spacing
        elif normalization == "match_grid":
            # reproduce get_mgrid: largest voxel dimension -> full range,
            # others scaled proportionally (aspect-ratio preserving).
            maxN = float(max(self.numX, self.numY, self.numZ))
            half = (maxN / nvox) * 0.5 * (nvox - 1.0) * spacing
        else:
            raise ValueError(f"Unknown normalization {normalization!r}.")

        self.norm_center = center           # (3,) xyz
        self.norm_half = half               # (3,) xyz

    def _build_fov(self):
        # Physical volume bounding box (full voxel support), xyz.
        half_box = 0.5 * torch.tensor(
            [self.numX * self.voxelWidth, self.numY * self.voxelWidth, self.numZ * self.voxelHeight],
            device=self.device,
            dtype=self.dtype,
        )
        center = torch.tensor(
            [self.offsetX, self.offsetY, self.offsetZ], device=self.device, dtype=self.dtype
        )
        self.box_lo = center - half_box
        self.box_hi = center + half_box
        # cylinder radius from LEAP's FOV diameter
        try:
            self.fov_radius = 0.5 * float(self.leapct.get_diameterFOV())
        except Exception:
            self.fov_radius = float(min(half_box[0], half_box[1]))

    # ------------------------------------------------------------------ #
    #  Index helpers                                                      #
    # ------------------------------------------------------------------ #
    @property
    def num_rays(self) -> int:
        return self.numAngles * self.numRows * self.numCols

    def all_indices(self) -> torch.Tensor:
        """Flat indices of every ray in the sinogram (shape ``(num_rays,)``)."""
        return torch.arange(self.num_rays, device=self.device, dtype=torch.long)

    def view_indices(self, iview: int) -> torch.Tensor:
        """Flat indices of all rays in view ``iview`` (shape ``(numRows*numCols,)``)."""
        if not (0 <= iview < self.numAngles):
            raise IndexError(f"view {iview} out of range [0, {self.numAngles}).")
        per_view = self.numRows * self.numCols
        start = iview * per_view
        return torch.arange(start, start + per_view, device=self.device, dtype=torch.long)

    def random_indices(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """``n`` flat indices drawn uniformly at random (with replacement)."""
        return torch.randint(
            self.num_rays, (int(n),), device=self.device, dtype=torch.long, generator=generator
        )

    # ------------------------------------------------------------------ #
    #  Core ray math                                                      #
    # ------------------------------------------------------------------ #
    def _decode(self, flat: torch.Tensor):
        per_view = self.numRows * self.numCols
        iphi = flat // per_view
        rem = flat - iphi * per_view
        irow = rem // self.numCols
        icol = rem - irow * self.numCols
        return iphi, irow, icol

    def _rays(self, flat: torch.Tensor):
        """Return (source, unit_direction) in physical mm, shapes (K,3)."""
        iphi, irow, icol = self._decode(flat)
        theta = self.theta[iphi]          # (K,3)
        perp = self.perp[iphi]            # (K,3)
        src = self.src[iphi]              # (K,3)
        s = self.s_of_col[icol]           # (K,)
        t = self.t_of_row[irow]           # (K,)
        if self.curved:
            # curved detector: detector point lies on an arc of radius sdd about
            # the source; column offset is an angle alpha.
            alpha = self.col_alpha[icol]
            # direction (unnormalized): -sdd*cos(a)*theta + sdd*sin(a)*perp + t*zhat
            direction = (
                (-self.sdd * torch.cos(alpha)).unsqueeze(1) * theta
                + (self.sdd * torch.sin(alpha)).unsqueeze(1) * perp
                + t.unsqueeze(1) * self.zhat
            )
        else:
            direction = (
                -self.sdd * theta
                + s.unsqueeze(1) * perp
                + t.unsqueeze(1) * self.zhat
            )
        direction = direction / torch.linalg.norm(direction, dim=1, keepdim=True)
        return src, direction

    def _ray_box(self, src: torch.Tensor, direction: torch.Tensor):
        """Slab intersection with the axis-aligned volume box. Returns (tnear, tfar)."""
        inv = 1.0 / direction                                   # inf where dir==0 (ok)
        t0 = (self.box_lo - src) * inv
        t1 = (self.box_hi - src) * inv
        tmin = torch.minimum(t0, t1)
        tmax = torch.maximum(t0, t1)
        tnear = tmin.amax(dim=1).clamp_min(0.0)
        tfar = tmax.amin(dim=1)
        return tnear, tfar

    def _ray_cylinder(self, src: torch.Tensor, direction: torch.Tensor):
        """Intersection with cylinder (radius fov_radius) ∩ z-slab. Returns (tnear, tfar)."""
        sx, sy = src[:, 0], src[:, 1]
        dx, dy = direction[:, 0], direction[:, 1]
        a = dx * dx + dy * dy
        b = 2.0 * (sx * dx + sy * dy)
        c = sx * sx + sy * sy - self.fov_radius**2
        disc = b * b - 4.0 * a * c
        hit = disc > 0.0
        sqrt_disc = torch.sqrt(disc.clamp_min(0.0))
        a_safe = a.clamp_min(1e-12)
        tc0 = (-b - sqrt_disc) / (2.0 * a_safe)
        tc1 = (-b + sqrt_disc) / (2.0 * a_safe)
        cyl_lo = torch.minimum(tc0, tc1)
        cyl_hi = torch.maximum(tc0, tc1)
        # z-slab
        dz = direction[:, 2]
        invz = 1.0 / dz
        tz0 = (self.box_lo[2] - src[:, 2]) * invz
        tz1 = (self.box_hi[2] - src[:, 2]) * invz
        z_lo = torch.minimum(tz0, tz1)
        z_hi = torch.maximum(tz0, tz1)
        tnear = torch.maximum(cyl_lo, z_lo).clamp_min(0.0)
        tfar = torch.minimum(cyl_hi, z_hi)
        tfar = torch.where(hit, tfar, tnear - 1.0)   # force empty interval on a miss
        return tnear, tfar

    def _to_normalized(self, pts_xyz: torch.Tensor) -> torch.Tensor:
        """Map physical (…,3) xyz points to normalized INR coordinates."""
        c = (pts_xyz - self.norm_center) / self.norm_half        # in [-1,1] frame
        lo, hi = self.coord_range
        if (lo, hi) != (-1.0, 1.0):
            c = lo + (hi - lo) * 0.5 * (c + 1.0)
        if self.coord_perm != (0, 1, 2):
            c = c[..., list(self.coord_perm)]
        return c

    def _trace_flat(self, inr: Callable, flat: torch.Tensor) -> torch.Tensor:
        """Ray-trace a 1-D LongTensor of flat sinogram indices -> 1-D projections."""
        flat = flat.to(self.device, dtype=torch.long).reshape(-1)
        N = self.n_samples
        # midpoint quadrature nodes in [0,1)
        u = (torch.arange(N, device=self.device, dtype=self.dtype) + 0.5) / N   # (N,)
        out = torch.empty(flat.numel(), device=self.device, dtype=self.dtype)

        for start in range(0, flat.numel(), self.chunk):
            idx = flat[start : start + self.chunk]
            src, direction = self._rays(idx)                    # (K,3),(K,3)
            if self.fov == "box":
                tnear, tfar = self._ray_box(src, direction)
            else:
                tnear, tfar = self._ray_cylinder(src, direction)
            chord = (tfar - tnear).clamp_min(0.0)               # (K,) mm
            lam = tnear.unsqueeze(1) + chord.unsqueeze(1) * u.unsqueeze(0)   # (K,N)
            pts = src.unsqueeze(1) + lam.unsqueeze(2) * direction.unsqueeze(1)  # (K,N,3)
            coords = self._to_normalized(pts)                   # (K,N,3)
            vals = inr(coords.reshape(-1, 3))
            vals = vals.reshape(idx.numel(), N)
            # line integral (mm): chord * mean(inr along ray)
            out[start : start + idx.numel()] = chord / N * vals.sum(dim=1)
        return out

    # ------------------------------------------------------------------ #
    #  Public callable                                                    #
    # ------------------------------------------------------------------ #
    def __call__(
        self,
        inr: Callable[[torch.Tensor], torch.Tensor],
        ind: Optional[Union[int, torch.Tensor, str]] = None,
    ) -> torch.Tensor:
        """Compute ray-traced projections ``z`` for the selected sinogram pixels.

        See the class docstring for how ``ind`` selects rays and shapes the output.
        """
        if ind is None or (isinstance(ind, str) and ind.lower() == "all"):
            z = self._trace_flat(inr, self.all_indices())
            return z.reshape(self.numAngles, self.numRows, self.numCols)
        if isinstance(ind, (int,)) or (torch.is_tensor(ind) and ind.ndim == 0):
            z = self._trace_flat(inr, self.view_indices(int(ind)))
            return z.reshape(self.numRows, self.numCols)
        ind_t = torch.as_tensor(ind, device=self.device, dtype=torch.long)
        z = self._trace_flat(inr, ind_t)
        return z.reshape(ind_t.shape)


# --------------------------------------------------------------------------- #
#  Convenience factory                                                        #
# --------------------------------------------------------------------------- #
def make_ray_tracer(leapct, **kwargs) -> ConebeamRayTracer:
    """Functional alias: ``R = make_ray_tracer(proj.leapct, ...)``."""
    return ConebeamRayTracer(leapct, **kwargs)
