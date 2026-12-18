# SPDX-License-Identifier: GPL-3.0-only
"""Radial kernel bank for ``dogpick pyramid``: blob (DoG) and ring (soft annulus) kernels at one or many sizes.

All sizes are in pixels here (the CLI converts from Angstrom). Every kernel is zero-mean and rotation-invariant;
a dark particle gives a negative response, as in ``dogpick tilt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

K_FACTOR = 1.6       # blob sigma2 / sigma1, as dogpick.tilt
TRUNCATE = 4.0       # scipy.ndimage.gaussian_filter default
MIN_BLOB_PX = 4.0    # below this sigma1 < 1.5 px: the DoG mostly enhances pixel noise
MIN_WALL_PX = 1.0    # ring wall (r_out - r_in) must be at least one pixel


def level_diameters(d_min: float, d_max: float, levels_per_octave: int) -> list[float]:
    """d_min * 2**(j/S) for j = 0, 1, ... below d_max, then d_max itself (a single level if d_min == d_max)."""
    if not 0 < d_min <= d_max:
        raise ValueError(f"need 0 < d_min <= d_max, got {d_min}, {d_max}")
    if levels_per_octave < 1:
        raise ValueError("levels_per_octave must be >= 1")
    out, j = [], 0
    while True:
        d = d_min * 2.0 ** (j / levels_per_octave)
        if d >= d_max * (1 - 1e-9):
            break
        out.append(float(d))
        j += 1
    return out + [float(d_max)]


def _gaussian_kernel_2d(sigma: float, radius: int) -> np.ndarray:
    """The exact 2D kernel scipy's gaussian_filter applies (separable, truncate 4), on a (2r+1)^2 grid."""
    delta = np.zeros((2 * radius + 1, 2 * radius + 1))
    delta[radius, radius] = 1.0
    return gaussian_filter(delta, sigma, mode="constant", truncate=TRUNCATE)


def blob_kernel(d_px: float) -> np.ndarray:
    """G(s1) - G(1.6 s1), s1 = d/(2 sqrt 2): identical to dogpick.tilt's DoG filter (not renormalised)."""
    if d_px < MIN_BLOB_PX:
        raise ValueError(f"blob diameter {d_px:.2f} px is below the {MIN_BLOB_PX} px minimum")
    s1 = d_px / (2 * math.sqrt(2))
    s2 = K_FACTOR * s1
    radius = int(TRUNCATE * s2 + 0.5)
    return _gaussian_kernel_2d(s1, radius) - _gaussian_kernel_2d(s2, radius)


def ring_geometry(d_in_px: float, d_out_px: float) -> tuple[float, float, float, float, float]:
    """(r_in, r_out, edge e, surround h, support R) per the spec's default rules."""
    r_in, r_out = d_in_px / 2.0, d_out_px / 2.0
    if not 0 <= r_in < r_out:
        raise ValueError(f"ring inner diameter {d_in_px} must be smaller than outer diameter {d_out_px}")
    if r_in == 0 and r_out < MIN_WALL_PX:
        raise ValueError(f"blob {d_out_px:.3g} px is too small to detect (needs at least {2 * MIN_WALL_PX:g} px)")
    if r_out - r_in < MIN_WALL_PX:
        raise ValueError(f"ring {d_in_px}/{d_out_px} px has a wall of {r_out - r_in:.2f} px (< {MIN_WALL_PX} px)")
    e = max(1.0, 0.1 * r_out)
    h = max(2 * e, 0.25 * r_out)
    return r_in, r_out, e, h, r_out + h


def ring_kernel(d_in_px: float, d_out_px: float) -> np.ndarray:
    """Zero-mean, unit-L2 matched template of an annulus with soft (erf) edges on a surround.

    Positive on the wall (where the particle's density is), negative inside and outside, like the blob DoG's
    positive centre lobe; so a *dark* ring gives a negative response, the dogpick convention for every kernel.
    """
    r_in, r_out, e, _h, big_r = ring_geometry(d_in_px, d_out_px)
    n = int(math.ceil(big_r))
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    r = np.hypot(xx, yy)
    p = ndtr((r - r_in) / e) - ndtr((r - r_out) / e)
    inside = r <= big_r
    k = np.where(inside, p - p[inside].mean(), 0.0)
    return k / np.linalg.norm(k)


@dataclass(frozen=True, eq=False)
class Kernel:
    shape: str                 # "blob" or "ring"
    d_px: float                # blob diameter, or ring outer diameter
    d_in_px: float | None      # ring inner diameter (None for blobs)
    spec_index: int            # which user spec (size range) this level belongs to
    profile: str               # "disk" or "dog" for blobs, "ring" for rings (the template family)
    radius_px: int             # half-size of the weights array
    border_px: int             # picks closer than this to the image edge are dropped
    weights: np.ndarray

    @property
    def r_out(self) -> float:
        return self.d_px / 2.0


BLOB_PROFILES = ("disk", "dog")


def build_bank(blobs: list[tuple[float, float]], rings: list[tuple[float, float, float]],
               levels_per_octave: int, blob_profile: str = "disk") -> list[Kernel]:
    """Kernels for every level of every spec: blobs first, then rings, each by ascending size; exact duplicates
    (same shape and diameters to 0.01 px) are kept once. Blob spec = (d_min, d_max); ring spec = (d_in, d_out_min,
    d_out_max) with the inner/outer ratio of the first level kept across the range."""
    if blob_profile not in BLOB_PROFILES:
        raise ValueError(f"blob_profile must be one of {BLOB_PROFILES}, got {blob_profile!r}")
    seen, out = set(), []
    specs = [("blob", i, s) for i, s in enumerate(blobs)] + [("ring", len(blobs) + i, s) for i, s in enumerate(rings)]
    items = []
    for shape, idx, s in specs:
        if shape == "blob":
            for d in level_diameters(s[0], s[1], levels_per_octave):
                items.append((shape, idx, d, None))
        else:
            if s[0] <= 0:
                raise ValueError(f"ring inner diameter must be > 0 (got {s[0]}); use --blob for solid particles")
            ratio = s[0] / s[1]
            for d in level_diameters(s[1], s[2], levels_per_octave):
                items.append((shape, idx, d, ratio * d))
    items.sort(key=lambda t: (t[0] != "blob", t[2]))
    for shape, idx, d, din in items:
        key = (shape, round(d, 2), None if din is None else round(din, 2))
        if key in seen:
            continue
        seen.add(key)
        if shape == "blob":
            # disk = matched template of the ring family (d_in = 0): fair blob-vs-ring comparison, better sizes;
            # dog = dogpick tilt's filter (a single dog level reproduces dogpick tilt exactly)
            w = ring_kernel(0.0, d) if blob_profile == "disk" else blob_kernel(d)
            if blob_profile == "disk" and d < MIN_BLOB_PX:
                raise ValueError(f"blob diameter {d:.2f} px is below the {MIN_BLOB_PX} px minimum")
            border, profile = max(1, int(round(d / 2.0))), blob_profile
        else:
            w = ring_kernel(din, d)
            border, profile = int(math.ceil(d / 2.0)), "ring"
        out.append(Kernel(shape, float(d), None if din is None else float(din), idx, profile, w.shape[0] // 2,
                          border, w))
    return out
