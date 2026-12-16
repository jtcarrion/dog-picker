# SPDX-License-Identifier: GPL-3.0-only
"""Kernel-bank search: one algorithm for blobs, rings and size ranges.

Per image:
1. z-score (negate if ``bright``);
2. correlate with every kernel in the bank by FFT (reflect padding; one forward FFT of the image);
3. per level, score z = -R / (1.4826 MAD(R)) and keep candidates with R < 0 away from the kernel's border;
4. suppress across all levels and shapes: a candidate at level l survives iff no candidate of higher score at any
   level k lies within the square window of half-width round(window_frac * max(d_l, d_k) / 2). For a single blob
   level this is exactly ``dogpick tilt``'s rule;
5. keep the top_k by score. Each pick carries its level (shape + size) and a diameter (refined if requested).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import maximum_filter

from .kernels import Kernel

EDGE_R = 5.0  # edge-response ratio limit for --reject_edges (Lowe used 10 for DoG; disk-template line responses sit at 9-12, round particles at ~4)
# Scale correction z_l *= (d_l / d_min_of_its_spec)**gamma, fitted on SYNTHETIC data only (plan Task 2 Step 5, 2026-12-16):
# disk/ring matched templates favour too-large levels; gamma = -1 gave nearest-level hit rates of 0.72 (disks) and
# 0.94 (rings) at noise 0.5-2 vs 0.38 / 0.84 uncorrected. DoG is not improved by any gamma (best 0, 0.61).
SCALE_GAMMA = {"disk": -1.0, "ring": -1.0, "dog": 0.0}


@dataclass(frozen=True, eq=False)
class PyramidParams:
    bank: tuple[Kernel, ...]
    top_k: int | None = 1200
    window_frac: float = 0.5
    bright: bool = False
    refine_size: bool = False
    reject_edges: bool = False

    def __post_init__(self):
        if not self.bank:
            raise ValueError("the kernel bank is empty")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be >= 1 (or None for all candidates)")
        if not 0 < self.window_frac <= 2:
            raise ValueError("window_frac must be in (0, 2]")


def _prepare(image: np.ndarray, bright: bool) -> np.ndarray:
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D image, got shape {img.shape}")
    if not np.all(np.isfinite(img)):
        raise ValueError("image contains NaN or inf")
    std = img.std()
    img = (img - img.mean()) / (std if std > 0 else 1.0)
    return -img if bright else img


def correlate_bank(image: np.ndarray, bank) -> np.ndarray:
    """Responses (L, H, W) of a prepared image to every kernel (radial kernels: correlation == convolution)."""
    h, w = image.shape
    pad = max(k.radius_px for k in bank)
    padded = np.pad(image, pad, mode="symmetric")          # == scipy.ndimage 'reflect'
    shape = tuple(sfft.next_fast_len(n, real=True) for n in padded.shape)
    fimg = sfft.rfft2(padded, s=shape)
    out = np.empty((len(bank), h, w))
    for i, k in enumerate(bank):
        kk = np.zeros(shape)
        r = k.radius_px
        kk[: r + 1, : r + 1] = k.weights[r:, r:]
        kk[: r + 1, -r:] = k.weights[r:, :r] if r else kk[: r + 1, -r:]
        kk[-r:, : r + 1] = k.weights[:r, r:] if r else kk[-r:, : r + 1]
        kk[-r:, -r:] = k.weights[:r, :r] if r else kk[-r:, -r:]
        resp = sfft.irfft2(fimg * sfft.rfft2(kk), s=shape)
        out[i] = resp[pad : pad + h, pad : pad + w]
    return out


def _scale(m: np.ndarray) -> float:
    mad = np.median(np.abs(m - np.median(m)))
    return 1.4826 * mad if mad > 0 else (float(m.std()) or 1.0)


def _parabola_vertex(x, y):
    """Vertex x of the parabola through three points (x non-uniform); None if not a maximum."""
    (x0, x1, x2), (y0, y1, y2) = x, y
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    if a >= 0:
        return None
    return -b / (2 * a)


def pick_image(image: np.ndarray, params: PyramidParams) -> np.ndarray:
    """Pick one 2D image. Returns array[n, 5] of (x, y, score, level index, diameter_px), best score first."""
    bank = params.bank
    img = _prepare(image, params.bright)
    hgt, wid = img.shape
    if min(hgt, wid) <= 2 * max(k.radius_px for k in bank):
        return np.empty((0, 5))
    resp = correlate_bank(img, bank)
    # Two scores per level:
    #   zu = plain robust z (dogpick tilt's score): compared ACROSS specs, reported, ranked;
    #   zc = zu * (d / d_min of its own spec)**gamma: compared only WITHIN a spec, to choose the level (size).
    # gamma must never bias one spec against another (bank-wide: CZI round 1; per-spec but shared: final review).
    zu = np.stack([-r / _scale(r) for r in resp])
    d_ref = {}
    for k in bank:
        d_ref[k.spec_index] = min(d_ref.get(k.spec_index, k.d_px), k.d_px)
    zc = np.stack([z * (k.d_px / d_ref[k.spec_index]) ** SCALE_GAMMA[k.profile] for z, k in zip(zu, bank)])
    spec = np.array([k.spec_index for k in bank])

    def half(d):
        return max(1, int(round(params.window_frac * d / 2.0)))

    ds = np.array([k.d_px for k in bank])

    # best over a group of levels G at level i: max over k in G of maximum_filter(z[k], 2*half(max(d_i, d_k))+1),
    # computed exactly with 2 filters per level: levels with d_k <= d_i share level i's window (max commutes with a
    # same-size maximum filter), levels with d_k > d_i use their own window, independent of i.
    def group_best(z, group, own, i):
        lower = group & (ds <= ds[i])
        out = maximum_filter(z[lower].max(axis=0), size=2 * half(ds[i]) + 1) if lower.any() else None
        for k in np.nonzero(group & (ds > ds[i]))[0]:
            out = own[k] if out is None else np.maximum(out, own[k])
        return out

    own_c = {k: maximum_filter(zc[k], size=2 * half(ds[k]) + 1) for k in range(len(bank))}
    own_u = {k: maximum_filter(zu[k], size=2 * half(ds[k]) + 1) for k in range(len(bank))}
    rows = []
    for i, ki in enumerate(bank):
        same = spec == spec[i]
        mask = (zc[i] >= group_best(zc, same, own_c, i)) & (resp[i] < 0)
        other = group_best(zu, ~same, own_u, i)
        if other is not None:
            mask &= zu[i] >= other
        b = ki.border_px
        if hgt <= 2 * b or wid <= 2 * b:
            continue
        mask[:b, :] = mask[-b:, :] = mask[:, :b] = mask[:, -b:] = False
        iy, ix = np.nonzero(mask)
        if params.reject_edges and len(iy):
            r = resp[i]
            ok = (iy > 0) & (iy < hgt - 1) & (ix > 0) & (ix < wid - 1)
            iy, ix = iy[ok], ix[ok]
            dxx = r[iy, ix + 1] - 2 * r[iy, ix] + r[iy, ix - 1]
            dyy = r[iy + 1, ix] - 2 * r[iy, ix] + r[iy - 1, ix]
            dxy = (r[iy + 1, ix + 1] - r[iy + 1, ix - 1] - r[iy - 1, ix + 1] + r[iy - 1, ix - 1]) / 4.0
            tr, det = dxx + dyy, dxx * dyy - dxy * dxy
            with np.errstate(divide="ignore", invalid="ignore"):
                keep = (det > 0) & (tr * tr / det < (EDGE_R + 1) ** 2 / EDGE_R)
            iy, ix = iy[keep], ix[keep]
        diam = np.full(len(iy), ki.d_px)
        if params.refine_size and len(iy):
            levels = sorted(np.nonzero(spec == spec[i])[0], key=lambda k: ds[k])     # neighbours within the spec
            pos = levels.index(i)
            if 0 < pos < len(levels) - 1:
                prev, nxt = levels[pos - 1], levels[pos + 1]
                lx = np.log([ds[prev], ki.d_px, ds[nxt]])
                for n, (y, x) in enumerate(zip(iy, ix)):
                    v = _parabola_vertex(lx, (zc[prev, y, x], zc[i, y, x], zc[nxt, y, x]))
                    if v is not None and lx[0] <= v <= lx[2]:
                        diam[n] = float(np.exp(v))
        rows.append(np.column_stack([ix, iy, zu[i, iy, ix], np.full(len(iy), i), diam]))
    if not rows:
        return np.empty((0, 5))
    picks = np.vstack(rows).astype(float)
    order = np.argsort(-picks[:, 2], kind="stable")
    if params.top_k is not None:
        order = order[: params.top_k]
    return picks[order]
