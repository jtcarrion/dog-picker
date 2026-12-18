# SPDX-License-Identifier: GPL-3.0-only
"""Particle picking for cryo-ET tilt series; writes 2D-pick STAR files for JOLT.

    dogpick tilt TS_5.st --diameter 250 --out picks/                 # -> picks/TS_5/TS_5_picks.star
    dogpick tilt TS_5_01.mrc TS_5_02.mrc --diameter 250 --out_star picks/TS_5_picks.star
    dogpick pyramid TS_5.st --blob 250 --ring 80/120 --out picks/     # blobs and/or rings, sizes in Angstrom

``tilt`` picks every image independently with the per-tilt DoG (dogpick.tilt); ``pyramid`` searches a bank of blob
and ring kernels (dogpick.pyramid). Both write 2D-pick STARs in the format JOLT's ``import --picks_2d`` /
``detect_2d`` use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mrcfile
import numpy as np

from . import __version__
from .io import read_stack, tilt_image_name, write_picks_star
from .tilt import TiltParams, pick_image


def _add_tilt(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "tilt", help="per-tilt DoG picker: pick each tilt/image independently, write JOLT 2D-pick STARs",
        description="Pick dark particles in every tilt of an MRC tilt stack, or in individual 2D MRC images, with a "
                    "Difference of Gaussians tuned to the particle diameter. A stack (more than one section) gives "
                    "<out>/<TS>/<TS>_picks.star with tilt_NN rows (jolt detect_2d layout); 2D images go into one "
                    "STAR keyed by file name.")
    p.add_argument("inputs", nargs="+", help="MRC tilt stack(s) (.st/.mrc) or 2D MRC image(s)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--diameter", type=float, help="particle diameter in Angstrom (needs a pixel size)")
    g.add_argument("--diameter_px", type=float, help="particle diameter in pixels")
    p.add_argument("--apix", type=float, default=None, help="Angstrom/pixel (default: MRC header)")
    p.add_argument("--top_k", type=int, default=1200,
                   help="max picks per tilt/image, best first (default 1200, as jolt detect_2d); 0 = all candidates")
    p.add_argument("--window_frac", type=float, default=0.5,
                   help="local-minimum window = 2*round(d/2*window_frac)+1 px (default 0.5; 1 = original recipe)")
    p.add_argument("--allow_positive", action="store_true",
                   help="keep minima with DoG >= 0 too (more, weaker candidates)")
    p.add_argument("--subpixel", action="store_true", help="parabolic sub-pixel refinement (default: integer px)")
    p.add_argument("--bright", action="store_true", help="particles brighter than background (default: dark)")
    o = p.add_mutually_exclusive_group(required=True)
    o.add_argument("--out", help="output directory (stacks: <out>/<TS>/<TS>_picks.star; images: <out>/picks.star)")
    o.add_argument("--out_star", help="output STAR file (one stack, or any number of 2D images)")
    p.add_argument("--ts_name", default=None, help="_TomoName (default: stack stem, or image stem for 2D images)")


def _diameter_px(args, apix_header: float, src: str) -> tuple[float, float | None]:
    if args.diameter_px is not None:
        return float(args.diameter_px), (args.apix or apix_header or None)
    apix = args.apix if args.apix is not None else apix_header
    if not apix or apix <= 0:
        raise SystemExit(f"{src}: no pixel size in the MRC header; pass --apix or use --diameter_px")
    if args.apix is None and abs(apix - 1.0) < 1e-6:
        print(f"warning: {src}: header pixel size is 1.0 A (often unset); pass --apix if that is wrong",
              file=sys.stderr)
    return args.diameter / apix, apix


def _fmt(v: float, subpixel: bool):
    return f"{v:.2f}" if subpixel else int(round(v))


def _warn_if_empty(rows, out) -> None:
    if not rows:
        print(f"warning: {out}: no picks; check the particle size (Angstrom) and the pixel size (--apix)",
              file=sys.stderr)


def _run_tilt(args: argparse.Namespace) -> int:
    stacks, images = [], []
    for f in args.inputs:
        with mrcfile.open(f, permissive=True, header_only=True) as m:
            (stacks if int(m.header.nz) > 1 else images).append(f)
    if args.out_star and len(stacks) + (1 if images else 0) > 1:
        raise SystemExit("--out_star takes one stack, or 2D images only; use --out for several stacks")
    if args.ts_name and len(stacks) > 1:
        raise SystemExit("--ts_name names one series; with several stacks each is named after its file")
    top_k = None if args.top_k == 0 else args.top_k
    written = []

    def params_for(src, apix_header):
        d, apix = _diameter_px(args, apix_header, src)
        return TiltParams(diameter_px=d, top_k=top_k, window_frac=args.window_frac,
                          require_negative=not args.allow_positive, subpixel=args.subpixel, bright=args.bright), apix

    def finish(out, rows, meta, t_start):
        write_picks_star(out, rows)
        _warn_if_empty(rows, out)
        meta.update(dogpick_version=__version__, method="tilt", n_picks=len(rows),
                    seconds=round(time.perf_counter() - t_start, 3))
        Path(str(out) + ".json").write_text(json.dumps(meta, indent=2))
        written.append(out)

    for f in stacks:
        t_item = time.perf_counter()
        stack, apix_header = read_stack(f)
        params, apix = params_for(f, apix_header)
        ts = args.ts_name or Path(f).stem
        out = Path(args.out_star) if args.out_star else Path(args.out) / ts / f"{ts}_picks.star"
        n = stack.shape[0]
        rows, per_tilt = [], []
        for i in range(n):
            pk = pick_image(stack[i], params)
            per_tilt.append(len(pk))
            name = tilt_image_name(i, n)
            rows += [(name, _fmt(x, params.subpixel), _fmt(y, params.subpixel), float(s), ts) for x, y, s in pk]
        finish(out, rows, {"input": str(f), "kind": "stack", "ts_name": ts, "n_tilts": n, "apix": apix,
                           "picks_per_tilt": per_tilt, "params": params.as_dict()}, t_item)
        print(f"{ts}: {len(rows)} picks on {n} tilts (mean {np.mean(per_tilt):.0f}/tilt) -> {out}")

    if images:
        t_item = time.perf_counter()
        out = Path(args.out_star) if args.out_star else Path(args.out) / "picks.star"
        rows, per_image, used = [], {}, None
        for f in images:
            data, apix_header = read_stack(f)
            params, apix = params_for(f, apix_header)
            used = params
            pk = pick_image(data[0], params)
            per_image[Path(f).name] = len(pk)
            tomo = args.ts_name or Path(f).stem
            rows += [(Path(f).name, _fmt(x, params.subpixel), _fmt(y, params.subpixel), float(s), tomo)
                     for x, y, s in pk]
        finish(out, rows, {"inputs": [str(f) for f in images], "kind": "images", "picks_per_image": per_image,
                           "params": used.as_dict()}, t_item)
        print(f"{len(images)} image(s): {len(rows)} picks -> {out}")
    return 0


# ---- dogpick pyramid ------------------------------------------------------------------------------------------
def parse_blob(text: str) -> tuple[float, float]:
    """'D' or 'DMIN:DMAX' (Angstrom) -> (d_min, d_max)."""
    try:
        parts = [float(v) for v in text.split(":")]
    except ValueError:
        raise SystemExit(f"--blob {text!r}: expected D or DMIN:DMAX in Angstrom") from None
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2 or not 0 < parts[0] <= parts[1]:
        raise SystemExit(f"--blob {text!r}: expected D or DMIN:DMAX with 0 < DMIN <= DMAX")
    return parts[0], parts[1]


def parse_ring(text: str) -> tuple[float, float, float]:
    """'DIN/DOUT' or 'DIN/DOUT:DOUTMAX' (Angstrom) -> (d_in, d_out_min, d_out_max)."""
    try:
        din, rest = text.split("/")
        outs = [float(v) for v in rest.split(":")]
        din = float(din)
    except ValueError:
        raise SystemExit(f"--ring {text!r}: expected DIN/DOUT or DIN/DOUT:DOUTMAX in Angstrom") from None
    if len(outs) == 1:
        outs *= 2
    if len(outs) != 2 or not 0 < din < outs[0] <= outs[1]:
        raise SystemExit(f"--ring {text!r}: expected 0 < DIN < DOUT <= DOUTMAX (solid particles: use --blob)")
    return din, outs[0], outs[1]


def _add_pyramid(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "pyramid", help="kernel-bank search: blobs and/or rings, one size or a size range, per tilt/image",
        description="Pick dark particles with a bank of radial kernels: --blob (diameter or range) and/or --ring "
                    "(inner/outer diameter, optionally an outer-diameter range). One search for every shape and "
                    "size; each pick is labelled with the shape and size that matched. Output layout as dogpick tilt.")
    p.add_argument("inputs", nargs="+", help="MRC tilt stack(s) (.st/.mrc) or 2D MRC image(s)")
    p.add_argument("--blob", action="append", default=[], help="D or DMIN:DMAX in Angstrom (repeatable)")
    p.add_argument("--ring", action="append", default=[], help="DIN/DOUT or DIN/DOUT:DOUTMAX in Angstrom (repeatable)")
    p.add_argument("--blob_profile", choices=("disk", "dog"), default="disk",
                   help="blob template: disk (default; same family as rings) or dog (dogpick tilt's filter)")
    p.add_argument("--levels_per_octave", type=int, default=4, help="levels per doubling of size (default 4)")
    p.add_argument("--apix", type=float, default=None, help="Angstrom/pixel (default: MRC header)")
    p.add_argument("--top_k", type=int, default=1200, help="max picks per tilt/image (default 1200); 0 = all")
    p.add_argument("--window_frac", type=float, default=0.5, help="suppression window as a fraction of the size")
    p.add_argument("--bright", action="store_true", help="particles brighter than background (default: dark)")
    p.add_argument("--refine_size", action="store_true", help="interpolate the size between levels")
    p.add_argument("--reject_edges", action="store_true", help="drop elongated (membrane/edge-like) responses")
    o = p.add_mutually_exclusive_group(required=True)
    o.add_argument("--out", help="output directory (stacks: <out>/<TS>/<TS>_picks.star; images: <out>/picks.star)")
    o.add_argument("--out_star", help="output STAR file (one stack, or any number of 2D images)")
    p.add_argument("--ts_name", default=None, help="_TomoName for a single stack (default: stack stem)")


def _apix(args, apix_header: float, src: str) -> float:
    apix = args.apix if args.apix is not None else apix_header
    if not apix or apix <= 0:
        raise SystemExit(f"{src}: no pixel size in the MRC header; pass --apix")
    if args.apix is None and abs(apix - 1.0) < 1e-6:
        print(f"warning: {src}: header pixel size is 1.0 A (often unset); pass --apix if that is wrong",
              file=sys.stderr)
    return apix


def _run_pyramid(args: argparse.Namespace) -> int:
    from .kernels import build_bank
    from .pyramid import PyramidParams
    from .pyramid import pick_image as pyramid_pick

    if not args.blob and not args.ring:
        raise SystemExit("give at least one --blob or --ring")
    blobs_a = [parse_blob(b) for b in args.blob]
    rings_a = [parse_ring(r) for r in args.ring]
    stacks, images = [], []
    for f in args.inputs:
        with mrcfile.open(f, permissive=True, header_only=True) as m:
            (stacks if int(m.header.nz) > 1 else images).append(f)
    if args.out_star and len(stacks) + (1 if images else 0) > 1:
        raise SystemExit("--out_star takes one stack, or 2D images only; use --out for several stacks")
    if args.ts_name and len(stacks) > 1:
        raise SystemExit("--ts_name names one series; with several stacks each is named after its file")
    top_k = None if args.top_k == 0 else args.top_k
    extra = ("_dogpickShape", "_dogpickDiameterA", "_dogpickInnerDiameterA")

    def params_for(src, apix_header):
        apix = _apix(args, apix_header, src)
        try:
            bank = build_bank([(a / apix, b / apix) for a, b in blobs_a],
                              [(i / apix, a / apix, b / apix) for i, a, b in rings_a],
                              args.levels_per_octave, blob_profile=args.blob_profile)
            params = PyramidParams(bank=tuple(bank), top_k=top_k, window_frac=args.window_frac, bright=args.bright,
                                   refine_size=args.refine_size, reject_edges=args.reject_edges)
        except ValueError as exc:
            raise SystemExit(f"{src}: {exc}") from None
        return params, apix

    def bank_meta(params, apix):
        return [{"shape": k.shape, "profile": k.profile, "diameter_A": round(k.d_px * apix, 2),
                 "inner_diameter_A": None if k.d_in_px is None else round(k.d_in_px * apix, 2),
                 "diameter_px": k.d_px, "inner_diameter_px": k.d_in_px, "support_radius_px": k.radius_px}
                for k in params.bank]

    def rows_for(name, pk, params, apix, tomo):
        out = []
        for x, y, s, lev, diam in pk:
            k = params.bank[int(lev)]
            inner = 0.0 if k.d_in_px is None else k.d_in_px * (diam / k.d_px)
            out.append((name, int(round(x)), int(round(y)), float(s), tomo, k.shape, f"{diam * apix:.2f}",
                        f"{inner * apix:.2f}"))
        return out

    def finish(out, rows, meta, t_start):
        write_picks_star(out, rows, extra_columns=extra)
        _warn_if_empty(rows, out)
        meta.update(dogpick_version=__version__, method="pyramid", n_picks=len(rows),
                    seconds=round(time.perf_counter() - t_start, 3))
        Path(str(out) + ".json").write_text(json.dumps(meta, indent=2))

    for f in stacks:
        t_item = time.perf_counter()
        stack, apix_header = read_stack(f)
        params, apix = params_for(f, apix_header)
        ts = args.ts_name or Path(f).stem
        out = Path(args.out_star) if args.out_star else Path(args.out) / ts / f"{ts}_picks.star"
        n = stack.shape[0]
        rows, per_tilt = [], []
        for i in range(n):
            pk = pyramid_pick(stack[i], params)
            per_tilt.append({s: int(sum(params.bank[int(l)].shape == s for l in pk[:, 3])) for s in ("blob", "ring")})
            rows += rows_for(tilt_image_name(i, n), pk, params, apix, ts)
        finish(out, rows, {"input": str(f), "kind": "stack", "ts_name": ts, "n_tilts": n, "apix": apix,
                           "picks_per_tilt": per_tilt, "bank": bank_meta(params, apix),
                           "params": {k: getattr(args, k) for k in ("blob", "ring", "blob_profile", "levels_per_octave",
                                                                     "top_k", "window_frac", "bright", "refine_size",
                                                                     "reject_edges")}}, t_item)
        print(f"{ts}: {len(rows)} picks on {n} tilts, bank of {len(params.bank)} kernels -> {out}")

    if images:
        t_item = time.perf_counter()
        out = Path(args.out_star) if args.out_star else Path(args.out) / "picks.star"
        rows, per_image, meta_bank = [], {}, None
        for f in images:
            data, apix_header = read_stack(f)
            params, apix = params_for(f, apix_header)
            meta_bank = bank_meta(params, apix)
            pk = pyramid_pick(data[0], params)
            per_image[Path(f).name] = len(pk)
            rows += rows_for(Path(f).name, pk, params, apix, args.ts_name or Path(f).stem)
        finish(out, rows, {"inputs": [str(f) for f in images], "kind": "images", "picks_per_image": per_image,
                           "bank": meta_bank}, t_item)
        print(f"{len(images)} image(s): {len(rows)} picks -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dogpick", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"dogpick {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_tilt(sub)
    _add_pyramid(sub)
    args = parser.parse_args(argv)
    for f in args.inputs:
        if not Path(f).is_file():
            raise SystemExit(f"{f}: no such file")
    if args.command == "tilt":
        return _run_tilt(args)
    if args.command == "pyramid":
        return _run_pyramid(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
