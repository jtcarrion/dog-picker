# dogpick

Lightweight Difference-of-Gaussians (DoG) particle picking for cryo-ET tilt series. It writes per-tilt 2D picks
in the STAR format that [JOLT](https://github.com/jtcarrion/jolt) reads (`jolt import --picks_2d`).

Status: **0.0.1.dev0**. CPU only; depends on numpy, scipy and mrcfile.

## Install

Python 3.10 or newer:

```bash
git clone https://github.com/jtcarrion/dog-picker.git
cd dog-picker
pip install .
dogpick --help
```

## Which command?

| Your particles | Command |
|---|---|
| One solid particle size | `dogpick tilt TS_5.st --diameter 250 --out picks/` |
| Hollow (ring-shaped in projection) | `dogpick pyramid TS_5.st --ring 80/120 --out picks/` |
| Several sizes, or solid and hollow together | `dogpick pyramid TS_5.st --blob 120:300 --ring 200/270 --out picks/` |

All sizes are in Å. The pixel size is read from the MRC header; pass `--apix` if the header is wrong. Both commands
write the same files, so the JOLT step is the same:

```bash
jolt import ... --picks_2d "picks/{ts}/{ts}_picks.star"
```

Type `{ts}` literally: JOLT fills in each tilt-series name, so one command imports every series. Each series is named
after its stack file (`TS_5.st` → `TS_5`), which must match its name in JOLT.

## `dogpick tilt`: per-tilt DoG

Every tilt (or every 2D image) is picked **independently**:

1. Z-score the image.
2. Compute the DoG $G_{\sigma_1}*I - G_{\sigma_2}*I$ with $\sigma_1 = d/(2\sqrt2)$ and $\sigma_2 = 1.6\,\sigma_1$,
   where $d$ is the particle diameter in pixels.
3. Keep dark local minima (DoG < 0) in a $2\,\mathrm{round}(d/2 \cdot w)+1$ px window ($w$ = `--window_frac`,
   default 0.5), at least $d/2$ from the border.
4. Rank by a robust per-tilt score, $-\mathrm{DoG} / (1.4826\,\mathrm{MAD})$, so scores are comparable across
   tilts. Keep the top `--top_k` per tilt (default 1200, as in `jolt detect_2d`).

```bash
# tilt stack -> picks/TS_5/TS_5_picks.star (one row per pick, tilt_NN = 1-based stack position)
dogpick tilt TS_5.st --diameter 250 --out picks/

# several stacks at once
dogpick tilt tiltstack/TS_*/TS_*.st --diameter 250 --out picks/

# individual 2D images -> one STAR keyed by file name
dogpick tilt TS_5_01.mrc TS_5_02.mrc --diameter_px 25 --out_star picks/TS_5_picks.star --ts_name TS_5
```

| Option | Default | Meaning |
|---|---|---|
| `--diameter` / `--diameter_px` | required | particle diameter in Å (pixel size from the MRC header or `--apix`) or in px |
| `--top_k` | 1200 | max picks per tilt/image, best first; `0` = all candidates |
| `--window_frac` | 0.5 | local-minimum window as a fraction of $d$; `1` = the original research recipe exactly |
| `--allow_positive` | off | also keep minima with DoG ≥ 0 (more, weaker candidates) |
| `--subpixel` | off | parabolic sub-pixel refinement (otherwise integer pixel centres) |
| `--bright` | off | particles brighter than background |

**Output** (identical columns to `jolt detect_2d`):
- `_rlnMicrographName` (`tilt_NN` for stacks, file name for images);
- `_rlnCoordinateX/Y`: 0-based pixels of the input image, x = column, y = row, the raw-stack frame;
- `_rlnAutopickFigureOfMerit`: the score;
- `_TomoName`;
- plus `<star>.json` with all parameters, picks per tilt and run time.

**Expectations:**
- About 1 s per 31-tilt 630² series on one CPU core.
- A particle-scale DoG has a natural candidate ceiling: for ~25 px ribosomes it is ~250–350 picks/tilt, so
  fewer than `--top_k` may be returned.
- `--window_frac 1` reproduces the research DoG used in the JOLT benchmarks pick-for-pick.
- End to end through JOLT on CZI DS-10441 (27 TS): F-β4 0.683 with the defaults (0.658 with
  `--window_frac 1`).

## `dogpick pyramid`: blobs, rings and size ranges in one search (experimental)

One search engine for every shape. Each shape is a zero-mean radial kernel built from sizes in Å:
- a **blob** is a disk template (or, with `--blob_profile dog`, the `dogpick tilt` DoG);
- a **ring** is a soft annulus with a lighter centre and surround, for hollow particles seen end-on.

A size range becomes several levels (`--levels_per_octave`, default 4).

How it works:
- All kernels are correlated with each tilt by FFT.
- Each level is scored with the same robust per-tilt score as `dogpick tilt`.
- Picks compete across all levels and shapes with one suppression rule, which for a single DoG blob level is exactly
  `dogpick tilt`.
- Every pick is labelled with the shape and size that matched.

```bash
# several particle sizes in one pass
dogpick pyramid TS_5.st --blob 120:300 --out picks/
# hollow particles (inner/outer diameter in Å), e.g. two capsid sizes
dogpick pyramid TS_5.st --ring 80/120 --ring 200/270 --out picks/
# both: blobs and rings compete, each pick keeps its own label
dogpick pyramid TS_5.st --blob 120:300 --ring 200/270 --out picks/
# several stacks at once
dogpick pyramid tiltstack/TS_*/TS_*.st --ring 80/120 --out picks/
```

| Option | Default | Meaning |
|---|---|---|
| `--blob D` or `DMIN:DMAX` | - | solid particle diameter, or a size range, in Å; repeatable |
| `--ring DIN/DOUT` or `DIN/DOUT:DOUTMAX` | - | inner/outer diameter in Å, optionally an outer-diameter range; repeatable |
| `--top_k` | 1200 | max picks per tilt/image, shared by all shapes and sizes, best first; `0` = all |
| `--apix` | MRC header | pixel size in Å |
| `--levels_per_octave` | 4 | sizes searched per doubling of diameter in a range |
| `--window_frac` | 0.5 | suppression window as a fraction of the size |
| `--blob_profile` | `disk` | `dog` = the `dogpick tilt` filter |
| `--refine_size` | off | interpolate the reported size between levels |
| `--reject_edges` | off | drop elongated, membrane-like responses |
| `--bright` | off | particles brighter than background |

At least one `--blob` or `--ring` is required.

**Output:** the `dogpick tilt` columns plus `_dogpickShape` (`blob`/`ring`), `_dogpickDiameterA` and
`_dogpickInnerDiameterA` (`0.00` for blobs). JOLT reads the file unchanged.

**Notes:**
- Size labels are approximate (synthetic tests: about 70 % of disks and 94 % of rings land within one level of their
  true size).
- Start with one size if you know it. Every shape and size added competes for the same `--top_k` picks.
- Run time grows with the number of kernels: a 31-tilt 630² series took about 3 s with one kernel and 15 s with eight.

## Test

```bash
pip install ".[test]"
python -m pytest -q
```

## License

GPL-3.0-only.
