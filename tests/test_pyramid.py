import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

from dogpick.kernels import build_bank
from dogpick.pyramid import PyramidParams, pick_image
from dogpick.tilt import TiltParams
from dogpick.tilt import pick_image as tilt_pick


def _blobs(shape=(200, 240), d=16.0, noise=0.05, seed=0):
    """Same synthetic image as tests/test_tilt.py: dark Gaussian particles on noise."""
    rng = np.random.default_rng(seed)
    centers = [(40.0 + 50 * i + 0.3 * i, 45.0 + 55 * j + 0.2 * j) for i in range(4) for j in range(3)]
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    img = np.zeros(shape)
    for x, y in centers:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (d / 4) ** 2))
    return img + rng.normal(0, noise, shape), np.asarray(centers)


def _objects(shape, objs, noise, seed):
    """objs: list of (x, y, d_out, d_in); d_in = 0 -> solid disk. Dark, soft-edged (erf, 0.8 px)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    img = np.zeros(shape)
    for x, y, dout, din in objs:
        r = np.hypot(xx - x, yy - y)
        img -= ndtr((dout / 2 - r) / 0.8) - (ndtr((din / 2 - r) / 0.8) if din > 0 else 0)
    return img + rng.normal(0, noise, shape)


def _near(picks, x, y, tol):
    if len(picks) == 0:
        return None
    dist = np.hypot(picks[:, 0] - x, picks[:, 1] - y)
    i = int(np.argmin(dist))
    return picks[i] if dist[i] <= tol else None


@pytest.mark.parametrize("wf", [0.5, 1.0])
@pytest.mark.parametrize("noise,seed", [(0.05, 0), (0.3, 3), (0.5, 1)])
def test_single_blob_level_matches_tilt(wf, noise, seed):
    img, _ = _blobs(noise=noise, seed=seed)
    ref = tilt_pick(img, TiltParams(diameter_px=16.0, top_k=None, window_frac=wf))
    got = pick_image(img, PyramidParams(bank=tuple(build_bank([(16, 16)], [], 4, blob_profile="dog")), top_k=None,
                                       window_frac=wf))
    assert {tuple(p) for p in ref[:, :2].astype(int)} == {tuple(p) for p in got[:, :2].astype(int)}
    assert np.allclose(np.sort(ref[:, 2]), np.sort(got[:, 2]), atol=1e-6)


def _ring_disk_scene(seed=5):
    objs = [(40 + 60 * i, 40 + 60 * j, 24, 14) for i in range(4) for j in range(4)]           # rings, left
    objs += [(300 + 60 * i, 40 + 60 * j, 24, 0) for i in range(4) for j in range(4)]           # disks, right
    return _objects((260, 540), objs, noise=0.3, seed=seed), objs


def test_rings_beat_disks():
    img, objs = _ring_disk_scene()
    ring = pick_image(img, PyramidParams(bank=tuple(build_bank([], [(14, 24, 24)], 4)), top_k=None))
    s_ring = [(_near(ring, x, y, 3) if _near(ring, x, y, 3) is not None else [0, 0, -np.inf])[2]
              for x, y, _, din in objs if din > 0]
    s_disk = [(_near(ring, x, y, 3) if _near(ring, x, y, 3) is not None else [0, 0, -np.inf])[2]
              for x, y, _, din in objs if din == 0]
    assert min(s_ring) > max(s_disk)
    blob = pick_image(img, PyramidParams(bank=tuple(build_bank([(24, 24)], [], 4)), top_k=None))
    assert all(_near(blob, x, y, 2) is not None for x, y, _, din in objs if din == 0)


def test_both_labels():
    img, objs = _ring_disk_scene(seed=6)
    bank = tuple(build_bank([(24, 24)], [(14, 24, 24)], 4))
    pk = pick_image(img, PyramidParams(bank=bank, top_k=None))
    correct = 0
    for x, y, _, din in objs:
        p = _near(pk, x, y, 3)
        if p is not None and bank[int(p[3])].shape == ("ring" if din > 0 else "blob"):
            correct += 1
    assert correct >= 0.95 * len(objs)


def test_size_recovery():
    # Ruling (Task 2): the spec's 90 % nearest-level bar is not reachable for the disk family at realistic noise;
    # synthetic fit at gamma = -1 gives ~0.72 (min 0.63); the bar is set at the measured level. Sizes are labels.
    sizes = [12, 17, 24, 30]
    objs = [(45 + 80 * i, 45 + 80 * j, sizes[i], 0) for i in range(4) for j in range(6)]
    img = _objects((500, 340), objs, noise=1.0, seed=2)
    bank = tuple(build_bank([(12, 30)], [], 4))
    levels = np.array([k.d_px for k in bank])
    for refine in (False, True):
        pk = pick_image(img, PyramidParams(bank=bank, top_k=None, refine_size=refine))
        hits = good = 0
        for x, y, d, _ in objs:
            p = _near(pk, x, y, 3)
            if p is None:
                continue
            hits += 1
            if refine:
                good += abs(p[4] - d) <= 0.15 * d
            else:
                good += abs(np.log(levels[int(p[3])] / d)) <= np.log(2) / 4   # within one level
        assert hits == len(objs) and good >= 0.6 * len(objs)


def test_invariances():
    img, _ = _blobs(noise=0.3, seed=4)
    params = PyramidParams(bank=tuple(build_bank([(12, 24)], [(8, 16, 16)], 4)), top_k=None)
    a = pick_image(img, params)
    b = pick_image(5.0 * img + 3.0, params)
    assert np.allclose(a, b)
    r = pick_image(np.rot90(img), params)  # (x, y) -> (y, W-1-x)
    w = img.shape[1]
    assert {(int(y), int(w - 1 - x)) for x, y in a[:, :2]} == {(int(x), int(y)) for x, y in r[:, :2]}
    c = pick_image(-img, PyramidParams(bank=params.bank, top_k=None, bright=True))
    assert np.allclose(a, c)


def test_edge_cases():
    params = PyramidParams(bank=tuple(build_bank([(24, 24)], [], 4)), top_k=None)
    assert len(pick_image(np.random.default_rng(0).normal(size=(10, 10)), params)) == 0
    assert len(pick_image(np.ones((64, 64)), params)) == 0
    bad = np.zeros((64, 64))
    bad[3, 3] = np.nan
    with pytest.raises(ValueError):
        pick_image(bad, params)


def test_reject_edges():
    shape = (200, 200)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    img = -1.5 * np.exp(-((xx - 100) ** 2) / (2 * 3.0**2))                        # vertical dark line
    blobs = [(40, 40), (160, 40), (40, 160), (160, 160)]
    for x, y in blobs:
        img -= np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 4.0**2))
    img = gaussian_filter(img, 0.5) + np.random.default_rng(9).normal(0, 0.02, shape)
    bank = tuple(build_bank([(16, 16)], [], 4))
    plain = pick_image(img, PyramidParams(bank=bank, top_k=None))
    assert np.any(np.abs(plain[:, 0] - 100) <= 2)                                   # the line is picked
    rej = pick_image(img, PyramidParams(bank=bank, top_k=None, reject_edges=True))
    assert not np.any(np.abs(rej[:, 0] - 100) <= 2)
    assert all(_near(rej, x, y, 2) is not None for x, y in blobs)


def test_fast_suppression_equals_brute_force():
    """The 2L-filter suppression equals the literal rule (max over all level pairs) on a mixed, multi-level bank."""
    from scipy.ndimage import maximum_filter

    from dogpick.pyramid import SCALE_GAMMA, _prepare, _scale, correlate_bank
    img, _ = _ring_disk_scene(seed=7)
    bank = tuple(build_bank([(12, 30)], [(14, 24, 30)], 4))
    params = PyramidParams(bank=bank, top_k=None)
    got = pick_image(img, params)
    prep = _prepare(img, False)
    resp = correlate_bank(prep, bank)
    zu = np.stack([-r / _scale(r) for r in resp])
    d_ref = {}
    for k in bank:
        d_ref[k.spec_index] = min(d_ref.get(k.spec_index, k.d_px), k.d_px)
    zc = np.stack([z * (k.d_px / d_ref[k.spec_index]) ** SCALE_GAMMA[k.profile] for z, k in zip(zu, bank)])
    ref = set()
    for i, ki in enumerate(bank):
        m = resp[i] < 0
        for k, kk in enumerate(bank):
            size = 2 * max(1, int(round(0.5 * max(ki.d_px, kk.d_px) / 2))) + 1
            if kk.spec_index == ki.spec_index:
                m &= zc[i] >= maximum_filter(zc[k], size=size)
            else:
                m &= zu[i] >= maximum_filter(zu[k], size=size)
        b = ki.border_px
        m[:b, :] = m[-b:, :] = m[:, :b] = m[:, -b:] = False
        ref |= {(int(x), int(y), i) for y, x in zip(*np.nonzero(m))}
    assert {(int(x), int(y), int(lv)) for x, y, _, lv, _ in got} == ref


def test_scale_correction_is_per_spec_not_bank_wide():
    """Large single-size rings must compete fairly with a small blob range: gamma corrects within one size range
    only (relative to that spec's own smallest level), never across specs."""
    objs = [(40 + 70 * i, 40 + 70 * j, 30, 17) for i in range(3) for j in range(3)]        # large rings
    objs += [(260 + 35 * i, 30 + 35 * j, 8, 0) for i in range(4) for j in range(6)]        # small disks
    img = _objects((240, 420), objs, noise=0.3, seed=11)
    bank = tuple(build_bank([(8, 16)], [(17, 30, 30)], 4))
    pk = pick_image(img, PyramidParams(bank=bank, top_k=None))
    rings_ok = sum(1 for x, y, _, din in objs if din > 0
                   and (p := _near(pk, x, y, 3)) is not None and bank[int(p[3])].shape == "ring")
    assert rings_ok >= 8


def test_both_labels_with_blob_range():
    """Final review Critical 1: a blob RANGE competing with a single-size ring must still label solid disks
    as blobs (gamma may only pick the level within a range, never bias one spec against another)."""
    img, objs = _ring_disk_scene(seed=6)
    for blobs in ([(12, 24)], [(6, 24)]):
        bank = tuple(build_bank(blobs, [(14, 24, 24)], 4))
        pk = pick_image(img, PyramidParams(bank=bank, top_k=None))
        correct = sum(1 for x, y, _, din in objs
                      if (p := _near(pk, x, y, 3)) is not None
                      and bank[int(p[3])].shape == ("ring" if din > 0 else "blob"))
        assert correct >= 0.95 * len(objs), (blobs, correct)


def test_refine_size_uses_neighbours_within_spec():
    """Final review Important 3: levels interleaved with another spec's levels still get refined sizes."""
    objs = [(45 + 80 * i, 45 + 80 * j, 17, 0) for i in range(4) for j in range(4)]
    img = _objects((340, 340), objs, noise=0.5, seed=4)
    bank = tuple(build_bank([(12, 30), (16.5, 17.5)], [], 4))   # second spec interleaves near 17 px
    pk = pick_image(img, PyramidParams(bank=bank, top_k=None, refine_size=True))
    sizes = [p[4] for x, y, _, _ in objs if (p := _near(pk, x, y, 3)) is not None and bank[int(p[3])].spec_index == 0]
    levels = {k.d_px for k in bank}
    assert sizes and any(round(s, 6) not in {round(v, 6) for v in levels} for s in sizes)
