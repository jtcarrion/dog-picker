import numpy as np
import pytest
from scipy.ndimage import correlate, gaussian_filter

from dogpick.kernels import Kernel, blob_kernel, build_bank, level_diameters, ring_kernel


def test_level_diameters():
    d = level_diameters(12, 30, 4)
    assert d[0] == 12 and d[-1] == 30
    assert np.allclose(np.array(d[1:-1]) / np.array(d[:-2]), 2 ** 0.25)
    assert all(b > a for a, b in zip(d, d[1:]))
    assert level_diameters(12, 12, 4) == [12]


def test_blob_kernel_equals_gaussian_filter_dog():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(64, 64))
    s1 = 12 / (2 * np.sqrt(2))
    ref = gaussian_filter(img, s1) - gaussian_filter(img, 1.6 * s1)
    got = correlate(img, blob_kernel(12), mode="reflect")
    assert np.allclose(got, ref, atol=1e-10)


@pytest.mark.parametrize("k", [lambda: blob_kernel(12), lambda: ring_kernel(8, 12)])
def test_kernels_zero_mean_and_radial(k):
    w = k()
    assert w.shape[0] == w.shape[1] and w.shape[0] % 2 == 1
    assert abs(w.sum()) < 1e-9
    assert np.allclose(w, np.rot90(w))


def test_ring_unit_norm_and_shape():
    w = ring_kernel(8, 12)
    assert np.linalg.norm(w) == pytest.approx(1.0)
    c = w.shape[0] // 2
    centre, wall = w[c, c], w[c, c + 5]
    surround = w[c, c + 8]
    assert centre > wall and surround > wall


def test_ring_validation():
    for din, dout in ((12, 12), (13, 12), (10, 11)):
        with pytest.raises(ValueError, match=str(dout)):
            ring_kernel(din, dout)
    with pytest.raises(ValueError):
        blob_kernel(3.0)


def test_build_bank_dedup_and_order():
    bank = build_bank([(12, 12), (12, 12), (20, 20)], [(8, 12, 12)], 4)
    assert [k.shape for k in bank] == ["blob", "blob", "ring"]
    assert [k.d_px for k in bank] == [12, 20, 12]
    assert all(isinstance(k, Kernel) for k in bank)
    assert bank[0].border_px == 6 and bank[2].border_px == 6
    assert bank[2].d_in_px == 8 and bank[0].d_in_px is None
    rng_bank = build_bank([], [(8, 12, 24)], 4)  # ring range keeps the inner/outer ratio
    assert [round(k.d_in_px / k.d_px, 6) for k in rng_bank] == [round(8 / 12, 6)] * len(rng_bank)
    assert rng_bank[-1].d_px == 24
