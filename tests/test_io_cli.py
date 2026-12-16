import mrcfile
import numpy as np
import pytest

from dogpick.cli import main
from dogpick.io import tilt_image_name


def test_tilt_ts_name_multi_stack_rejected(tmp_path):
    """--ts_name with several stacks would write them all to one file; must be rejected."""
    for n in (1, 2):
        with mrcfile.new(tmp_path / f"TS_{n}.st") as m:
            m.set_data(np.random.default_rng(n).normal(size=(2, 64, 64)).astype(np.float32))
            m.voxel_size = 10.0
    with pytest.raises(SystemExit):
        main(["tilt", str(tmp_path / "TS_1.st"), str(tmp_path / "TS_2.st"), "--diameter", "120", "--ts_name", "X",
              "--out", str(tmp_path / "p")])


def test_tilt_image_name_matches_jolt():
    assert tilt_image_name(0, 31) == "tilt_01"
    assert tilt_image_name(30, 31) == "tilt_31"
    assert tilt_image_name(0, 120) == "tilt_001"
