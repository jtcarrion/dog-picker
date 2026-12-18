import json

import mrcfile
import numpy as np
import pytest
from scipy.special import ndtr

from dogpick.cli import main, parse_blob, parse_ring


def _write_mrc(path, data, apix=10.0):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(data, np.float32))
        m.voxel_size = apix


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:240, 0:240]
    img = np.zeros((240, 240))
    for x, y, dout, din in [(60, 60, 16, 0), (180, 60, 16, 0), (60, 180, 24, 12), (180, 180, 24, 12)]:
        r = np.hypot(xx - x, yy - y)
        img -= ndtr((dout / 2 - r) / 0.8) - (ndtr((din / 2 - r) / 0.8) if din else 0)
    return img + rng.normal(0, 0.1, img.shape)


def _rows(path):
    return [ln.split("\t") for ln in path.read_text().splitlines() if ln.startswith("tilt_")]


def test_parse_specs():
    assert parse_blob("120") == (120.0, 120.0)
    assert parse_blob("120:300") == (120.0, 300.0)
    assert parse_ring("80/120") == (80.0, 120.0, 120.0)
    assert parse_ring("80/120:160") == (80.0, 120.0, 160.0)
    for bad in ("", "a", "300:120"):
        with pytest.raises(SystemExit):
            parse_blob(bad)
    for bad in ("120", "120/80", "80/120:100", "x/y"):
        with pytest.raises(SystemExit):
            parse_ring(bad)


def test_cli_stack_layout(tmp_path):
    st = tmp_path / "TS_7.st"
    _write_mrc(st, np.stack([_scene(s) for s in range(3)]))
    assert main(["pyramid", str(st), "--blob", "160", "--ring", "120/240", "--out", str(tmp_path / "p")]) == 0
    out = tmp_path / "p" / "TS_7" / "TS_7_picks.star"
    lines = out.read_text().splitlines()
    assert lines[4:12] == ["_rlnMicrographName #1", "_rlnCoordinateX #2", "_rlnCoordinateY #3",
                           "_rlnAutopickFigureOfMerit #4", "_TomoName #5", "_dogpickShape #6",
                           "_dogpickDiameterA #7", "_dogpickInnerDiameterA #8"]
    rows = _rows(out)
    assert {r[0] for r in rows} == {"tilt_01", "tilt_02", "tilt_03"}
    assert {r[5] for r in rows} <= {"blob", "ring"} and {r[5] for r in rows} == {"blob", "ring"}
    assert all(float(r[7]) > 0 for r in rows if r[5] == "ring")
    assert all(r[7] == "0.00" for r in rows if r[5] == "blob")
    assert all(r[1].isdigit() and r[2].isdigit() for r in rows)
    meta = json.loads((out.parent / "TS_7_picks.star.json").read_text())
    shapes = {(k["shape"], k["diameter_A"], k["inner_diameter_A"]) for k in meta["bank"]}
    assert ("blob", 160.0, None) in shapes and ("ring", 240.0, 120.0) in shapes
    assert meta["bank"][0]["diameter_px"] == pytest.approx(16.0) and meta["n_tilts"] == 3


def test_cli_requires_shape(tmp_path):
    st = tmp_path / "TS_7.st"
    _write_mrc(st, np.stack([_scene(), _scene(1)]))
    with pytest.raises(SystemExit):
        main(["pyramid", str(st), "--out", str(tmp_path / "p")])


def test_cli_pyramid_ts_name_multi_stack_rejected(tmp_path):
    for n in (1, 2):
        _write_mrc(tmp_path / f"TS_{n}.st", np.stack([_scene(), _scene(1)]))
    with pytest.raises(SystemExit):
        main(["pyramid", str(tmp_path / "TS_1.st"), str(tmp_path / "TS_2.st"), "--blob", "160", "--ts_name", "X",
              "--out", str(tmp_path / "p")])


def test_pyramid_output_reads_in_jolt(tmp_path):
    star_mod = pytest.importorskip("jolt.io.star")
    pipeline = pytest.importorskip("jolt.pipeline")
    st = tmp_path / "TS_9.st"
    _write_mrc(st, np.stack([_scene(s) for s in range(12)]))
    main(["pyramid", str(st), "--blob", "160", "--ring", "120/240", "--out", str(tmp_path / "p")])
    table = star_mod.read_star_table(tmp_path / "p" / "TS_9" / "TS_9_picks.star",
                                     required=["rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"])
    assert {pipeline.tilt_index_from_name(n) for n in table["rlnMicrographName"].astype(str)} == set(range(1, 13))


def test_parse_ring_rejects_zero_inner():
    with pytest.raises(SystemExit):
        parse_ring("0/120")


@pytest.mark.parametrize("cmd", [["tilt", "--diameter", "160"], ["pyramid", "--blob", "160"]])
def test_missing_input_is_a_clear_error(tmp_path, cmd):
    with pytest.raises(SystemExit, match="TS_404.st: no such file"):
        main([cmd[0], str(tmp_path / "TS_404.st"), *cmd[1:], "--out", str(tmp_path / "p")])


def test_too_small_blob_error_names_the_blob(tmp_path):
    st = tmp_path / "TS_7.st"
    _write_mrc(st, np.stack([_scene(), _scene(1)]))
    with pytest.raises(SystemExit, match="blob 1.2 px"):
        main(["pyramid", str(st), "--blob", "12", "--out", str(tmp_path / "p")])


def test_no_picks_warns(tmp_path, capsys):
    st = tmp_path / "TS_7.st"
    _write_mrc(st, np.stack([_scene(), _scene(1)]))
    assert main(["pyramid", str(st), "--blob", "9000", "--out", str(tmp_path / "p")]) == 0
    assert "no picks" in capsys.readouterr().err
