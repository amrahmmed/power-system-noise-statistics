import json
import numpy as np
import pytest

from powernoise.cli import main


def test_csv_roundtrip(tmp_path, capsys):
    out = tmp_path / "nested" / "wave.csv"
    main(["simulate", "--output", str(out), "--duration", ".1"])
    assert json.loads(capsys.readouterr().out)["samples"] == 1000
    assert out.is_file()
    main(["analyze", str(out), "--fs", "10000", "--sigma", "0.070710678"])
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == 1000
    assert abs(result["amplitudes"]["1"] - 1) < .03
    assert result["residual_test"]["dof"] == 994


def test_reject_mismatched_timestamps(tmp_path, capsys):
    out = tmp_path / "wave.csv"
    main(["simulate", "--output", str(out), "--duration", ".1"])
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["analyze", str(out), "--fs", "12000"])
    assert exc.value.code == 2
    assert "uniformly spaced" in capsys.readouterr().err


def test_analyze_dc_and_known_ar1_noise(tmp_path, capsys):
    path = tmp_path / "samples.csv"
    time = np.arange(200) / 12000
    values = 0.2 + np.sin(2 * np.pi * 60 * time)
    np.savetxt(path, np.column_stack((time, values)), delimiter=",", header="time_s,value", comments="")
    common = ["analyze", str(path), "--fs", "12000", "--f0", "60", "--fit-dc", "--rho", "0.7"]
    with pytest.raises(SystemExit) as exc:
        main(common)
    assert exc.value.code == 2
    assert "--rho requires --sigma" in capsys.readouterr().err
    main([*common, "--sigma", "0.05"])
    result = json.loads(capsys.readouterr().out)
    assert result["dc_offset"] == pytest.approx(0.2)
    assert result["amplitudes"]["1"] == pytest.approx(1)
    assert result["residual_test"]["dof"] == 193
    assert result["residual_test"]["detected"] is False
