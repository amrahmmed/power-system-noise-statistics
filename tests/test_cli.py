import json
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
    import pytest
    out = tmp_path / "wave.csv"
    main(["simulate", "--output", str(out), "--duration", ".1"])
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(["analyze", str(out), "--fs", "12000"])
    assert exc.value.code == 2
    assert "uniformly spaced" in capsys.readouterr().err
