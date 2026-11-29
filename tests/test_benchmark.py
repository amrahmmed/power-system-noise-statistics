import pytest
from powernoise.benchmark import detection_benchmark, wilson_interval


def test_wilson_boundaries():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0
    assert 0 < hi < .05
    lo, hi = wilson_interval(100, 100)
    assert .95 < lo < 1
    assert hi == 1.0
    with pytest.raises(ValueError):
        wilson_interval(101, 100)


@pytest.mark.parametrize("n", [1, 100, 2000, 5000])
def test_wilson_exact_boundary_and_contains_observed(n):
    for successes in {0, n//2, n}:
        lo, hi = wilson_interval(successes, n)
        assert 0 <= lo <= successes/n <= hi <= 1
    assert wilson_interval(0, n)[0] == 0.0
    assert wilson_interval(n, n)[1] == 1.0


@pytest.mark.parametrize("f0", [50, 60])
def test_benchmark_calibration(f0):
    settings = dict(f0=f0, trials=2000, snr_db=[10, 20], seed=31)
    rows = detection_benchmark(**settings)
    assert rows == detection_benchmark(**settings)
    for row in rows:
        assert row["p_fa_empirical"] == pytest.approx(.05, abs=.025)
        assert row["p_d_empirical"] == pytest.approx(row["p_d_theoretical"], abs=.045)
        assert row["p_d_ci_low"] <= row["p_d_empirical"] <= row["p_d_ci_high"]
    assert rows[1]["p_d_theoretical"] > rows[0]["p_d_theoretical"]
