"""Check generated research output files and key numerical summaries."""
from pathlib import Path
import json
import math

out = Path(__file__).resolve().parents[1] / "power_probability_python_outputs"
for name in ("fig1_waveform.png", "fig2_noise_hist.png", "fig3_psd.png",
             "fig4_mse_vs_snr.png", "fig5_amp_probability.png",
             "fig6_detector_probability.png", "table3_probability_summary.csv",
             "results_summary.txt", "results_summary.json"):
    path = out / name
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty output: {path}")

data = json.loads((out / "results_summary.json").read_text(encoding="utf-8"))
assert data["nu_detector"] == 194
for key in ("mse_summary", "amp_summary", "det_summary"):
    rows = data[key]
    assert len(rows) == 5
    assert [row["SNR_dB"] for row in rows] == [30, 20, 15, 10, 5]
    assert all(math.isfinite(v) for row in rows for v in row.values())
for row in data["mse_summary"]:
    assert abs(row["Mean_MSE_emp"] - row["Mean_MSE_theory"]) < .002
for row in data["amp_summary"]:
    assert abs(row["P_emp"] - row["P_theory"]) < .035
for row in data["det_summary"]:
    assert abs(row["P_D_emp"] - row["P_D_theory"]) < .035
    assert abs(row["P_FA_emp"] - .05) < .02
print("Research outputs and numerical tolerance checks passed.")
