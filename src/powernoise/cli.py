"""Command-line entry point for synthetic experiments and CSV analysis."""
import argparse
import json
from pathlib import Path
import numpy as np
from .core import synthesize, fit_harmonics, rms, mse, residual_detector


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("simulate", help="generate a synthetic waveform CSV")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--fs", type=float, default=10000)
    demo.add_argument("--f0", type=float, default=50)
    demo.add_argument("--duration", type=float, default=1)
    demo.add_argument("--snr-db", type=float, default=20)
    demo.add_argument("--seed", type=int, default=0)
    analysis = commands.add_parser("analyze", help="analyze a CSV with a value column")
    analysis.add_argument("input", type=Path)
    analysis.add_argument("--fs", type=float, required=True)
    analysis.add_argument("--f0", type=float, default=50)
    analysis.add_argument("--orders", type=int, nargs="+", default=[1, 5, 7])
    analysis.add_argument("--fit-dc", action="store_true", help="fit a constant offset")
    analysis.add_argument("--sigma", type=float, help="known marginal noise standard deviation")
    analysis.add_argument("--rho", type=float,
                          help="known stationary Gaussian AR(1) coefficient (requires --sigma)")
    analysis.add_argument("--alpha", type=float, default=0.05)
    args = p.parse_args(argv)
    try:
        if args.command == "simulate":
            t, clean, x = synthesize(fs=args.fs, f0=args.f0, duration=args.duration,
                harmonics={5: (0.05, 0.4), 7: (0.03, -0.8)},
                snr_db=args.snr_db, seed=args.seed)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(args.output, np.column_stack((t, clean, x)), delimiter=",",
                       header="time_s,clean,value", comments="")
            print(json.dumps({"samples": len(x), "mse": mse(x, clean), "output": str(args.output)}))
        else:
            if args.rho is not None and args.sigma is None:
                raise ValueError("--rho requires --sigma")
            data = np.genfromtxt(args.input, delimiter=",", names=True, dtype=float, encoding="utf-8")
            if data.dtype.names is None or "value" not in data.dtype.names:
                raise ValueError("CSV must have a header with a value column")
            x = np.atleast_1d(data["value"])
            if not np.isfinite(args.fs) or args.fs <= 0:
                raise ValueError("fs must be finite and positive")
            if "time_s" in data.dtype.names:
                times = np.atleast_1d(data["time_s"])
                if not np.isfinite(times).all() or not np.allclose(
                        np.diff(times), 1 / args.fs, rtol=1e-4, atol=0):
                    raise ValueError("time_s must be uniformly spaced at the declared fs")
            fit = fit_harmonics(x, args.fs, args.f0, args.orders, fit_dc=args.fit_dc)
            result = {"samples": len(x), "rms": rms(x), "amplitudes": fit["amplitudes"],
                      "thd_fraction": fit["thd_fraction"]}
            if args.fit_dc:
                result["dc_offset"] = fit["dc_offset"]
            if args.sigma is not None:
                result["residual_test"] = residual_detector(
                    x, args.fs, args.sigma, args.f0, args.orders, args.alpha,
                    fit_dc=args.fit_dc, rho=0.0 if args.rho is None else args.rho,
                )
            print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
