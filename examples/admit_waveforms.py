"""Reproduce harmonic measurements on the public ADMIT MAT file."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import h5py
import numpy as np

from powernoise import fit_harmonics, rms


FILE_SHA256 = "637a213a2339cc9a7fb105cad66d6e2192688727c3a7dbc526fbaf4f248af7f3"
FS, F0 = 500_000, 50
ORDERS = (1, 3, 5, 7)
CHANNELS = {"voltage": "kV", "current1": "A", "current2": "A"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="data_set_ADMIT.mat from DOI 10.5281/zenodo.14723239")
    args = parser.parse_args()
    try:
        digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
    except OSError as exc:
        parser.error(str(exc))
    if digest != FILE_SHA256:
        parser.error("file does not match the published ADMIT measurement example")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["channel", "units", "record", "samples", "rms", "fundamental_peak",
                     "thd_fraction", "max_peak_difference_dft"])
    # Two 50 Hz reference cycles put each harmonic h on DFT bin 2h.
    bins = [2 * order for order in ORDERS]
    with h5py.File(args.path, "r") as data:
        for name, units in CHANNELS.items():
            # The HDF5 view reverses the MATLAB array dimensions.
            for record, samples in enumerate(data[name][:].T, start=1):
                fit = fit_harmonics(samples, FS, F0, ORDERS)
                reference = 2 * np.abs(np.fft.rfft(samples)[bins]) / len(samples)
                peaks = np.array([fit["amplitudes"][order] for order in ORDERS])
                np.testing.assert_allclose(peaks, reference, rtol=1e-10, atol=1e-12)
                difference = float(np.max(np.abs(peaks - reference)))
                writer.writerow([name, units, record, len(samples), rms(samples), peaks[0],
                                 fit["thd_fraction"], difference])


if __name__ == "__main__":
    main()
