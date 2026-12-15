"""Render the solver's VTK field and diagnostic CSVs, without rerunning Julia."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[2]


def diagnostics(grid, run, series, destination):
    # VTK's x index varies fastest. The y direction points upward.
    nx, ny, nz = grid.dimensions
    field = grid["T"].reshape(grid.dimensions, order="F")
    middle = field[:, :, nz // 2 - 1:nz // 2 + 1].mean(axis=2)
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    rows = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1])
    plane = fig.add_subplot(rows[0])
    heat = plane.imshow(middle.T, origin="lower", extent=(-10, 10, -5, 5), cmap="RdBu_r",
                        vmin=-.5, vmax=.5, interpolation="nearest")
    plane.set(xlabel="x [m]", ylabel="y [m]", xticks=[-10, -5, 0, 5, 10], yticks=[-5, 0, 5],
              title=f"Temperature at z = 0 m    ·    Step {run['nt']}    ·    t = {float(run['time']):.2f}")
    fig.colorbar(heat, ax=plane, label="Temperature anomaly", pad=.02)
    for row, (name, label, colour) in enumerate([
        ("Nu", "Nusselt number", "#be4b10"), ("Vrms", "RMS speed", "#086895")
    ], start=1):
        ax = fig.add_subplot(rows[row])
        ax.scatter(series["time"], series[name], s=6, linewidths=0, color=colour)
        ax.set(ylabel=label, xlim=(-.5, float(run["time"])))
        ax.grid(axis="y", color="#d4dfea", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Physical time")
    fig.savefig(destination / "validation.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/validation")
    parser.add_argument("--output", type=Path, default=ROOT / "out/figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    grid = pv.read(args.data / "temperature.vti")
    with (args.data / "run.csv").open(encoding="utf8") as f:
        run = next(csv.DictReader(f))
    series = np.atleast_1d(np.genfromtxt(args.data / "diagnostics.csv", delimiter=",", names=True))
    if len(series) != int(run["nt"]) or tuple(int(run[k]) for k in ("nx", "ny", "nz")) != grid.dimensions:
        raise ValueError("Inconsistent field, step count or grid size")
    diagnostics(grid, run, series, args.output)
    print(f"Plot saved in {args.output}")


if __name__ == "__main__":
    main()
