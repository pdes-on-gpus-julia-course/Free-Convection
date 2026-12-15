"""Render hot and cold isosurfaces of a temperature field saved by examples/validation.jl.

    python scripts/plotting/plot_plumes.py results/plumes/temperature.vti doc/figures/plumes.png
"""
import argparse
from pathlib import Path

import pyvista as pv


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("field", type=Path, help="VTK image file with a point array T")
    parser.add_argument("output", type=Path, help="PNG file to write")
    parser.add_argument("--level", type=float, default=0.12, help="isosurfaces at T = +level and T = -level")
    args = parser.parse_args()

    grid = pv.read(args.field)
    plotter = pv.Plotter(off_screen=True, window_size=(1600, 880))
    plotter.set_background("#f7f7f5")
    surface = dict(smooth_shading=True, ambient=.35, diffuse=.6, specular=.05)
    plotter.add_mesh(grid.contour([args.level], scalars="T"), color="#c0392b", opacity=.9, **surface)
    plotter.add_mesh(grid.contour([-args.level], scalars="T"), color="#2e6da4", opacity=.75, **surface)
    plotter.add_mesh(grid.outline(), color="#8a8a8a", line_width=1.5)
    plotter.camera_position = "xy"
    plotter.camera.azimuth, plotter.camera.elevation = -30, 22
    plotter.camera.zoom(1.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(args.output)
    plotter.close()


if __name__ == "__main__":
    main()
