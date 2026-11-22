"""
Interactive viewer for a ParaView .pvd time series (e.g. written by WriteVTK.jl's paraview_collection).

Install:
    pip install pyvista

Usage:
    python scripts/view_pvd.py                    # opens a file picker
    python scripts/view_pvd.py path/to/out.pvd    # opens this file
    python scripts/view_pvd.py out.pvd --field T  # choose the scalar field (default: T)

Controls in the window:
    slider at the bottom : choose the time step
    key 1 : orthogonal slices (x, y, z through the middle)
    key 2 : isosurfaces (contours) of the field
    key 3 : volume rendering
"""

import argparse
import sys

import numpy as np
import pyvista as pv


def pick_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a .pvd file",
        filetypes=[("ParaView collection", "*.pvd"), ("All files", "*.*")],
    )
    root.destroy()
    return path


def first_block(data):
    """PVDReader returns a MultiBlock; take the first non-empty dataset."""
    while isinstance(data, pv.MultiBlock):
        blocks = [b for b in data if b is not None]
        if not blocks:
            raise RuntimeError("The .pvd file contains no datasets at this time step.")
        data = blocks[0]
    return data


class Viewer:
    MODES = {"1": "slice", "2": "contour", "3": "volume"}

    def __init__(self, path, field):
        self.reader = pv.PVDReader(path)
        self.times = list(self.reader.time_values)
        self.field = field
        self.mode = "slice"
        self.index = 0
        self.actors = []

        mesh = self.load(0)
        if self.field not in mesh.array_names:
            names = ", ".join(mesh.array_names)
            raise SystemExit(f"Field '{self.field}' not found. Available fields: {names}")
        self.clim = mesh.get_data_range(self.field)

        self.plotter = pv.Plotter(title=f"PVD viewer - {path}")
        self.plotter.add_axes()
        self.plotter.show_bounds(mesh=mesh, xtitle="x", ytitle="y", ztitle="z")
        self.status = None

        for key, mode in self.MODES.items():
            self.plotter.add_key_event(key, lambda m=mode: self.set_mode(m))

        if len(self.times) > 1:
            self.plotter.add_slider_widget(
                self.on_slider,
                rng=[0, len(self.times) - 1],
                value=0,
                title="time step",
                fmt="%.0f",
                pointa=(0.1, 0.08),
                pointb=(0.9, 0.08),
                style="modern",
            )

        self.render()
        self.plotter.view_isometric()

    def load(self, i):
        if self.times:
            self.reader.set_active_time_value(self.times[i])
        mesh = first_block(self.reader.read())
        # contours and volume rendering need point data
        if self.field in mesh.cell_data and self.field not in mesh.point_data:
            mesh = mesh.cell_data_to_point_data()
        return mesh

    def on_slider(self, value):
        i = int(round(value))
        if i != self.index:
            self.index = i
            self.render()

    def set_mode(self, mode):
        self.mode = mode
        self.render()

    def clear(self):
        for actor in self.actors:
            self.plotter.remove_actor(actor, render=False)
        self.actors = []
        if self.status is not None:
            self.plotter.remove_actor(self.status, render=False)

    def render(self):
        mesh = self.load(self.index)
        self.clear()
        kw = dict(scalars=self.field, clim=self.clim, cmap="coolwarm",
                  scalar_bar_args={"title": self.field})

        if self.mode == "slice":
            self.actors.append(self.plotter.add_mesh(mesh.outline(), color="black"))
            self.actors.append(self.plotter.add_mesh(mesh.slice_orthogonal(), **kw))
        elif self.mode == "contour":
            lo, hi = self.clim
            levels = np.linspace(lo, hi, 7)[1:-1]
            iso = mesh.contour(isosurfaces=levels, scalars=self.field)
            self.actors.append(self.plotter.add_mesh(mesh.outline(), color="black"))
            if iso.n_points > 0:
                self.actors.append(self.plotter.add_mesh(iso, opacity=0.6, **kw))
        elif self.mode == "volume":
            vol = mesh
            if not isinstance(vol, (pv.ImageData, pv.RectilinearGrid)):
                vol = mesh.cast_to_unstructured_grid()
            self.actors.append(self.plotter.add_volume(
                vol, scalars=self.field, clim=self.clim, cmap="coolwarm",
                opacity="sigmoid", scalar_bar_args={"title": self.field}))

        t = self.times[self.index] if self.times else 0.0
        text = (f"mode: {self.mode}   step {self.index + 1}/{max(len(self.times), 1)}   t = {t:g}\n"
                f"keys: 1 slice | 2 contour | 3 volume")
        self.status = self.plotter.add_text(text, position="upper_left", font_size=10)
        self.plotter.render()

    def show(self):
        self.plotter.show()


def main():
    parser = argparse.ArgumentParser(description="Interactive viewer for .pvd time series")
    parser.add_argument("path", nargs="?", help=".pvd file (a file picker opens if omitted)")
    parser.add_argument("--field", default="T", help="scalar field to show (default: T)")
    args = parser.parse_args()

    path = args.path or pick_file()
    if not path:
        sys.exit("No file selected.")

    Viewer(path, args.field).show()


if __name__ == "__main__":
    main()
