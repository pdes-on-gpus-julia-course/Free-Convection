"""
Interactive viewer for a ParaView .pvd time series (e.g. written by WriteVTK.jl's paraview_collection).

Install:
    pip install pyvista

Usage:
    python scripts/view_pvd.py                    # opens a file picker
    python scripts/view_pvd.py path/to/out.pvd    # opens this file
    python scripts/view_pvd.py free_convection_3d_xpu_mpi   # short form: finds out/<name>/<name>.pvd
    python scripts/view_pvd.py out.pvd --field T  # choose the scalar field (default: T)
    python scripts/view_pvd.py out.pvd --no-preload   # load frames lazily (for very long series)

Controls in the window:
    slider at the bottom : choose the time step (updates live while dragging)
    key 1 : orthogonal slices (x, y, z through the middle)
    key 2 : isosurfaces (contours) of the field
    key 3 : volume rendering
"""

import argparse
import glob
import os
import sys

import numpy as np
import pyvista as pv

# Layout, in normalized viewport coordinates (0..1), chosen so the widgets do not overlap:
#   status text   : top left
#   key hints     : bottom left, above the slider
#   scalar bar    : vertical, right edge
#   time slider   : bottom, between the orientation axes (bottom left) and the scalar bar
SLIDER_A = (0.22, 0.07)
SLIDER_B = (0.78, 0.07)
SCALAR_BAR = dict(vertical=True, position_x=0.88, position_y=0.25, width=0.05, height=0.5,
                  title_font_size=14, label_font_size=12, n_labels=5, fmt="%.2f")
FONT = 10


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

    def __init__(self, path, field, preload=True):
        self.reader = pv.PVDReader(path)
        self.times = list(self.reader.time_values) or [0.0]
        self.field = field
        self.mode = "slice"
        self.index = 0
        self.cache = {}

        # frame 0 defines the grid; later frames only swap the field values on it
        self.grid = self.read_frame(0).copy()
        if self.field not in self.grid.point_data:
            names = ", ".join(self.grid.array_names)
            raise SystemExit(f"Field '{self.field}' not found. Available fields: {names}")
        self.grid.set_active_scalars(self.field)
        self.cache[0] = np.array(self.grid.point_data[self.field])
        self.clim = (float(self.cache[0].min()), float(self.cache[0].max()))
        lo, hi = self.clim
        self.levels = np.linspace(lo, hi, 7)[1:-1]

        if preload and len(self.times) > 1:
            print(f"Loading {len(self.times)} time steps ...", flush=True)
            for i in range(1, len(self.times)):
                self.values(i)
            print("done.", flush=True)

        # persistent geometry: updated in place, so no actor is rebuilt while dragging
        self.surface = pv.PolyData()
        self.outline = self.grid.outline()

        self.plotter = pv.Plotter(title=f"PVD viewer - {path}")
        self.plotter.add_axes(viewport=(0.0, 0.0, 0.18, 0.18))
        self.plotter.add_mesh(self.outline, color="black", name="outline")
        self.status = self.plotter.add_text("", position="upper_left", font_size=FONT, name="status")
        self.plotter.add_text("keys:  1 slice   2 contour   3 volume", position=(0.22, 0.13),
                              viewport=True, font_size=FONT - 1, name="hints")

        for key, mode in self.MODES.items():
            self.plotter.add_key_event(key, lambda m=mode: self.set_mode(m))

        if len(self.times) > 1:
            self.plotter.add_slider_widget(
                self.on_slider,
                rng=[0, len(self.times) - 1],
                value=0,
                title="time step",
                fmt="%.0f",
                pointa=SLIDER_A,
                pointb=SLIDER_B,
                style="modern",
                title_height=0.02,
                title_opacity=0.8,
                interaction_event="always",  # call back while dragging, not only on release
            )

        self.build_actors()
        self.update_status()
        self.plotter.view_isometric()

    # ---------- data ----------
    def read_frame(self, i):
        self.reader.set_active_time_value(self.times[i])
        mesh = first_block(self.reader.read())
        if self.field in mesh.cell_data and self.field not in mesh.point_data:
            mesh = mesh.cell_data_to_point_data()
        return mesh

    def values(self, i):
        if i not in self.cache:
            self.cache[i] = np.array(self.read_frame(i).point_data[self.field])
        return self.cache[i]

    # ---------- drawing ----------
    def derived_surface(self):
        if self.mode == "slice":
            return self.grid.slice_orthogonal().combine().extract_surface()
        iso = self.grid.contour(isosurfaces=self.levels, scalars=self.field)
        return iso if iso.n_points > 0 else pv.PolyData()

    def build_actors(self):
        """Create the actors for the current mode (only on mode change)."""
        for name in ("surface", "volume"):
            self.plotter.remove_actor(name, render=False)
        kw = dict(clim=self.clim, cmap="coolwarm", scalar_bar_args=dict(title=self.field, **SCALAR_BAR))
        if self.mode == "volume":
            self.plotter.add_volume(self.grid, scalars=self.field, opacity="sigmoid", name="volume", **kw)
        else:
            self.surface.copy_from(self.derived_surface())
            if self.surface.n_points == 0:  # e.g. no isosurface at this level yet
                return
            self.plotter.add_mesh(self.surface, scalars=self.field, name="surface",
                                  opacity=0.6 if self.mode == "contour" else 1.0, **kw)

    def refresh(self):
        """Swap in the field of the current time step and update the existing actors."""
        self.grid.point_data[self.field][:] = self.values(self.index)
        self.grid.Modified()
        if self.mode == "volume":
            # some PyVista versions give the volume mapper its own copy of the grid
            ds = getattr(self.plotter.actors.get("volume").mapper, "dataset", None)
            if ds is not None and ds is not self.grid and self.field in ds.point_data:
                ds.point_data[self.field][:] = self.grid.point_data[self.field]
                ds.Modified()
        else:
            self.surface.copy_from(self.derived_surface())
        self.update_status()
        self.plotter.render()

    def update_status(self):
        t = self.times[self.index]
        self.status.SetText(2, f"mode: {self.mode}    step {self.index + 1}/{len(self.times)}    t = {t:g}")

    # ---------- callbacks ----------
    def on_slider(self, value):
        i = int(round(value))
        if i != self.index:
            self.index = i
            self.refresh()

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.build_actors()
            self.refresh()

    def show(self):
        self.plotter.show()


def resolve_path(arg):
    """Accept a .pvd path, a folder, or a short run name such as 'free_convection_3d_xpu_mpi'.

    Tried in this order: the path itself (a file, or a folder containing a .pvd), <arg>.pvd,
    out/<arg>/<arg>.pvd, and any .pvd in out/<arg>/. Relative paths are tried from the current
    directory and from the repository root (the parent of scripts/).
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    name = os.path.basename(os.path.normpath(arg))
    for base in (os.getcwd(), repo):
        for cand in (arg, arg + ".pvd", os.path.join("out", arg, name + ".pvd"), os.path.join("out", arg)):
            full = cand if os.path.isabs(cand) else os.path.join(base, cand)
            if os.path.isfile(full):
                return full
            if os.path.isdir(full):
                pvds = sorted(glob.glob(os.path.join(full, "*.pvd")))
                if pvds:
                    return pvds[0]
    sys.exit(f"Could not find a .pvd file for '{arg}' (tried the path itself, {arg}.pvd and out/{arg}/).")


def main():
    parser = argparse.ArgumentParser(description="Interactive viewer for .pvd time series")
    parser.add_argument("path", nargs="?",
                        help=".pvd file, a folder, or a run name such as free_convection_3d_xpu_mpi "
                             "(looked up in out/<name>/); a file picker opens if omitted")
    parser.add_argument("--field", default="T", help="scalar field to show (default: T)")
    parser.add_argument("--no-preload", action="store_true", help="load time steps on demand")
    args = parser.parse_args()

    path = resolve_path(args.path) if args.path else pick_file()
    if not path:
        sys.exit("No file selected.")

    Viewer(path, args.field, preload=not args.no_preload).show()


if __name__ == "__main__":
    main()
