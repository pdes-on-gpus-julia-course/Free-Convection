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
    python scripts/view_pvd.py out.pvd --mode band --step -1 --screenshot band.png   # one image, no window

Controls in the window:
    time slider (bottom)  : choose the time step (updates live while dragging)
    key 1 : orthogonal slices (x, y, z through the middle)
    key 2 : isosurfaces (contours) of the field
    key 3 : volume rendering
    key 4 : value band: every region where |field - value| <= tolerance,
            with two extra sliders for the value and the tolerance
"""

import argparse
import glob
import os
import sys

import numpy as np
import pyvista as pv

# ---------- look ----------
BG_BOTTOM = "#14161c"
BG_TOP = "#2b3040"
TEXT = "#e6e9ef"
ACCENT = "#4fa3ff"
OUTLINE = "#8a93a6"
CMAP = "coolwarm"
FONT = 11

# Layout, in normalized viewport coordinates (0..1), chosen so the widgets do not overlap:
#   status text (top left), key hints (top right), scalar bar (right edge),
#   time slider (bottom), band sliders (above the time slider, only in band mode)
TIME_SLIDER = ((0.20, 0.07), (0.80, 0.07))
VALUE_SLIDER = ((0.20, 0.20), (0.48, 0.20))
TOL_SLIDER = ((0.54, 0.20), (0.80, 0.20))
SCALAR_BAR = dict(vertical=True, position_x=0.88, position_y=0.28, width=0.04, height=0.45,
                  title_font_size=14, label_font_size=12, n_labels=5, fmt="%.2f", color=TEXT)
SLIDER_STYLE = dict(style="modern", title_height=0.02, title_opacity=0.9, title_color=TEXT,
                    color=TEXT, slider_width=0.02, tube_width=0.004, interaction_event="always")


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


def style_slider(widget):
    """Accent colours for a slider created with style='modern'."""
    rep = widget.GetRepresentation()
    rep.GetSliderProperty().SetColor(pv.Color(ACCENT).float_rgb)
    rep.GetSelectedProperty().SetColor(pv.Color("white").float_rgb)
    rep.GetTubeProperty().SetColor(pv.Color(OUTLINE).float_rgb)
    rep.GetCapProperty().SetColor(pv.Color(OUTLINE).float_rgb)
    rep.GetLabelProperty().SetColor(pv.Color(TEXT).float_rgb)
    rep.GetTitleProperty().SetColor(pv.Color(TEXT).float_rgb)


class Viewer:
    MODES = {"1": "slice", "2": "contour", "3": "volume", "4": "band"}

    def __init__(self, path, field, preload=True, mode="slice", off_screen=False):
        self.reader = pv.PVDReader(path)
        self.times = list(self.reader.time_values) or [0.0]
        self.field = field
        self.mode = mode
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
        span = hi - lo if hi > lo else 1.0
        self.levels = np.linspace(lo, hi, 7)[1:-1]
        # value band: centre and half width
        self.band_value = 0.5 * (lo + hi)
        self.band_tol = 0.05 * span
        self.tol_range = (1e-3 * span, 0.25 * span)

        if preload and len(self.times) > 1:
            print(f"Loading {len(self.times)} time steps ...", flush=True)
            for i in range(1, len(self.times)):
                self.values(i)
            print("done.", flush=True)

        # persistent geometry: updated in place, so no actor is rebuilt while dragging
        self.surface = pv.PolyData()
        self.surface_actor = None
        self.ready = False   # slider callbacks fire once while the widgets are created
        self.outline = self.grid.outline()

        self.plotter = pv.Plotter(title=f"PVD viewer - {os.path.basename(path)}", off_screen=off_screen,
                                  window_size=(1400, 900))
        self.plotter.set_background(BG_BOTTOM, top=BG_TOP)
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.add_axes(viewport=(0.0, 0.0, 0.16, 0.16), color=TEXT)
        self.plotter.add_mesh(self.outline, color=OUTLINE, line_width=1.5, name="outline")
        self.status = self.plotter.add_text("", position="upper_left", font_size=FONT, color=TEXT,
                                            name="status")
        self.plotter.add_text("1 slices   2 contours   3 volume   4 value band", position="upper_right",
                              font_size=FONT - 2, color=OUTLINE, name="hints")

        for key, m in self.MODES.items():
            self.plotter.add_key_event(key, lambda m=m: self.set_mode(m))

        self.time_slider = None
        if len(self.times) > 1:
            w = self.time_slider = self.plotter.add_slider_widget(
                self.on_time, rng=[0, len(self.times) - 1], value=0, title="time step", fmt="%.0f",
                pointa=TIME_SLIDER[0], pointb=TIME_SLIDER[1], **SLIDER_STYLE)
            style_slider(w)

        # band sliders: always created, only switched on in band mode
        self.value_slider = self.plotter.add_slider_widget(
            self.on_value, rng=[lo, hi], value=self.band_value, title=f"{self.field} value", fmt="%.3f",
            pointa=VALUE_SLIDER[0], pointb=VALUE_SLIDER[1], **SLIDER_STYLE)
        self.tol_slider = self.plotter.add_slider_widget(
            self.on_tol, rng=list(self.tol_range), value=self.band_tol, title="tolerance ±", fmt="%.3f",
            pointa=TOL_SLIDER[0], pointb=TOL_SLIDER[1], **SLIDER_STYLE)
        for w in (self.value_slider, self.tol_slider):
            style_slider(w)

        self.build_actors()
        self.update_widgets()
        self.update_status()
        self.plotter.view_isometric()
        self.ready = True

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
            return self.grid.slice_orthogonal().combine().extract_surface(algorithm=None)
        if self.mode == "band":
            lo, hi = self.band_value - self.band_tol, self.band_value + self.band_tol
            # region between the isosurfaces lo and hi (clipped with interpolation, so the faces are smooth)
            band = self.grid.clip_scalar(scalars=self.field, value=lo, invert=False)
            if band.n_points > 0:
                band = band.clip_scalar(scalars=self.field, value=hi, invert=True)
            return band.extract_surface(algorithm=None) if band.n_points > 0 else pv.PolyData()
        iso = self.grid.contour(isosurfaces=self.levels, scalars=self.field)
        return iso if iso.n_points > 0 else pv.PolyData()

    def build_actors(self):
        """Create the actors for the current mode (only on mode change)."""
        for name in ("surface", "volume"):
            self.plotter.remove_actor(name, render=False)
        kw = dict(clim=self.clim, cmap=CMAP, scalar_bar_args=dict(title=self.field, **SCALAR_BAR))
        if self.mode == "volume":
            self.plotter.add_volume(self.grid, scalars=self.field, opacity="sigmoid", name="volume", **kw)
            return
        self.surface.copy_from(self.derived_surface())
        if self.surface.n_points == 0:  # e.g. nothing inside the band yet; the actor is added on refresh
            self.surface_actor = None
            return
        opacity = {"slice": 1.0, "contour": 0.6, "band": 0.85}[self.mode]
        self.surface_actor = self.plotter.add_mesh(
            self.surface, scalars=self.field, name="surface", opacity=opacity, smooth_shading=True,
            specular=0.3, specular_power=20, **kw)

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
            if self.surface_actor is None and self.surface.n_points > 0:
                self.build_actors()
        self.update_status()
        self.plotter.render()

    def update_widgets(self):
        on = self.mode == "band"
        for w in (self.value_slider, self.tol_slider):
            w.On() if on else w.Off()

    def update_status(self):
        t = self.times[self.index]
        text = f"{self.mode}    step {self.index + 1}/{len(self.times)}    t = {t:g}"
        if self.mode == "band":
            share = self.surface.n_cells
            text += (f"\n{self.field} = {self.band_value:.3f} ± {self.band_tol:.3f}"
                     + ("" if share else "    (no region in this band)"))
        self.status.SetText(2, text)

    # ---------- callbacks ----------
    def on_time(self, value):
        i = int(round(value))
        if self.ready and i != self.index:
            self.index = i
            self.refresh()

    def on_value(self, value):
        self.band_value = float(value)
        if self.ready and self.mode == "band":
            self.refresh()

    def on_tol(self, value):
        self.band_tol = float(value)
        if self.ready and self.mode == "band":
            self.refresh()

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.build_actors()
            self.update_widgets()
            self.refresh()

    def show(self, screenshot=None):
        if screenshot:
            self.plotter.show(screenshot=screenshot)
        else:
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
    parser.add_argument("--mode", default="slice", choices=list(Viewer.MODES.values()),
                        help="view mode at start (default: slice)")
    parser.add_argument("--step", type=int, default=0,
                        help="time step index at start (default 0, negative counts from the end)")
    parser.add_argument("--screenshot", metavar="FILE",
                        help="render the start time step to an image file and exit (no window)")
    args = parser.parse_args()

    path = resolve_path(args.path) if args.path else pick_file()
    if not path:
        sys.exit("No file selected.")

    viewer = Viewer(path, args.field, preload=not args.no_preload and not args.screenshot,
                    mode=args.mode, off_screen=bool(args.screenshot))
    if args.step:
        i = args.step % len(viewer.times)
        if viewer.time_slider is not None:
            viewer.time_slider.GetRepresentation().SetValue(i)
        viewer.on_time(i)
    viewer.show(screenshot=args.screenshot)


if __name__ == "__main__":
    main()
