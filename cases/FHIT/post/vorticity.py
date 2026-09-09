"""Vorticity magnitude of the forced run, from Taylor-Green to developed turbulence.

Renders one octant-cut view per saved step. The colour scale is per frame, since
the vorticity grows by more than an order of magnitude over the transition.
"""

import pathlib

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

ROOT   = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "192" / "transition" / "output"

STEPS = [0, 4000, 16000, 160000]
TE    = 7566.0                                  # large-eddy turnover, in steps
SIZE  = (1500, 1500)
DPI   = 300

pv.OFF_SCREEN = True


def render(path, size=SIZE):
    grid = pv.read(path)
    grid = grid.compute_derivative(scalars="u", gradient=False, vorticity=True)
    grid["w"] = np.linalg.norm(grid["vorticity"], axis=1)

    x0, x1, y0, y1, z0, z1 = grid.bounds
    cx, cy, cz = grid.center

    # remove the octant facing the camera, so the interior is visible
    cut = grid.clip_box(bounds=(cx, x1, cy, y1, cz, z1), invert=True)

    plotter = pv.Plotter(off_screen=True, window_size=list(size))
    plotter.background_color = "white"
    plotter.add_mesh(cut, scalars="w", cmap="viridis", show_scalar_bar=False,
                     clim=(0.0, float(np.percentile(grid["w"], 99.5))),
                     lighting=True, ambient=0.45, diffuse=0.65, specular=0.05)

    span = max(x1 - x0, y1 - y0, z1 - z0)
    eye = np.array([cx, cy, cz]) + np.array([1.0, 1.0, 1.0]) / np.sqrt(3) * 3.0 * span
    plotter.camera_position = [tuple(eye), (cx, cy, cz), (0.0, 1.0, 0.0)]
    plotter.reset_camera()
    plotter.camera.zoom(1.05)
    plotter.enable_anti_aliasing("ssaa")

    return plotter.screenshot(return_img=True)


def crop(img, pad=8):
    ink = np.any(img[..., :3] < 250, axis=2)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


for n, step in enumerate(STEPS, start=1):
    img = crop(render(FRAMES / f"step_{step:06d}.vti"))

    fig = plt.figure(figsize=(img.shape[1] / DPI, img.shape[0] / DPI), dpi=DPI)
    fig.add_axes([0, 0, 1, 1]).set_axis_off()
    fig.axes[0].imshow(img, interpolation="none")
    fig.savefig(ROOT / "post" / f"vorticity{n}.pdf", dpi=DPI)
    plt.close(fig)

    print(f"  vorticity{n}.pdf   step {step:>6d}   t* = {step / TE:5.2f}")
