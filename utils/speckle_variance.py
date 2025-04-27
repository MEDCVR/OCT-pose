"""
sv_oct_fast_windows.py
Compute OR load speckle-variance OCT and visualise in Napari (memory-safe)
Author: Nirmal & ChatGPT — 26-Apr-2025
"""
# ───────────── imports ─────────────
import os, json
import numpy as np
import dask.array as da
from dask.diagnostics import ProgressBar
import zarr
import napari
from itertools import product

# ──────────── user settings ─────────
ROOT_DIR        = r"/mnt/speckle_variance"   # raw .npy folder
NUM_FILES       = 10                                     # 1.npy … 2.npy
BLACK, WHITE    = 120, 255
CHUNKS          = (64, 256, 256)                        # memory-friendly
ZARR_OUT        = "speckle_variance.zarr"
NORMED_NPY_OUT  = "speckle_variance_uint8.npy"
LABEL_JSON      = None # optional
USE_PRECOMPUTED = False        # ← flip to True to skip recomputation
SCALE           = (15.876, 9.375, 13.481)  # µm (Z,Y,X)
# ───────── helper functions ─────────
def adjust_black_white_levels_dask(img: da.Array,
                                   black: int, white: int) -> da.Array:
    img = da.clip(img, black, white)
    img = (img - black) / (white - black) * 255.0
    return img.astype(np.float16)
def load_npy_as_dask(path: str, chunks=CHUNKS,
                     black=BLACK, white=WHITE) -> da.Array:
    arr  = np.load(path, mmap_mode="r")[0]          # (B,H,W)
    darr = da.from_array(arr, chunks=chunks)
    return adjust_black_white_levels_dask(darr, black, white)
def create_keypoint_spheres(shape, kpts, radius=2, scale=(1,1,1)):
    lab = np.zeros(shape, dtype=np.uint8)
    for kp in kpts:
        x,y,z = map(int, np.floor(kp))
        xs,ys,zs = np.ogrid[-x:shape[0]-x, -y:shape[1]-y, -z:shape[2]-z]
        mask = ((xs*scale[0])**2+(ys*scale[1])**2+(zs*scale[2])**2)<=radius**2
        lab[mask] = 1
    return lab
def visualize(volume, keypoints=None, scale=(1,1,1), sphere_r=2):
    if isinstance(volume, da.Array):
        volume = volume.compute()
    volume = volume.astype(np.float32)
    viewer = napari.Viewer()
    img = viewer.add_image(volume, name="SV-OCT", scale=scale,
                           rendering="attenuated_mip", colormap="turbo")
    if keypoints is not None:
        viewer.add_labels(create_keypoint_spheres(volume.shape, keypoints,
                                                  radius=sphere_r,
                                                  scale_factors=scale),
                          name="Keypoints", scale=scale, opacity=0.9)
    # cube
    z,y,x = volume.shape
    from itertools import product
    corners = np.array(list(product([0,z],[0,y],[0,x])),float)*scale
    edges = [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),
             (3,7),(4,5),(4,6),(5,7),(6,7)]
    viewer.add_shapes([[corners[s],corners[e]] for s,e in edges],
                      shape_type="line", edge_color="white", edge_width=20)
    napari.run()
# ───────────── main ─────────────
if __name__ == "__main__":
    if USE_PRECOMPUTED and os.path.exists(NORMED_NPY_OUT):
        print("Loading pre-computed variance volume …")
        sv_uint8 = np.load(NORMED_NPY_OUT)
        print("Loaded pre-computed variance volume. Shape:",
              sv_uint8.shape)
    else:
        # Build lazy stack (N_FILES, 28, 1936, 1152)
        paths = [os.path.join(ROOT_DIR, f"{i}.npy")
                 for i in range(1, NUM_FILES+1)]
        stack = da.stack([load_npy_as_dask(p) for p in paths], axis=0)
        print("Computing speckle variance …")
        sv_lazy = stack.astype(np.float32).var(axis=0,
                                               dtype=np.float32,
                                               ddof=1,
                                               split_every=8)
        with ProgressBar():
            sv = sv_lazy.compute()
        sv_uint8 = (sv / sv.max() * 255).astype(np.uint8)
        np.save(NORMED_NPY_OUT, sv_uint8)
        #zarr.save_array(ZARR_OUT, sv, chunks=CHUNKS)
        print("Saved variance to disk for future runs.")
    # optional cleaning
    sv_uint8 = np.transpose(sv_uint8, (0,2,1))
    sv_uint8 = np.flip(sv_uint8, axis=1)
    sv_uint8[:, -10:, :] = 0
    sv_uint8[:, :60,  :] = 0
    sv_uint8[:, 630:640, :] = 0
    # keypoints
    kpts = None
    if os.path.exists(LABEL_JSON):
        with open(LABEL_JSON) as f:
            meta = json.load(f)
        kpts = np.array(meta["keypoints"]) / meta["volume_size"] * sv_uint8.shape
    #visualize(sv_uint8, keypoints=kpts, scale=SCALE, sphere_r=200)
