"""CPU UV atlas with seam-aware geometry and per-chart texture filtering."""
from __future__ import annotations
import ctypes as ct

import numpy as np
from PIL import Image

from texture_preview import Mesh, native, _arrays, _rgb


class _View(ct.Structure):
    _fields_ = [("index", ct.POINTER(ct.c_int32)), ("uv", ct.POINTER(ct.c_float)),
                ("faces", ct.POINTER(ct.c_int32)), ("nv", ct.c_int), ("nf", ct.c_int), ("nc", ct.c_int)]


class Atlas:
    """Use as a context manager. The native atlas is released on exit."""
    def __init__(self, vertices, normals, faces, resolution=2048):
        self._handle = None
        v, n, f, _ = _arrays(vertices, normals, faces, None)
        self.resolution = int(resolution)
        self.count = len(v)
        lib = self._lib = native()
        lib.tx_layout.argtypes = [Mesh, ct.c_int, ct.POINTER(_View)]
        lib.tx_layout.restype = ct.c_void_p
        lib.tx_free.argtypes = [ct.c_void_p]
        lib.tx_free.restype = None
        lib.tx_bake.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p]
        lib.tx_bake.restype = ct.c_int
        view = _View()
        self._handle = lib.tx_layout(Mesh.wrap(v, n, f), self.resolution, ct.byref(view))
        if not self._handle:
            raise RuntimeError(lib.tx_error().decode("utf-8", "replace"))
        self.chart_count = view.nc
        self.indices = np.ctypeslib.as_array(view.index, (view.nv,)).copy()
        self.uvs = np.ctypeslib.as_array(view.uv, (view.nv, 2)).copy()
        self.faces = np.ctypeslib.as_array(view.faces, (view.nf, 3)).copy()

    def bake(self, colors, image=None, projection=None):
        """Vertex colors are sRGB floats in [0,255]. Projection rows hold image pixel x, y and blend weight."""
        if not self._handle:
            raise RuntimeError("The UV atlas was released.")
        paint = np.ascontiguousarray(colors, dtype=np.float32)
        if paint.shape != (self.count, 3) or not np.isfinite(paint).all():
            raise ValueError("Expected a finite color per original vertex.")
        coord = photo = None
        width = height = 0
        if projection is not None:
            xy = np.ascontiguousarray(projection, np.float32)
            if xy.shape != paint.shape or not np.isfinite(xy).all():
                raise ValueError("Expected a finite projection per original vertex.")
            rgb = np.ascontiguousarray(_rgb(image), np.uint8)
            height, width = rgb.shape[:2]
            coord, photo = xy.ctypes.data, rgb.ctypes.data
        pixels = np.empty((self.resolution, self.resolution, 3), np.uint8)
        if self._lib.tx_bake(self._handle, paint.ctypes.data, coord, photo, width, height, pixels.ctypes.data):
            raise RuntimeError(self._lib.tx_error().decode("utf-8", "replace"))
        return Image.fromarray(pixels)

    def close(self):
        if self._handle:
            self._lib.tx_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
