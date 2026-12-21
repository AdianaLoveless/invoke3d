"""Register a single cutout with an imported, Y-up 3D subject using its silhouette and relief."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize

from texture_preview import Mesh, native


def read_cutout(path):
    with Image.open(path) as reader:
        rgba = reader.convert("RGBA")
    alpha = rgba.getchannel("A")
    box = alpha.point(lambda a: 255 if a > 127 else 0).getbbox()
    if not box:
        raise ValueError("Texture source has no visible foreground.")
    if alpha.getextrema()[0] >= 128:
        raise ValueError("Texture transfer requires a cutout with a transparent background.")
    piece = rgba.crop(box)
    side = max(piece.size)
    if side < 32:
        raise ValueError("The visible subject is too small for texture transfer.")
    edge = min(2048, max(512, round(side * 1.12)))
    scale = edge * .89 / side
    piece = piece.resize(tuple(max(1, int(round(q * scale))) for q in piece.size), Image.Resampling.LANCZOS)
    result = Image.new("RGBA", (edge, edge))
    result.paste(piece, ((edge-piece.width)//2, (edge-piece.height)//2))
    return np.asarray(result)


def rotation(pose):
    yaw, pitch, roll = pose[:3]
    eye = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), np.cos(yaw)*np.cos(pitch)])
    right = np.array([np.cos(yaw), 0., -np.sin(yaw)])
    up = np.cross(eye, right)
    cs, sn = np.cos(roll), np.sin(roll)
    return np.stack((right*cs + up*sn, up*cs - right*sn, eye), axis=1).astype(np.float32)


def project(points, pose, target):
    p = points @ rotation(pose)
    p[:, 1] *= -1
    perspective = np.float32(pose[3])
    p[:, :2] /= np.maximum(.25, 1 - p[:, 2:3]*perspective)
    # Use independent extents for the seed projection, bounded by a mild aspect prior.
    x, y = p[:, 0], p[:, 1]
    lo = np.array((x.min(), y.min()), np.float32)
    hi = np.array((x.max(), y.max()), np.float32)
    scale = target / np.maximum(hi-lo, 1e-6)
    iso = np.sqrt(scale[0] * scale[1])
    scale = np.clip(scale, iso*.82, iso*1.22)
    scale *= np.asarray(pose[4:6], np.float32)
    p[:, :2] -= (hi+lo)*.5
    p[:, :2] *= scale
    p[:, :2] += np.asarray(pose[6:8], np.float32)+.5
    return p


def estimate_pose(points, rgba):
    y, x = np.nonzero(rgba[:, :, 3] > 127)
    target = np.array((np.ptp(x)+1, np.ptp(y)+1), np.float32) / len(rgba)
    size = 164
    mask = np.array(Image.fromarray(rgba[:, :, 3]).resize((size, size), Image.Resampling.BOX), np.float32)/255
    mask = ndi.gaussian_filter(mask, .96)
    if len(points) > 105000:
        # Deterministic subsampling keeps pose search independent of mesh density.
        sample = points[np.random.default_rng(7).choice(len(points), 105000, replace=False)]
    else:
        sample = points
    grid = np.zeros((size, size), np.float32)
    blur = np.empty_like(grid)
    center = np.array([0, 0, 0, .15, 1, 1, 0, 0], np.float32)
    widths = np.array([.5, .33, .14, .6, .15, .15, .085, .085], np.float32)

    def score(param):
        p = project(sample, param, target)
        rounded = np.clip(np.floor(p[:, :2]*size), 0, size-1).astype(np.int32)
        grid.fill(0)
        grid[rounded[:, 1], rounded[:, 0]] = 1.
        ndi.gaussian_filter(grid, .95, output=blur)
        q = np.clip(blur*1.32, 0., 1.)
        dist = np.square(q-mask).mean()
        return float(dist + .0017*np.square((param-center)/widths).sum())

    if len(sample) < 2000:
        return center, target
    bounds = [(-.54, .54), (-.37, .37), (-.14, .14), (0., .78),
              (.84, 1.16), (.84, 1.16), (-.085, .085), (-.085, .085)]
    result = minimize(score, center, method="Powell", bounds=bounds,
                      options=dict(xtol=.003, ftol=.005, maxiter=5, maxfev=250))
    return result.x.astype(np.float32), target


def raster(v, n, f, p, orient, size):
    lib = native()
    screen = p.copy()
    screen[:, :2] = screen[:, :2]*size - .5
    surf = np.empty((size, size, 4), np.float32)
    if lib.tx_raster(Mesh.wrap(v, n, f), screen.ctypes.data, orient.ctypes.data,
                     surf.ctypes.data, size, size):
        raise RuntimeError(lib.tx_error().decode("utf-8", "replace"))
    return surf


def landmarks(surf, rgba, debug=None):
    """Return a smooth geometry-to-photo displacement field in normalized coordinates."""
    from skimage.registration import optical_flow_tvl1
    size = 384
    factor = len(surf)//size
    field = surf[factor//2::factor, factor//2::factor]
    visible = field[:, :, 3] > -1.e16
    ref = np.asarray(Image.fromarray(rgba).resize((size, size), Image.Resampling.LANCZOS), np.float32)
    ref_mask = ref[:, :, 3] > 127
    ref_light = np.einsum("ijk,k->ij", ref[:, :, :3], np.array([.27,.60,.13], np.float32))
    nx, ny, nz = field[:, :, :3].transpose(2, 0, 1)
    # Compare locally normalized contrast. A dark painted region can retain the
    # same creases as a bright one even when their absolute values differ.
    proxy = np.clip(112+70*nx+94*ny+65*nz, 8, 255)

    def descriptor(luma, valid):
        m = valid.astype(np.float32)
        at = np.log1p(luma)
        envelope = ndi.gaussian_filter(m, 8)
        center = ndi.gaussian_filter(at*m, 8)/np.maximum(.01, envelope)
        hi = (at-center)*m
        local = np.sqrt(ndi.gaussian_filter(hi*hi, 8)+.014)
        contrast = ndi.gaussian_filter(np.clip(hi/local, -2., 2.), .85)
        return ndi.gaussian_filter(m, 1.25)*.72 + contrast*.145

    a = descriptor(proxy, visible)
    b = descriptor(ref_light, ref_mask)
    flow = optical_flow_tvl1(a, b, attachment=11., tightness=.35,
                             num_warp=6, num_iter=9, prefilter=True, dtype=np.float32)
    flow = ndi.gaussian_filter(flow, (0, 3., 3.))
    flow = np.clip(flow, -size*.108, size*.108)
    if debug:
        yy, xx = np.indices((size, size), dtype=np.float32)
        sample = np.stack([yy+flow[0], xx+flow[1]])
        adjusted = np.stack([ndi.map_coordinates(ref[:, :, i], sample, order=1) for i in range(3)], axis=2)
        grey = np.repeat(np.where(visible, proxy, 15.)[:, :, None], 3, axis=2)
        comparison = np.hstack([ref[:, :, :3], grey, (ref[:, :, :3]+grey)*.5, (adjusted+grey)*.5])
        Image.fromarray(np.clip(comparison, 0, 255).astype(np.uint8)).save(debug)
    return flow/size


def register(v, n, f, rgba, debug=None):
    lo = v.min(0)
    extent = v.max(0)-lo
    points = (v-lo-extent*.5)/max(extent.max(), 1.e-8)
    pose, target = estimate_pose(points, rgba)
    print(f"TEXTURE Camera yaw {np.rad2deg(pose[0]):.1f}, pitch {np.rad2deg(pose[1]):.1f}, "
          f"perspective {pose[3]:.2f}", flush=True)
    p = project(points, pose, target)
    orient = n @ rotation(pose)
    side = 1536
    surf = raster(v, n, f, p, orient, side)
    print("TEXTURE Aligning the cutout to visible surface detail", flush=True)
    flow = landmarks(surf, rgba, debug)
    warp = p[:, :2].copy()
    quarter = warp[:, ::-1].T * flow.shape[1] - .5
    warp[:, 0] += ndi.map_coordinates(flow[1], quarter, mode="nearest", order=1)
    warp[:, 1] += ndi.map_coordinates(flow[0], quarter, mode="nearest", order=1)
    np.clip(warp, 0, 1, out=warp)
    # Visibility comes from the first physical surface along the original ray.
    # No warped source pixel can paint a hidden second layer through this test.
    x, y = np.clip(p[:, :2]*side, 0, side-1).astype(np.int32).T
    best = np.full(len(v), 1.e9, np.float32)
    for dx, dy in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
        hit = surf[np.clip(y+dy, 0, side-1), np.clip(x+dx, 0, side-1)]
        delta = np.abs(hit[:, 3]-p[:, 2])*side
        np.minimum(best, delta, out=best)
    view = np.clip((orient[:, 2]+.025)*4., 0, 1)
    conf = np.clip(2.0 - best*.69, 0, 1)*view
    conf *= ((p[:, :2] >= 0) & (p[:, :2] <= 1)).all(axis=1)
    coords = warp[:, ::-1].T * len(rgba) - .5
    opacity = ndi.map_coordinates(rgba[:, :, 3], coords, mode="nearest", order=1)
    conf *= np.clip((opacity.astype(np.float32)-96)/125., 0, 1)
    if conf.max() < .5:
        raise ValueError("No visible geometry matched the source. Check the cutout and mesh orientation.")
    pixel_uv = np.empty_like(p)
    pixel_uv[:, :2] = np.clip(warp*len(rgba)-.5, 0, len(rgba)-1)
    pixel_uv[:, 2] = conf
    print(f"TEXTURE Visible color samples: {np.count_nonzero(conf > .5):,} of {len(v):,}", flush=True)
    return pixel_uv
