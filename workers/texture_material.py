"""Transfer repeatable reference material to hidden faces without projecting the face onto the back."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _wrap_seam(patch, overlap):
    """Find a low-error vertical seam through the overlap, with a small blend zone."""
    h, w, _ = patch.shape
    left, right = patch[:, :overlap], patch[:, -overlap:]
    error = np.sum((left-right)**2, axis=-1)
    loss = error[0]
    back = np.zeros((h, overlap), np.int32)
    col = np.arange(overlap)
    for y in range(1, h):
        before = np.pad(loss, 1, constant_values=1e10)
        options = np.stack((before[:-2], before[1:-1], before[2:]), axis=0)
        choice = options.argmin(0)
        back[y] = col+choice-1
        loss = error[y]+options[choice, col]
    path = np.empty(h, np.int32)
    path[-1] = loss.argmin()
    for y in range(h-1, 0, -1):
        path[y-1] = back[y, path[y]]
    mix = ndi.gaussian_filter((col[None, :] < path[:, None]).astype(np.float32), 1.4)[:, :, None]
    result = patch[:, :w-overlap].copy()
    result[:, :overlap] = right*mix+left*(1-mix)
    return result


def _tiles(photo, alpha, vertices, coords):
    # Search for interior patches spanning different colors and parts of the
    # object. Prefer common textures and downweight distinct central motifs.
    side = len(photo)
    valid = coords[:, 2] > .82
    if np.count_nonzero(valid) < 128:
        return []
    samples = coords[valid, :2]
    points = vertices[valid]
    candidates = []
    for fraction in (.085, .062, .038):
        r = max(12, round(side*fraction*.5))
        step = max(8, round(r*.68))
        for y in range(r, side-r+1, step):
            for x in range(r, side-r+1, step):
                if np.mean(alpha[y-r:y+r:4, x-r:x+r:4] > 200) < .999:
                    continue
                px = photo[y-r:y+r:3, x-r:x+r:3].astype(np.float32)
                avg = px.mean(axis=(0, 1))
                texture = px - ndi.gaussian_filter(px, (2., 2., 0.))
                texture_power = np.sqrt(np.mean(texture**2))
                color = avg / (avg.mean()+28)
                # Repetitive material patches have edge energy throughout the
                # window, unlike a single identifiable eye or logo.
                energy = ndi.uniform_filter(np.abs(texture).mean(2), max(3, r//6))
                uniformity = np.percentile(energy, 35)/(np.mean(energy)+1)
                distance = abs(x/side-.5)
                quality = (.33+min(.75, texture_power/25.))*(.38+uniformity)*(.46+3.5*distance)
                descriptor = np.array([distance*3.8, y/side*2.6, avg.mean()/120,
                                       color[0]*3, color[2]*3, texture_power/30], np.float32)
                candidates.append((quality, descriptor, avg, x, y, r))
        if len(candidates) >= 14:
            break
    if not candidates:
        return []
    desc = np.stack([c[1] for c in candidates])
    priority = np.array([c[0] for c in candidates])
    distance = np.full(len(candidates), 10., np.float32)
    tiles = []
    near = np.quantile(points[:, 2], .61)
    depth_span = np.ptp(points[:, 2])
    for _ in range(min(90, len(candidates))):
        score = priority*np.minimum(1., distance)
        best = int(score.argmax())
        if score[best] <= 0:
            break
        _, target, avg, x, y, r = candidates[best]
        priority[best] = 0
        mask = (np.abs(samples[:, 0]-x) < r) & (np.abs(samples[:, 1]-y) < r)
        if np.count_nonzero(mask) < 20:
            continue
        position = np.median(points[mask], axis=0)
        # Avoid near-camera features such as an emblem or a face. Material
        # away from the frontmost relief generalizes better around the back.
        if depth_span > .15 and position[2] > near:
            continue
        z0, z1 = np.quantile(points[mask, 2], (.05, .95))
        if z1-z0 > .125:
            continue  # A silhouette overlap would repeat two unrelated surfaces.
        if any((x-u)**2+(y-v)**2 < (1.6*r)**2 for _, _, _, u, v in tiles):
            continue
        # Keep a central patch from contributing a recognizable facial feature
        # if a similar, more peripheral material occurs elsewhere.
        distance = np.minimum(distance, np.sqrt(np.sum((desc-target)**2, axis=1)))
        patch = photo[y-r:y+r, x-r:x+r].astype(np.float32)
        overlap = max(5, int(.36*r))
        patch = _wrap_seam(patch, overlap)
        patch = _wrap_seam(patch.transpose(1, 0, 2), overlap).transpose(1, 0, 2).copy()
        low = ndi.gaussian_filter(patch, (r*.115, r*.115, 0.), mode="wrap")
        delta = patch-low + (low-avg)*.80
        tiles.append((position, avg, delta, x, y))
        if len(tiles) == 8:
            break
    return tiles


def synthesize(v, n, photo, alpha, projected, paint, trust, relief):
    """Mix a learned surface palette with seamless swatches of the original material."""
    lo = v.min(0)
    ext = v.max(0)-lo
    points = (v-lo-.5*ext)/max(ext.max(), 1e-8)
    bank = _tiles(photo, alpha, points, projected)
    hidden = trust < .98
    if not bank or not np.any(hidden):
        return paint
    print(f"TEXTURE Matching {len(bank)} local materials to hidden surfaces", flush=True)
    pos, norm, estimate = points[hidden], n[hidden], np.clip(paint[hidden], 0, 255)
    geo = relief[hidden]
    x, y, z = pos.T
    # World-space sampling ignores chart boundaries. Low-frequency warping
    # and three rotated projections soften visible repetitions in the source.
    u = x+.009*np.sin(36*y+11*z)+.005*np.sin(23*z+15*x)
    v0 = y+.008*np.sin(30*z+14*x)+.004*np.sin(21*x-20*y)
    w = z+.009*np.sin(31*x-17*y)+.005*np.sin(28*y+20*z)
    slopes = np.abs(norm)**3
    slopes /= np.maximum(.001, np.linalg.norm(slopes, axis=1, keepdims=True))
    estimates = []
    color = estimate/(estimate.mean(axis=1, keepdims=True)+35)
    for center, avg, _, _, _ in bank:
        chroma = avg/(avg.mean()+35)
        dy = (y-center[1])/.175
        dx = (np.abs(x)-abs(center[0]))/.15
        cd = (color-chroma)/.33
        lum = (estimate.mean(axis=1)-avg.mean())/92
        estimates.append(-(dy*dy+dx*dx+np.sum(cd*cd, axis=1)+lum*lum)*3.1)
    scores = np.stack(estimates)
    scores = np.exp(scores-scores.max(axis=0))
    scores /= np.maximum(.001, scores.sum(axis=0))
    factor = 1/np.sqrt(np.maximum(.001, (scores*scores).sum(axis=0)))
    field = np.zeros_like(estimate)
    base = np.zeros_like(estimate)
    for index, (_, avg, tile, _, _) in enumerate(bank):
        mask = scores[index] > .025
        if not np.any(mask):
            continue
        mix = scores[index, mask, None]
        base[mask] += mix*avg
        channels = np.zeros((int(mask.sum()), 3), dtype=np.float32)
        stride = np.float32(len(photo)*.97)
        for axis, (s, t) in enumerate(((w, v0), (u, w), (u, v0))):
            angle = index*1.021+axis*.293
            cs, sn = np.float32(np.cos(angle)), np.float32(np.sin(angle))
            a, b = s[mask], t[mask]
            uv = np.stack([(sn*a-cs*b)*stride+37*axis, (cs*a+sn*b)*stride+73*index])
            for j in range(3):
                channels[:, j] += slopes[mask, axis]*ndi.map_coordinates(
                    tile[:, :, j], uv, mode="grid-wrap", order=1)
        field[mask] += channels*mix
    detail = np.clip(field*factor[:, None], -122, 116)
    # Let sharp physical ridges and painted tips carry their own surface
    # contrast. Broader, unseen areas benefit from stronger material grain.
    amount = np.clip(1.-np.abs(geo[:, 0])*.74-geo[:, 2]*.54, .18, 1.)
    visibility = 1-trust[hidden, None]
    variation = detail*(.88*amount[:, None])
    weight = .59*amount[:, None]
    adjusted = estimate*(1-weight)+base*weight+variation
    paint[hidden] = estimate + (adjusted-estimate)*visibility
    return np.clip(paint, 0, 255)
