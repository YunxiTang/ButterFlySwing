"""Procedural visual meshes for the balisong (render only; physics uses the boxes in knife.py).

Regenerate the OBJ files in assets/meshes after changing BalisongParams dimensions:

    uv run --with trimesh --with shapely --with mapbox-earcut -m metamotivo.envs.balisong.mesh_gen

Frames match knife.py: blade meshes are in the knife frame (x along the blade, spine +y, edge -y,
z normal to the blade face), handle meshes are in their handle frame (pivot at the origin, closed
configuration, handle along +x). Every mesh is a closed solid so MuJoCo can compile it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .knife import BalisongParams

MESH_DIR = Path(__file__).parent / "assets" / "meshes"


# ---------------------------------------------------------------------------------------------
# blade: lofted cross sections, split along the grind line into a satin flat and a polished bevel
# ---------------------------------------------------------------------------------------------


def _loft(sections: np.ndarray):
    """sections: (n_slices, k, 3) closed cross-section loops -> watertight (verts, faces)."""
    n, k, _ = sections.shape
    verts = sections.reshape(-1, 3)
    faces = []
    for i in range(n - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            c, d = a + k, b + k
            faces += [[a, b, c], [b, d, c]]  # outward for counter-clockwise (y, z) loops
    # end caps (fans around the centroid of the first and last loops)
    for idx, flip in ((0, True), (n - 1, False)):
        center = len(verts)
        verts = np.vstack([verts, sections[idx].mean(0)])
        for j in range(k):
            a, b = idx * k + j, idx * k + (j + 1) % k
            faces.append([center, b, a] if flip else [center, a, b])
    return verts, np.array(faces)


def blade_meshes(p: BalisongParams, n_slices: int = 90):
    L, w, t = p.blade_length, p.blade_width, p.blade_thickness
    x0 = 0.008  # blade starts in front of the tang
    x_plunge, x_clip, x_belly = 0.016, 0.064, 0.050
    y_tip = 0.0025
    xs = np.concatenate([np.linspace(x0, L - 0.004, n_slices - 6), np.linspace(L - 0.0035, L, 6)])
    u = (xs - x0) / (L - x0)

    # spine: straight, then a convex drop to the point
    s = np.clip((xs - x_clip) / (L - x_clip), 0, 1)
    y_s = w / 2 - (w / 2 - y_tip) * s**1.7
    # edge: straight, then a belly rising to the point
    e = np.clip((xs - x_belly) / (L - x_belly), 0, 1)
    y_e = -w / 2 + (y_tip + w / 2) * e**2.3
    # flat grind line at ~55% of the height, converging into the point
    y_g = np.minimum(y_e + 0.55 * w, y_s - 0.15 * (y_s - y_e))
    # thickness: distal taper at the spine, sharpened edge after the plunge line
    h_s = t / 2 * (1 - 0.45 * u**2)
    plunge = np.clip((xs - x_plunge) / 0.004, 0, 1)
    h_e = h_s * (1 - plunge) + 0.00015 * plunge
    # tip: shrink everything to a point
    tipw = np.clip((L - xs) / 0.0035, 0.02, 1)
    h_s, h_e = h_s * np.minimum(1, tipw * 1.5), h_e * np.minimum(1, tipw * 1.5)

    def ring(ys, ye, hs, he):
        return np.stack(
            [
                np.stack([xs, ys, hs], -1),
                np.stack([xs, ye, he], -1),
                np.stack([xs, ye, -he], -1),
                np.stack([xs, ys, -hs], -1),
            ],
            1,
        )

    flat = _loft(ring(y_s, y_g, h_s, h_s))  # spine -> grind line, full thickness
    bevel = _loft(ring(y_g, y_e, h_s, h_e))  # grind line -> edge, tapering to the edge
    return {"blade_flat": flat, "blade_bevel": bevel}


# ---------------------------------------------------------------------------------------------
# tang and handles: extruded 2D outlines (shapely + trimesh)
# ---------------------------------------------------------------------------------------------


def _extrude(poly, z0: float, z1: float):
    import trimesh

    m = trimesh.creation.extrude_polygon(poly, z1 - z0)
    m.apply_translation([0, 0, z0])
    return m.vertices, m.faces


def tang_mesh(p: BalisongParams):
    from shapely.geometry import box

    w, t = p.blade_width, p.blade_thickness
    poly = box(-p.tang_back + 0.003, -w / 2 + 0.003, 0.0085, w / 2 - 0.003).buffer(0.003, quad_segs=8)
    return {"tang": _extrude(poly, -t / 2, t / 2)}


def handle_meshes(p: BalisongParams, outer_sign: int, prefix: str):
    """U-channel handle: two skeletonized side walls joined by a back spacer on the outer side."""
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union

    hw, ht = p.handle_width, p.handle_thickness
    x_end = p.handle_length - p.pivot_inset
    wall = 0.0022  # side wall (liner) thickness
    r = hw / 2

    outline = unary_union([Point(0, 0).buffer(r, quad_segs=24), box(0, -r, x_end - 0.0025, r).buffer(0.0025, quad_segs=6)])
    # pivot hole and skeleton slots
    holes = [Point(0, 0).buffer(0.0022, quad_segs=12)]
    slot_len, slot_w = 0.017, 0.0048
    for xc in np.linspace(0.026, x_end - 0.024, 5):
        holes.append(LineString([(xc - slot_len / 2, 0), (xc + slot_len / 2, 0)]).buffer(slot_w / 2, quad_segs=10))
    side = outline.difference(unary_union(holes))

    parts = [_extrude(side, ht / 2 - wall, ht / 2), _extrude(side, -ht / 2, -ht / 2 + wall)]
    # back spacer on the outer side, between the walls
    y_out = outer_sign * (r - 0.001)
    spacer = box(0.007, min(y_out, y_out - outer_sign * 0.002), x_end - 0.001, max(y_out, y_out - outer_sign * 0.002))
    parts.append(_extrude(spacer, -ht / 2 + wall, ht / 2 - wall))
    return {f"{prefix}_handle": _merge(parts)}


def hardware_meshes(p: BalisongParams):
    """Torx-style pivot screw head and a small handle screw (one side; mirrored with a geom quat)."""
    from shapely.geometry import Point

    pivot = Point(0, 0).buffer(0.0034, quad_segs=24).difference(_torx(0.0014))
    screw = Point(0, 0).buffer(0.0017, quad_segs=16).difference(_torx(0.0007))
    return {"pivot_screw": _extrude(pivot, 0, 0.0007), "handle_screw": _extrude(screw, 0, 0.0005)}


def _torx(r):
    from shapely.geometry import Point
    from shapely.ops import unary_union

    lobes = [Point(r * 0.55 * np.cos(a), r * 0.55 * np.sin(a)).buffer(r * 0.45, quad_segs=6) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
    return unary_union(lobes + [Point(0, 0).buffer(r * 0.6, quad_segs=8)])


def _merge(parts):
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def generate(p: BalisongParams | None = None, out_dir: Path = MESH_DIR) -> list[Path]:
    import trimesh

    p = p or BalisongParams()
    meshes = {}
    meshes.update(blade_meshes(p))
    meshes.update(tang_mesh(p))
    meshes.update(handle_meshes(p, outer_sign=-1, prefix="bite"))
    meshes.update(handle_meshes(p, outer_sign=+1, prefix="safe"))
    meshes.update(hardware_meshes(p))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (v, f) in meshes.items():
        m = trimesh.Trimesh(v, f, process=False)  # no vertex merging: the blade tip has near-coincident vertices
        if m.volume < 0:  # faces are consistently wound by construction; fix a global inside-out
            m.invert()
        path = out_dir / f"{name}.obj"
        m.export(path)
        paths.append(path)
        print(f"{name:14s} {len(m.vertices):5d} verts  volume={m.volume * 1e6:7.3f} cm^3")
    return paths


if __name__ == "__main__":
    generate()
