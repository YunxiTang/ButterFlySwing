"""Render a balisong clip exported by scripts/balisong/export_blender.py with Blender (Cycles).

    blender -b -P scripts/balisong/blender_render.py -- --clip_dir runs/td_jepa_balisong/blender --clip open \
        --out runs/td_jepa_balisong/blender/open.mp4 [--speed 0.5] [--preview]

Builds the hand and knife from the exported visual geoms (studio materials: white plastic hand, rubber
fingertips, steel blade with a polished bevel, dark anodised handles), keys their poses per control step,
lights the scene with a soft three-point setup over a dark backdrop, follows the hand with a smoothed
camera, renders PNG frames and encodes them with ffmpeg. --preview renders 4 stills at low quality instead.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_lighting import PRESETS  # noqa: E402

MESH, CYLINDER, BOX, SPHERE, CAPSULE = 7, 5, 6, 2, 3


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--clip_dir", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--speed", type=float, default=0.5, help="playback speed relative to real time")
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=804, help="1920x804 = 2.39:1 widescreen")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--side", type=float, default=1.0, help="+1 / -1: which side of the hand the camera is on")
    p.add_argument("--azimuth", type=float, default=40.0, help="camera angle from the fingertip direction (deg)")
    p.add_argument("--elevation", type=float, default=38.0, help="38 = overview from above; ~10 = low, wall in view")
    p.add_argument("--distance", type=float, default=0.0, help="camera distance; 0 = auto: the whole hand and knife stay in frame")
    p.add_argument("--margin", type=float, default=0.7, help="auto distance: fraction of the half-frame the subject may fill")
    p.add_argument("--lens", type=float, default=70.0)
    p.add_argument("--orbit", type=float, default=15.0, help="slow camera orbit over the clip (deg)")
    p.add_argument("--engine", choices=["cycles", "eevee"], default="cycles", help="eevee: much faster, rasterised")
    p.add_argument("--blinds", action="store_true", help="throw a slatted light pattern on the set")
    p.add_argument("--dome", default="studio", help="bundled Blender HDRI used as a dome light (studio, interior, ...)")
    p.add_argument("--dome_strength", type=float, default=0.8)
    p.add_argument("--preset", choices=["default", "white", *PRESETS], default="default",
                   help="lighting preset from blender_lighting.py; default = the dome + soft key set; white = a fixed camera, matte "
                        "materials and only the shadow on a white ground, as in the videos of github.com/YunxiTang/hm-ddp")
    p.add_argument("--preset_scale", type=float, default=1.0, help="scale the preset's light positions")
    p.add_argument("--plain", action="store_true", help="no vignette and film grain (grain makes GIFs 3x larger)")
    p.add_argument("--captions", action="store_true", help="show the commanded trick (export_six.py jsons)")
    p.add_argument("--frames", type=int, nargs=2, help="only these video frames, as PNGs")
    p.add_argument("--stills", type=int, nargs="+", help="only these control steps, as PNGs <out>_<step>.png (for figures)")
    p.add_argument("--preview", action="store_true")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return p.parse_args(argv)


# ----------------------------------------------------------------------------------------------- materials


def principled(name, base, metallic=0.0, roughness=0.5, coat=0.0, anisotropic=0.0, specular=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Anisotropic"].default_value = anisotropic
    b.inputs["Specular IOR Level"].default_value = specular
    return m


def make_white_materials():
    def matte(name, *srgb):
        return principled(name, [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb], roughness=0.45)

    steel = matte("steel", 0.46, 0.48, 0.51)
    return {"hand": matte("hand_shell", 0.7, 0.7, 0.7), "pad": matte("finger_pad", 0.2, 0.2, 0.2), "steel": steel,
            "bevel": matte("bevel", 0.66, 0.68, 0.71), "handle": matte("handle", 0.2, 0.2, 0.2), "hardware": steel}


def white_set(sc, center: Vector, floor_z: float, azimuth: float, d: float) -> None:
    """Three studio lights round the camera direction (azimuth from the camera to the subject, rad) and a floor that only catches shadows."""
    for ob in [o for o in sc.objects if o.type == "LIGHT" or o.name in ("table", "wall", "bounce_card")]:
        bpy.data.objects.remove(ob, do_unlink=True)
    me = bpy.data.meshes.new("floor")
    me.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(principled("floor", (0.604, 0.604, 0.604), roughness=0.9))
    floor = bpy.data.objects.new("floor", me)
    sc.collection.objects.link(floor)
    floor.location.z, floor.is_shadow_catcher = floor_z, True
    r = 1.3 * d
    for name, off, elevation, power, size, shadow, color in (
        ("key", -45, 55, 35, 0.3, True, (1, 1, 1)),
        ("fill", 60, 20, 5, 1.2, False, (0.95, 0.97, 1)),
        ("rim", 160, 45, 25, 0.6, False, (1, 0.98, 0.95)),
    ):
        az, el = azimuth + math.radians(off), math.radians(elevation)
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape, ld.size, ld.energy, ld.use_shadow, ld.color = "DISK", size * d, power * r * r, shadow, color
        ob = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(ob)
        ob.location = center - r * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)))
        ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new("white")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.08
    sc.world = world


def make_materials():
    return {
        "hand": principled("hand_shell", (0.72, 0.73, 0.75), metallic=0.35, roughness=0.42, coat=0.12, anisotropic=0.15),
        "pad": principled("finger_pad", (0.025, 0.025, 0.028), roughness=0.62),
        "steel": principled("blade_steel", (0.78, 0.79, 0.80), metallic=1.0, roughness=0.24, anisotropic=0.6),
        "bevel": principled("blade_bevel", (0.93, 0.93, 0.94), metallic=1.0, roughness=0.07),
        "handle": principled("handle_anodised", (0.06, 0.075, 0.11), metallic=1.0, roughness=0.33),
        "hardware": principled("pins_screws", (0.85, 0.85, 0.86), metallic=1.0, roughness=0.18),
        "floor": principled("backdrop", (0.05, 0.05, 0.055), roughness=1.0, specular=0.0),
    }


def material_for(g: dict, mats: dict):
    mat = g["material"]
    if "bevel" in mat:
        return mats["bevel"]
    if "handle" in mat:
        return mats["handle"]
    if "hardware" in mat:
        return mats["hardware"]
    if "steel" in mat:
        return mats["steel"]
    r, gr, b = g["rgba"][:3]
    return mats["pad"] if gr > 0.9 and r < 0.3 else mats["hand"]


# ----------------------------------------------------------------------------------------------- geometry


def build_mesh(name: str, g: dict, arrays) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    i = g["index"]
    if g["type"] == MESH:
        v, f = arrays[f"verts_{i}"], arrays[f"faces_{i}"]
        me.from_pydata(v.tolist(), [], f.tolist())
    else:
        bm = bmesh.new()
        s = g["size"]
        if g["type"] == CYLINDER:
            bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=s[0], radius2=s[0], depth=2 * s[1])
        elif g["type"] == BOX:
            bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, vec=Vector((2 * s[0], 2 * s[1], 2 * s[2])), verts=bm.verts)
        elif g["type"] in (SPHERE, CAPSULE):
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=s[0])
        bm.to_mesh(me)
        bm.free()
    me.validate()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    return me


def smooth_path(x: np.ndarray, alpha: float) -> np.ndarray:
    """Zero-lag exponential smoothing (forward then backward)."""
    y = x.copy()
    for t in range(1, len(y)):
        y[t] = alpha * y[t - 1] + (1 - alpha) * y[t]
    for t in range(len(y) - 2, -1, -1):
        y[t] = alpha * y[t + 1] + (1 - alpha) * y[t]
    return y


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v (..., 3) by unit quaternions q (..., 4) in wxyz order."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def auto_distance(corners, cam_dir, target, orbit, side, lens, aspect, margin) -> float:
    """Per control step: smallest camera distance (along cam_dir, orbiting about z) that keeps every point in frame."""
    T = corners.shape[0]
    tx = 18.0 / lens * margin  # Blender fits the 36 mm sensor to the image width
    ty = tx / aspect
    d_need = np.zeros(T)
    for t in range(T):
        phi = math.radians(orbit * (t / max(T - 1, 1) - 0.5)) * side
        cphi, sphi = math.cos(phi), math.sin(phi)
        d = np.array([cphi * cam_dir[0] - sphi * cam_dir[1], sphi * cam_dir[0] + cphi * cam_dir[1], cam_dir[2]])
        fwd = -d
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        upc = np.cross(right, fwd)
        rel = corners[t] - target[t]
        x, y, z = np.abs(rel @ right), np.abs(rel @ upc), rel @ fwd
        d_need[t] = float(np.max(np.maximum(x / tx, y / ty) - z))
    return d_need


# ----------------------------------------------------------------------------------------------- scene


def main() -> None:
    a = parse()
    clip_dir = Path(a.clip_dir)
    white = a.preset == "white"
    if white:
        a.orbit = 0.0
    info = json.loads((clip_dir / "geometry.json").read_text())
    arrays = np.load(clip_dir / "geometry.npz")
    clip = np.load(clip_dir / f"{a.clip}.npz")
    pos, quat, palm, knife, dt = clip["pos"], clip["quat"], clip["palm"], clip["knife"], float(clip["dt"])
    T = len(pos)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats = make_white_materials() if white else make_materials()

    # hand + knife, keyed per control step
    step = a.fps * dt / a.speed  # video frames per control step
    objs = []
    for i, g in enumerate(info):
        g["index"] = i
        ob = bpy.data.objects.new(g["name"].replace("/", "_"), build_mesh(g["name"], g, arrays))
        ob.data.materials.append(material_for(g, mats))
        ob.rotation_mode = "QUATERNION"
        sc.collection.objects.link(ob)
        objs.append(ob)
    loc_corners = []
    for ob in objs:
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        idx = np.linspace(0, len(co) - 1, 48).astype(int)  # a spread of real surface points
        loc_corners.append(co[idx])
    loc_corners = np.stack(loc_corners)  # (G, 48, 3)
    corners = pos[:, :, None, :] + quat_rotate(quat[:, :, None, :], loc_corners[None])  # (T, G, 8, 3)
    corners = corners.reshape(T, -1, 3)
    for i, ob in enumerate(objs):
        q_prev = None
        for t in range(T):
            q = Quaternion(quat[t, i].tolist())
            if q_prev is not None and q.dot(q_prev) < 0:
                q.negate()
            q_prev = q
            f = 1 + t * step
            ob.location = pos[t, i].tolist()
            ob.rotation_quaternion = q
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_quaternion", frame=f)
        ad = ob.animation_data
        if ad and ad.action:
            for fc in getattr(ad.action, "fcurves", []):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    sc.frame_start, sc.frame_end = 1, int(1 + (T - 1) * step)
    sc.render.fps = a.fps

    # camera: follows a smoothed point between palm and knife, from a fixed direction relative to the hand
    names = [g["body"] for g in info]
    tip = [i for i, n in enumerate(names) if n.endswith("middle_DP")]
    fwd = (pos[:, tip].mean(1) - palm).mean(0)
    up = Vector((0, 0, 1))
    fwd = Vector((fwd[0], fwd[1], 0)).normalized()
    side = up.cross(fwd) * a.side
    az, el = math.radians(a.azimuth), math.radians(a.elevation)
    cam_dir = (fwd * math.cos(az) + side * math.sin(az)) * math.cos(el) + up * math.sin(el)
    target = smooth_path(0.45 * palm + 0.55 * knife, 0.97)
    if white:
        target[:] = (corners.min((0, 1)) + corners.max((0, 1))) / 2
    r_w, r_h = a.width, a.height
    tgt = bpy.data.objects.new("cam_target", None)
    sc.collection.objects.link(tgt)
    for t in range(0, T, 2):
        tgt.location = target[t].tolist()
        tgt.keyframe_insert("location", frame=1 + t * step)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = a.lens
    cam_data.dof.use_dof = not white
    focus = bpy.data.objects.new("focus", None)
    sc.collection.objects.link(focus)
    kf = smooth_path(knife, 0.9)
    for t in range(0, T, 2):
        focus.location = kf[t].tolist()
        focus.keyframe_insert("location", frame=1 + t * step)
    cam_data.dof.focus_object = focus
    cam_data.dof.aperture_fstop = 5.6
    rig = bpy.data.objects.new("orbit", None)  # slow dolly around the hand; the lights stay put
    sc.collection.objects.link(rig)
    rig.parent = tgt
    rig.rotation_mode = "XYZ"
    f_end = int(1 + (T - 1) * step)
    for f, ang in ((1, -a.orbit / 2), (f_end, a.orbit / 2)):
        rig.rotation_euler = (0, 0, math.radians(ang) * a.side)
        rig.keyframe_insert("rotation_euler", frame=f)
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    cam.parent = rig
    need = auto_distance(corners, np.array(cam_dir), target, a.orbit, a.side, a.lens, r_w / r_h, a.margin)
    w = max(1, int(0.4 / dt))  # look 0.4 s (sim time) both ways, so the camera eases back before the knife swings out
    need_w = np.array([need[max(0, t - w): t + w + 1].max() for t in range(T)])
    dist_t = np.maximum(smooth_path(need_w, 0.95), need)
    dist_t = np.maximum(dist_t, a.distance)
    if white:
        dist_t[:] = dist_t.max()
    dist = float(dist_t.mean())
    print(f"camera distance {dist_t.min():.3f}..{dist_t.max():.3f} m (auto)", flush=True)
    for t in range(0, T, 2):
        cam.location = cam_dir * float(dist_t[t])
        cam.keyframe_insert("location", frame=1 + t * step)
    tc = cam.constraints.new("TRACK_TO")
    tc.target, tc.track_axis, tc.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    sc.camera = cam

    # set: a dark slate tabletop under the hand, a dark wall behind it with a slice of light through blinds,
    # and small warm / teal practicals far back that the depth of field turns into bokeh
    c = Vector(target.mean(0).tolist())
    floor_z = float(pos[:, :, 2].min()) - 0.28
    back = -Vector((cam_dir.x, cam_dir.y, 0)).normalized()
    right = up.cross(back)
    overview = a.elevation > 20.0  # from above the wall is out of frame: it only bounces light
    wall_d = 0.75 if overview else 1.6

    def quad(name, center, ax_u, ax_v, mat, **vis):
        me = bpy.data.meshes.new(name)
        vs = [center - ax_u - ax_v, center + ax_u - ax_v, center + ax_u + ax_v, center - ax_u + ax_v]
        me.from_pydata([tuple(v) for v in vs], [], [(0, 1, 2, 3)])
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        for k, v in vis.items():
            setattr(ob, k, v)
        sc.collection.objects.link(ob)
        return ob

    def noisy(name, base_lo, base_hi, rough_lo, rough_hi, scale, bump):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Specular IOR Level"].default_value = 0.4
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 8.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*base_lo, 1)
        ramp.color_ramp.elements[1].color = (*base_hi, 1)
        nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = rough_lo, rough_hi
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    slate = noisy("slate", (0.06, 0.06, 0.065), (0.12, 0.115, 0.11), 0.45, 0.75, 18.0, 0.05)
    plaster = noisy("wall", (0.18, 0.17, 0.16), (0.25, 0.24, 0.22), 0.8, 1.0, 6.0, 0.1)
    table_c = c + back * (wall_d / 2 - 0.5) + up * (floor_z - c.z)
    quad("table", table_c, right * 3.0, back * (wall_d / 2 + 0.5), slate)
    wall_c = c + back * wall_d + up * (floor_z - c.z + 1.2)
    quad("wall", wall_c, right * 3.0, up * 1.2, plaster)
    # white bounce card on the fill side, unseen by the camera: lifts and softens the shadow side
    card_mat = principled("bounce_card", (0.85, 0.85, 0.85), roughness=1.0, specular=0.0)
    card_c = c + up.cross(back) * -0.55 + up * 0.15 - back * 0.1
    cdir = (c - card_c).normalized()
    cu = cdir.cross(up).normalized()
    cv = cu.cross(cdir).normalized()
    quad("bounce_card", card_c, cu * 0.4, cv * 0.4, card_mat, visible_camera=False)

    # the part of the wall the camera sees: centre ray hit point and half extents there
    el_r = math.radians(a.elevation)
    seen = c + back * wall_d + up * (-math.tan(el_r) * wall_d)
    half_w = 18.0 / a.lens * (dist + wall_d)
    half_h = half_w * r_h / r_w
    seen_lo = max(floor_z + 0.02, seen.z - half_h)
    if a.blinds:
        # blinds: a slatted panel between a spot light and the wall, invisible to the camera
        blind_mat = principled("blind", (0.0, 0.0, 0.0), roughness=1.0)
        if overview:
            light_pos = c + back * 0.5 - right * 0.9 + up * 1.3
            wall_hit = c + back * 0.12 + right * 0.05 + up * (floor_z - c.z)
        else:
            light_pos = c + back * 0.3 - right * 1.3 + up * 0.7
            wall_hit = Vector((seen.x, seen.y, 0)) + right * (0.35 * half_w) + up * (seen_lo + 0.9 * (seen.z + half_h - seen_lo))
        ray = (wall_hit - light_pos).normalized()
        panel_c = light_pos + ray * 0.45
        pu = ray.cross(up).normalized()
        pv = pu.cross(ray).normalized()
        for k in range(-7, 8):
            gap = 0.028 if overview else 0.05
            quad(f"slat{k}", panel_c + pv * (k * gap), pu * 0.4, pv * (0.32 * gap), blind_mat,
                 visible_camera=False, visible_glossy=False)
        bl = bpy.data.lights.new("blinds_spot", "SPOT")
        bl.energy, bl.color, bl.spot_size, bl.spot_blend, bl.shadow_soft_size = 60.0, (1.0, 0.78, 0.55), math.radians(40), 0.4, 0.01
        blo = bpy.data.objects.new("blinds_spot", bl)
        sc.collection.objects.link(blo)
        blo.location = light_pos
        hit = bpy.data.objects.new("blinds_target", None)
        sc.collection.objects.link(hit)
        hit.location = wall_hit
        t5 = blo.constraints.new("TRACK_TO")
        t5.target, t5.track_axis, t5.up_axis = hit, "TRACK_NEGATIVE_Z", "UP_Y"

    wash = bpy.data.lights.new("wall_wash", "SPOT")
    wash.energy, wash.color, wash.spot_size, wash.spot_blend, wash.shadow_soft_size = 20.0, (0.4, 0.62, 0.75), math.radians(70), 1.0, 0.5
    wo = bpy.data.objects.new("wall_wash", wash)
    sc.collection.objects.link(wo)
    wo.location = c + back * 0.2 + right * 0.6 + up * 0.6
    wt = bpy.data.objects.new("wall_wash_target", None)
    sc.collection.objects.link(wt)
    wt.location = Vector((seen.x, seen.y, seen_lo + 0.4 * (seen.z + half_h - seen_lo))) - right * (0.3 * half_w)
    t6 = wo.constraints.new("TRACK_TO")
    t6.target, t6.track_axis, t6.up_axis = wt, "TRACK_NEGATIVE_Z", "UP_Y"

    # bokeh practicals: small emitters well behind the hand, seen only by the camera
    rng = np.random.default_rng(3)
    for k in range(0 if (overview or a.preset != "default") else 12):  # the wall (and its practicals) is out of frame in the overview
        warmk = rng.random() < 0.6
        col = (1.0, 0.45, 0.12) if warmk else (0.1, 0.6, 0.85)
        m = bpy.data.materials.new(f"bokeh{k}")
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1)
        em.inputs["Strength"].default_value = float(rng.uniform(4, 10))
        o = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs["Emission"], o.inputs["Surface"])
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=float(rng.uniform(0.004, 0.008)))
        me = bpy.data.meshes.new(f"bokeh{k}")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        ob = bpy.data.objects.new(f"bokeh{k}", me)
        ob.location = (Vector((seen.x, seen.y, 0)) - back * 0.05 + right * float(rng.uniform(-1.1, 1.1) * half_w)
                       + up * float(rng.uniform(seen_lo + 0.05, seen.z + 1.1 * half_h)))
        ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = ob.visible_transmission = False
        sc.collection.objects.link(ob)

    # cinematic low-key lighting: warm key with controlled spread, two cool rims that outline the silver
    # shell and the blade, almost no fill, strip lights for long specular lines, a dim pool on the backdrop
    def area(name, direction, dist, size, power, color, spread=180.0, shape="DISK", size_y=None):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape, ld.size, ld.energy, ld.color = shape, size, power, color
        if size_y is not None:
            ld.size_y = size_y
        ld.spread = math.radians(spread)
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.parent = tgt
        lo.location = direction.normalized() * dist
        t2 = lo.constraints.new("TRACK_TO")
        t2.target, t2.track_axis, t2.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
        return lo

    cd = Vector((cam_dir.x, cam_dir.y, 0)).normalized()
    sd = up.cross(cd)
    warm, cool, teal = (1.0, 0.80, 0.60), (0.62, 0.78, 1.0), (0.35, 0.62, 0.75)
    area("key", cd * 0.4 + sd * 0.9 + up * 1.0, 0.8, 0.9, 6.0, warm)
    area("fill", cd * 1.0 - sd * 0.6 + up * 0.2, 1.2, 1.2, 1.0, cool)
    area("top_soft", up * 1.0 + cd * 0.1, 1.1, 1.6, 5.0, (1.0, 0.97, 0.94), shape="SQUARE")
    area("rim_l", -cd * 1.0 - sd * 0.7 + up * 0.6, 0.6, 0.25, 12.0, cool)
    area("rim_r", -cd * 0.9 + sd * 0.8 + up * 0.9, 0.6, 0.2, 8.0, cool)
    # strip lights: seen only in reflections (they are lights, so cameras do not see them)
    area("strip_top", up * 1.0 + cd * 0.15, 0.55, 0.9, 5.0, (1.0, 0.95, 0.9), shape="RECTANGLE", size_y=0.06)
    area("strip_side", -sd * 1.0 + up * 0.4 - cd * 0.3, 0.55, 0.05, 3.0, cool, shape="RECTANGLE", size_y=0.7)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    hdri = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "studiolights" / "world" / f"{a.dome}.exr"
    if hdri.is_file():  # dome light: a soft, even environment all around the set
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri))
        world.node_tree.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = a.dome_strength
        print(f"dome: {hdri.name}", flush=True)
    else:
        bg.inputs["Color"].default_value = (0.02, 0.021, 0.024, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    sc.world = world

    if white:
        white_set(sc, Vector(target[0].tolist()), float(corners[..., 2].min()) - 0.01, math.atan2(-cam_dir.y, -cam_dir.x), dist)
    elif a.preset != "default":
        # the preset's set (as in ToolManipRetarget viz/blender.py): a cyclorama sweep and the preset's lights on a
        # rig standing on the floor under the subject, +x away from the camera, +y to its left; it replaces the
        # default table, wall, bounce card and lights
        for ob in [o for o in sc.objects if o.type == "LIGHT" or o.name in ("table", "wall", "bounce_card")
                   or o.name.startswith("slat")]:
            bpy.data.objects.remove(ob, do_unlink=True)
        P = PRESETS[a.preset]
        floor = min(c.z - 0.15, float(corners[..., 2].min()) - 0.02)  # the presets aim 0.15 m above the floor
        rig_ob = bpy.data.objects.new("preset_rig", None)
        sc.collection.objects.link(rig_ob)
        rig_ob.location = (c.x, c.y, floor)
        rig_ob.rotation_euler = (0.0, 0.0, math.atan2(back.y, back.x))
        sw = dict(front=-4.0, back=0.5, radius=0.6, height=4.0, width=10.0)
        arc = np.linspace(0.0, math.pi / 2, 24)
        prof = ([(sw["front"], 0.0)] + [(sw["back"] + sw["radius"] * math.sin(t_), sw["radius"] * (1 - math.cos(t_)))
                                        for t_ in arc] + [(sw["back"] + sw["radius"], sw["height"])])
        sv = [(x, side * sw["width"] / 2, z) for x, z in prof for side in (-1, 1)]
        sf = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(prof) - 1)]
        sme = bpy.data.meshes.new("sweep")
        sme.from_pydata(sv, [], sf)
        sme.shade_smooth()
        sme.materials.append(principled("sweep", P["backdrop"], roughness=P["roughness"]))
        sweep = bpy.data.objects.new("sweep", sme)
        sc.collection.objects.link(sweep)
        sweep.parent = rig_ob
        for name, (ltype, lpos, laim, settings) in P["lights"].items():
            ld = bpy.data.lights.new(name, ltype)
            for k, v in settings.items():
                if hasattr(ld, k):
                    setattr(ld, k, v)
            lo = bpy.data.objects.new(name, ld)
            sc.collection.objects.link(lo)
            lo.parent = rig_ob
            lo.location, lo.visible_camera = Vector(lpos) * a.preset_scale, False
            lo.rotation_euler = (Vector(laim) - lo.location).to_track_quat("-Z", "Y").to_euler()
        wn = world.node_tree
        for n in [n for n in wn.nodes if n.type == "TEX_ENVIRONMENT"]:
            wn.nodes.remove(n)
        bgn = wn.nodes["Background"]
        bgn.inputs["Color"].default_value = (*P["world"], 1.0)
        bgn.inputs["Strength"].default_value = 1.0
        print(f"preset: {a.preset}", flush=True)

    # render settings
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = (a.width // 2, a.height // 2) if a.preview else (a.width, a.height)
    r.resolution_percentage = 100
    r.use_motion_blur = not a.preview
    r.motion_blur_shutter = 0.5
    r.film_transparent = white
    r.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - High Contrast"
    sc.view_settings.exposure = 0.0
    if white:
        r.use_motion_blur = False
        r.image_settings.color_mode = "RGBA"
        sc.view_settings.look, sc.view_settings.exposure = "AgX - Medium High Contrast", -1.0
    elif a.preset != "default":
        sc.view_settings.look = PRESETS[a.preset]["look"]
        sc.view_settings.exposure = PRESETS[a.preset].get("exposure", 0.0)
    cy = sc.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == backend
                cy.device = "GPU"
                print(f"cycles: {backend} on {[d.name for d in devs]}", flush=True)
                break
        except TypeError:
            continue
    cy.samples = 24 if a.preview else a.samples
    cy.use_adaptive_sampling = True
    cy.use_denoising = True
    cy.denoising_use_gpu = cy.device == "GPU"  # on the CPU it takes most of a frame's time
    r.use_persistent_data = True  # keep the meshes on the GPU between frames
    cy.max_bounces = 8
    cy.glossy_bounces = 4
    if a.engine == "eevee":
        r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in
                   bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
        ee = sc.eevee
        ee.taa_render_samples = 16 if a.preview else 64
        for k, v in (("use_raytracing", True), ("ray_tracing_method", "SCREEN"), ("use_shadows", True),
                     ("shadow_ray_count", 3), ("shadow_step_count", 12), ("use_gtao", True),
                     ("fast_gi_method", "GLOBAL_ILLUMINATION"), ("use_fast_gi", True)):
            if hasattr(ee, k):
                try:
                    setattr(ee, k, v)
                except (TypeError, AttributeError):
                    pass
        if hasattr(ee, "ray_tracing_options"):
            ee.ray_tracing_options.resolution_scale = "1"
            ee.ray_tracing_options.use_denoise = True
        print(f"engine: {r.engine}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.preview:
        for k, fr in enumerate(np.linspace(sc.frame_start, sc.frame_end, 4).astype(int)):
            sc.frame_set(int(fr))
            r.filepath = str(out.with_suffix("")) + f"_preview{k}.png"
            bpy.ops.render.render(write_still=True)
        return
    if a.stills:
        for t in a.stills:
            f = 1 + t * step
            sc.frame_set(int(f), subframe=f - int(f))
            r.filepath = str(out.with_suffix("")) + f"_{t:04d}.png"
            bpy.ops.render.render(write_still=True)
        return
    frames = out.parent / f"{out.stem}_frames"
    frames.mkdir(exist_ok=True)
    r.filepath = str(frames / "f_")
    if a.frames:
        sc.frame_start, sc.frame_end = a.frames
    bpy.ops.render.render(animation=True)
    if a.frames:
        return
    look = "null" if a.plain or white else "vignette=angle=PI/4.5,noise=alls=3:allf=t"
    if a.captions:
        s = json.loads((clip_dir / f"{a.clip}.json").read_text())
        at = [x * dt / a.speed for x in s["given_at_step"]] + [1e6]
        ink = "fontcolor=0x1b1c1e" if white else "fontcolor=white:shadowx=2:shadowy=2:shadowcolor=black@0.5"
        for k, name in enumerate(s["tricks"]):
            text = {"open_rev": "reverse open", "close_rev": "reverse close"}.get(name, name).capitalize()
            look += (f",drawtext=text='{k + 1}  {text}':x=w*0.05:y=h*0.9-th:fontsize=h/20:{ink}"
                     f":enable='gte(t,{at[k]:.3f})*lt(t,{at[k + 1]:.3f})'")
    source = ["-framerate", str(a.fps), "-i", str(frames / "f_%04d.png"), "-vf", look]
    if white:  # the pictures are transparent
        source = ["-f", "lavfi", "-i", f"color=white:s={a.width}x{a.height}:r={a.fps}", *source[:-2], "-filter_complex",
                  f"[1:v]format=rgba[a];[0:v]format=gbrp[b];[b][a]overlay=shortest=1:format=gbrp,{look}"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *source,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow", str(out)], check=True)
    shutil.rmtree(frames)  # the frames are in the video now
    print("saved", out, flush=True)


main()
