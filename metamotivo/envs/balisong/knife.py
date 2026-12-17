"""Parametric MJCF model of a balisong (butterfly knife) with articulated handles.

Mechanism
---------
A balisong is three rigid bodies: the blade and two handles. Each handle swings on its own
pivot pin in the tang, about an axis normal to the blade face. The two pivots sit side by side
across the blade width, so each handle sweeps 180 degrees on its own side of the blade:

    closed (both hinges = 0)            open (both hinges = pi)

        +y  [=== safe handle ====]              [==== safe ====]o
     pivot o<blade=============>       [========blade========]  |  grip
        -y  [=== bite handle ====]              [==== bite ====]o

Knife frame (the root body "balisong", which is the blade):
    x: along the blade, the tip points to +x
    y: across the blade, spine side +y, edge side -y
    z: normal to the blade face (the hinge axes are parallel to z)

    - bite handle: pivot at y = -d, closes over the sharp edge, hinge axis -z
    - safe handle: pivot at y = +d, closes over the spine,      hinge axis +z
    - both hinges: 0 = closed (handle along +x), pi = open (handle along -x), rotating outward

The mechanical stops (the handles meeting each other or the stop pin) are modelled with joint
limits, and contacts between the three knife bodies are excluded. The latch is a pair of
equality constraints that pin both hinges at 0. They are inactive by default and can be switched
at runtime with ``data.eq_active`` (most tricks are done unlatched).

All collision geometry is boxes, which is the cheapest and best-supported case in MuJoCo Warp.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

# Names that environment code can rely on. Elements get a prefix when the knife is attached
# to a scene (see scene.py).
ROOT_BODY = "balisong"
FREE_JOINT = "balisong_free"
BITE_HINGE = "bite_hinge"
SAFE_HINGE = "safe_hinge"
LATCH_EQUALITIES = ("latch_bite", "latch_safe")
MESH_DIR = Path(__file__).parent / "assets" / "meshes"


@dataclasses.dataclass
class BalisongParams:
    # blade (meters / kg)
    blade_length: float = 0.100  # pivot line to tip
    blade_width: float = 0.025
    blade_thickness: float = 0.003
    tip_length: float = 0.025  # length of the narrowed tip section
    tang_back: float = 0.007  # how far the tang extends behind the pivot line
    blade_mass: float = 0.040

    # handles
    handle_length: float = 0.130
    handle_width: float = 0.013  # in y; the pivot sits in the middle, so pivot spacing = handle_width
    handle_thickness: float = 0.011  # in z
    pivot_inset: float = 0.006  # distance from the handle's pivot end to the pivot pin
    handle_mass: float = 0.045  # per handle

    # pivots
    pivot_frictionloss: float = 8e-4  # N*m, sets how freely the handles swing ("pivot tension")
    pivot_damping: float = 2e-5  # N*m*s/rad
    # Armature 1e-4 (about 5% of a handle's inertia about its pivot) keeps the very light hinge
    # dofs stable: on 4096 random violent throws in MJWarp it cut failures from 91 to 32 (dt 2 ms)
    # and to 5 at dt 1 ms.
    pivot_armature: float = 1e-4
    # stop impact: solref (timeconst, dampratio). The time constant must be >= 2 * timestep.
    stop_solref: tuple[float, float] = (0.005, 1.0)
    stop_solimp: tuple[float, float, float] = (0.95, 0.99, 0.001)

    # contact with the hand / environment
    friction: tuple[float, float, float] = (0.8, 0.005, 0.0001)
    condim: int = 4
    solref: tuple[float, float] = (0.004, 1.0)

    # root joint: True for a free-floating knife, False to weld the blade to its parent (tests)
    free: bool = True
    latch_on_handle: str = "bite"  # only changes where the latch visual is drawn

    # rendering: procedural meshes from mesh_gen.py (visual only), or plain boxes
    visual: str = "mesh"  # "mesh" | "box"
    handle_rgba: tuple[float, float, float, float] = (0.24, 0.25, 0.27, 1.0)  # anodized gunmetal

    @property
    def pivot_offset(self) -> float:
        return self.handle_width / 2


def _fmt(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def knife_body_xml(p: BalisongParams, indent: str = "    ") -> str:
    """The <body> element for the knife, without any wrapping <mujoco> element."""
    d = p.pivot_offset
    t = p.blade_thickness
    w = p.blade_width
    ht = p.handle_thickness
    tang_front = 0.008
    main_len = p.blade_length - p.tip_length - tang_front
    tang_len = p.tang_back + tang_front
    hx = p.handle_length / 2
    hcx = hx - p.pivot_inset  # handle box center along the handle (closed configuration)
    x_end = p.handle_length - p.pivot_inset
    tip_w = 0.5 * w
    meshes = p.visual == "mesh"
    # with meshes the collision boxes go to group 3 (hidden by default, like the Sharpa hand's)
    col = 'class="balisong_collision"' + (' group="3" rgba="0.9 0.5 0.2 0.35"' if meshes else "")

    # blade mass split by volume (tang, main section, tip)
    vols = [tang_len * w, main_len * w, p.tip_length * tip_w]
    masses = [p.blade_mass * v / sum(vols) for v in vols]

    root_joint = f'<freejoint name="{FREE_JOINT}"/>' if p.free else ""
    flip = 'quat="0 1 0 0"'  # 180 deg about x: puts a screw head on the -z face

    def handle(name: str, y: float, axis_sign: int, box_rgba: str, latch: bool) -> str:
        if meshes:
            visuals = [
                f'<geom name="{name}_handle_visual" class="balisong_visual" type="mesh" mesh="{name}_handle" material="balisong_handle"/>',
                f'<geom class="balisong_visual" type="mesh" mesh="pivot_screw" pos="{_fmt(0, 0, ht / 2)}" material="balisong_hardware"/>',
                f'<geom class="balisong_visual" type="mesh" mesh="pivot_screw" pos="{_fmt(0, 0, -ht / 2)}" {flip} material="balisong_hardware"/>',
                f'<geom class="balisong_visual" type="mesh" mesh="handle_screw" pos="{_fmt(x_end - 0.0085, 0, ht / 2)}" material="balisong_hardware"/>',
                f'<geom class="balisong_visual" type="mesh" mesh="handle_screw" pos="{_fmt(x_end - 0.0085, 0, -ht / 2)}" {flip} material="balisong_hardware"/>',
            ]
            if latch:
                visuals.append(
                    f'<geom name="{name}_latch" class="balisong_visual" type="box" size="{_fmt(0.0045, 0.0032, ht / 2 - 0.0024)}" '
                    f'pos="{_fmt(x_end - 0.0025, 0, 0)}" material="balisong_steel"/>'
                )
        else:
            visuals = [
                f'<geom class="balisong_visual" type="cylinder" size="{_fmt(0.0025, ht / 2 + 0.0008)}" rgba="0.8 0.8 0.82 1"/>',
            ]
            if latch:
                visuals.append(
                    f'<geom name="{name}_latch" class="balisong_visual" type="box" size="{_fmt(0.006, 0.002, ht / 2 + 0.0005)}" '
                    f'pos="{_fmt(x_end - 0.004, 0, 0)}" rgba="0.75 0.75 0.78 1"/>'
                )
        vis = f"\n{indent}    ".join(visuals)
        return f"""
{indent}  <body name="{name}_handle" pos="{_fmt(0, y, 0)}">
{indent}    <joint name="{name}_hinge" class="balisong_pivot" axis="0 0 {axis_sign}"/>
{indent}    <geom name="{name}_handle" {col} type="box" size="{_fmt(hx, p.handle_width / 2, ht / 2)}"
{indent}          pos="{_fmt(hcx, 0, 0)}" mass="{p.handle_mass:.6g}"{"" if meshes else f' rgba="{box_rgba}"'}/>
{indent}    {vis}
{indent}    <site name="{name}_pivot" pos="0 0 0"/>
{indent}    <site name="{name}_end" pos="{_fmt(x_end, 0, 0)}"/>
{indent}  </body>"""

    if meshes:
        blade_visuals = f"""
{indent}  <geom name="blade_flat_visual" class="balisong_visual" type="mesh" mesh="blade_flat" material="balisong_steel"/>
{indent}  <geom name="blade_bevel_visual" class="balisong_visual" type="mesh" mesh="blade_bevel" material="balisong_bevel"/>
{indent}  <geom name="tang_visual" class="balisong_visual" type="mesh" mesh="tang" material="balisong_steel"/>
{indent}  <geom class="balisong_visual" type="cylinder" size="0.0012 0.0034" pos="-0.0035 0.0072 0" material="balisong_hardware"/>
{indent}  <geom class="balisong_visual" type="cylinder" size="0.0012 0.0034" pos="-0.0035 -0.0072 0" material="balisong_hardware"/>"""
        blade_rgba = ["", "", ""]
    else:
        blade_visuals = f"""
{indent}  <geom name="edge_marker" class="balisong_visual" type="box" size="{_fmt(main_len / 2, 0.0006, t / 2 + 0.0002)}"
{indent}        pos="{_fmt(tang_front + main_len / 2, -w / 2, 0)}" rgba="0.95 0.3 0.2 1"/>"""
        blade_rgba = [' rgba="0.55 0.57 0.6 1"', ' rgba="0.78 0.8 0.84 1"', ' rgba="0.78 0.8 0.84 1"']

    return f"""{indent}<body name="{ROOT_BODY}" childclass="balisong">
{indent}  {root_joint}
{indent}  <site name="balisong_origin" pos="0 0 0"/>
{indent}  <geom name="tang" {col} type="box" size="{_fmt(tang_len / 2, w / 2, t / 2)}"
{indent}        pos="{_fmt(tang_front - tang_len / 2, 0, 0)}" mass="{masses[0]:.6g}"{blade_rgba[0]}/>
{indent}  <geom name="blade" {col} type="box" size="{_fmt(main_len / 2, w / 2, t / 2)}"
{indent}        pos="{_fmt(tang_front + main_len / 2, 0, 0)}" mass="{masses[1]:.6g}"{blade_rgba[1]}/>
{indent}  <geom name="blade_tip" {col} type="box" size="{_fmt(p.tip_length / 2, tip_w / 2, t / 2)}"
{indent}        pos="{_fmt(p.blade_length - p.tip_length / 2, w / 2 - tip_w / 2, 0)}" mass="{masses[2]:.6g}"{blade_rgba[2]}/>{blade_visuals}
{indent}  <site name="blade_tip" pos="{_fmt(p.blade_length, w / 2 - tip_w / 2, 0)}"/>
{indent}  <site name="edge_start" pos="{_fmt(tang_front, -w / 2, 0)}"/>
{indent}  <site name="edge_end" pos="{_fmt(tang_front + main_len, -w / 2, 0)}"/>
{handle("bite", -d, -1, "0.7 0.15 0.12 1", p.latch_on_handle == "bite")}
{handle("safe", d, 1, "0.18 0.2 0.24 1", p.latch_on_handle == "safe")}
{indent}</body>"""


def knife_assets_xml(p: BalisongParams) -> str:
    """Meshes (absolute paths, so the XML also works from a string) and materials."""
    if p.visual != "mesh":
        return ""
    names = ["blade_flat", "blade_bevel", "tang", "bite_handle", "safe_handle", "pivot_screw", "handle_screw"]
    missing = [n for n in names if not (MESH_DIR / f"{n}.obj").exists()]
    if missing:
        raise FileNotFoundError(f"Missing knife meshes {missing} in {MESH_DIR}; run `python -m metamotivo.envs.balisong.mesh_gen`")
    mesh_lines = "\n".join(f'    <mesh name="{n}" file="{MESH_DIR / n}.obj"/>' for n in names)
    return f"""  <asset>
{mesh_lines}
    <material name="balisong_steel" rgba="0.46 0.48 0.51 1" specular="0.35" shininess="0.4"/>
    <material name="balisong_bevel" rgba="0.66 0.68 0.71 1" specular="0.7" shininess="0.85"/>
    <material name="balisong_handle" rgba="{_fmt(*p.handle_rgba)}" specular="0.45" shininess="0.5"/>
    <material name="balisong_hardware" rgba="0.5 0.51 0.54 1" specular="0.8" shininess="0.7"/>
  </asset>"""


def knife_defaults_xml(p: BalisongParams) -> str:
    return f"""  <default>
    <default class="balisong">
      <site size="0.002" rgba="1 1 0 0.5" group="4"/>
      <default class="balisong_collision">
        <geom condim="{p.condim}" friction="{_fmt(*p.friction)}" solref="{_fmt(*p.solref)}" group="0"/>
      </default>
      <default class="balisong_visual">
        <geom contype="0" conaffinity="0" density="0" group="1"/>
      </default>
      <default class="balisong_pivot">
        <joint type="hinge" range="0 {math.pi:.6f}" limited="true" frictionloss="{p.pivot_frictionloss:.6g}"
               damping="{p.pivot_damping:.6g}" armature="{p.pivot_armature:.6g}"
               solreflimit="{_fmt(*p.stop_solref)}" solimplimit="{_fmt(*p.stop_solimp)}"/>
      </default>
    </default>
  </default>"""


def knife_extras_xml() -> str:
    """Contact exclusions, latch and sensors."""
    return f"""  <contact>
    <exclude body1="{ROOT_BODY}" body2="bite_handle"/>
    <exclude body1="{ROOT_BODY}" body2="safe_handle"/>
    <exclude body1="bite_handle" body2="safe_handle"/>
  </contact>

  <equality>
    <!-- latch: pins both handles closed; toggle with data.eq_active -->
    <joint name="{LATCH_EQUALITIES[0]}" joint1="{BITE_HINGE}" polycoef="0 0 0 0 0" active="false"/>
    <joint name="{LATCH_EQUALITIES[1]}" joint1="{SAFE_HINGE}" polycoef="0 0 0 0 0" active="false"/>
  </equality>

  <sensor>
    <jointpos name="bite_angle" joint="{BITE_HINGE}"/>
    <jointpos name="safe_angle" joint="{SAFE_HINGE}"/>
    <jointvel name="bite_angvel" joint="{BITE_HINGE}"/>
    <jointvel name="safe_angvel" joint="{SAFE_HINGE}"/>
    <framepos name="knife_pos" objtype="site" objname="balisong_origin"/>
    <framequat name="knife_quat" objtype="site" objname="balisong_origin"/>
    <framelinvel name="knife_linvel" objtype="site" objname="balisong_origin"/>
    <frameangvel name="knife_angvel" objtype="site" objname="balisong_origin"/>
  </sensor>"""


def build_knife_xml(p: BalisongParams | None = None, pos=(0, 0, 0.3), quat=(1, 0, 0, 0)) -> str:
    """A standalone MJCF containing only the knife, placed at pos/quat in the world."""
    p = p or BalisongParams()
    body = knife_body_xml(p, indent="    ")
    body = body.replace(f'<body name="{ROOT_BODY}" childclass="balisong">', f'<body name="{ROOT_BODY}" childclass="balisong" pos="{_fmt(*pos)}" quat="{_fmt(*quat)}">', 1)
    return f"""<mujoco model="balisong">
  <compiler angle="radian"/>
{knife_assets_xml(p)}
{knife_defaults_xml(p)}

  <worldbody>
{body}
  </worldbody>

{knife_extras_xml()}
</mujoco>
"""


def write_default_asset(path: str | Path | None = None) -> Path:
    path = Path(path) if path is not None else Path(__file__).parent / "assets" / "balisong.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_knife_xml())
    return path


if __name__ == "__main__":
    print(f"Wrote {write_default_asset()}")
