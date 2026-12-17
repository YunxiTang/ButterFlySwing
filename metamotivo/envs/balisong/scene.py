"""Sharpa Wave hand + balisong scene, composed with MjSpec.

The hand model comes from https://github.com/sharpa-robotics/sharpa-urdf-usd-xml (Apache-2.0);
fetch it with scripts/balisong/fetch_sharpa.sh. Point SHARPA_ROOT at the clone, or pass
sharpa_root explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from .knife import FREE_JOINT, BalisongParams, build_knife_xml

DEFAULT_SHARPA_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "sharpa-urdf-usd-xml"
KNIFE_PREFIX = "knife/"


def hand_xml_path(sharpa_root: str | Path | None = None, side: str = "right") -> Path:
    root = Path(sharpa_root or os.environ.get("SHARPA_ROOT", DEFAULT_SHARPA_ROOT))
    path = root / "wave_01/sharpa_wave_float_base_urdf_usd" / f"{side}_sharpa_wave_with_float_base" / f"{side}_sharpa_wave_with_float_base.xml"
    if not path.exists():
        raise FileNotFoundError(f"Sharpa hand model not found at {path}. Run scripts/balisong/fetch_sharpa.sh or set SHARPA_ROOT.")
    return path


def build_scene_spec(
    knife_params: BalisongParams | None = None,
    sharpa_root: str | Path | None = None,
    side: str = "right",
    hand_pos=(0.0, 0.0, 0.30),
    knife_pos=(0.0, 0.0, 0.40),
    knife_quat=(1.0, 0.0, 0.0, 0.0),
    timestep: float = 0.002,
    gravcomp_hand: bool = True,
    floor: bool = True,
) -> mujoco.MjSpec:
    """Hand with the palm facing up (fingers along world -x), knife free above it."""
    spec = mujoco.MjSpec.from_file(str(hand_xml_path(sharpa_root, side)))
    spec.option.timestep = timestep

    hand_root = spec.worldbody.first_body()
    hand_root.pos = hand_pos
    # rotate -90 deg about world y: hand +x (palm normal) -> world +z, hand +z (fingers) -> world -x
    hand_root.quat = [np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0]
    if gravcomp_hand:  # stands in for the arm that carries the hand on the real robot
        for body in hand_root.find_all(mujoco.mjtObj.mjOBJ_BODY):
            body.gravcomp = 1.0
        hand_root.gravcomp = 1.0

    # rendering: skybox, soft headlight, one shadow-casting key light and a fill light
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.35, 0.4, 0.45], rgb2=[0.05, 0.05, 0.07], width=256, height=256)
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    if floor:
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.2, 0.21, 0.23], rgb2=[0.16, 0.17, 0.19], width=512, height=512)
        spec.add_material(name="grid", textures=["", "grid"], texrepeat=[10, 10])
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], material="grid")
    spec.worldbody.add_light(pos=[0.3, -0.4, 1.2], dir=[-0.25, 0.3, -1], diffuse=[0.75, 0.75, 0.75], castshadow=True)
    spec.worldbody.add_light(pos=[-0.6, 0.6, 1.0], dir=[0.5, -0.5, -0.7], diffuse=[0.25, 0.25, 0.25], castshadow=False)

    knife = mujoco.MjSpec.from_string(build_knife_xml(knife_params or BalisongParams(), pos=(0, 0, 0)))
    frame = spec.worldbody.add_frame(pos=list(knife_pos), quat=list(knife_quat))
    spec.attach(knife, prefix=KNIFE_PREFIX, frame=frame)
    return spec


def build_scene(**kwargs) -> mujoco.MjModel:
    return build_scene_spec(**kwargs).compile()


def knife_qpos_slice(model: mujoco.MjModel) -> slice:
    """qpos slice of the knife: 7 free-joint coordinates followed by the bite and safe hinges."""
    start = model.joint(KNIFE_PREFIX + FREE_JOINT).qposadr[0]
    return slice(start, start + 9)
