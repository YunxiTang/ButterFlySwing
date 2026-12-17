"""Open the Sharpa hand + balisong scene in the interactive MuJoCo viewer.

    uv run -m scripts.balisong.view_scene                       # knife closed, resting on the palm
    uv run -m scripts.balisong.view_scene --knife_state open    # knife open, across the palm
    uv run -m scripts.balisong.view_scene --knife_only          # knife alone, hinge axes horizontal

Viewer tips: the "Control" panel on the right has one slider per actuator (6 float-base + 22
finger joints). Double-click a body to select it, then Ctrl + right-drag to push it
(Ctrl + left-drag to twist). Space pauses, Backspace resets. Toggle geom group 3 in the
"Group enable" panel to see the collision boxes.
"""

import dataclasses
import typing as tp

import mujoco
import mujoco.viewer
import numpy as np
import tyro

from metamotivo.envs.balisong.knife import BalisongParams, build_knife_xml
from metamotivo.envs.balisong.scene import build_scene, knife_qpos_slice

HINGES = {"closed": (0.0, 0.0), "open": (np.pi, np.pi), "half": (np.pi, 0.0)}
# knife root position (world) for each state: closed lies along the fingers, open across the palm
KNIFE_POS = {"closed": (-0.15, 0.155, 0.345), "open": (-0.06, 0.155, 0.345), "half": (-0.06, 0.155, 0.345)}


@dataclasses.dataclass
class Args:
    sharpa_root: str | None = None  # defaults to $SHARPA_ROOT or third_party/sharpa-urdf-usd-xml
    knife_state: tp.Literal["closed", "open", "half"] = "closed"
    knife_only: bool = False
    latched: bool = False


def main(args: Args) -> None:
    if args.knife_only:
        xml = build_knife_xml(BalisongParams(), pos=(0, 0, 0.3), quat=(np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0))
        xml = xml.replace(
            "<worldbody>",
            '<worldbody><light pos="0.3 -0.4 1.2" dir="-0.25 0.3 -1" castshadow="true"/>'
            '<geom name="floor" type="plane" size="1 1 0.05" rgba="0.2 0.21 0.23 1"/>',
        )
        model = mujoco.MjModel.from_xml_string(xml)
        hinge_adr = (model.joint("bite_hinge").qposadr[0], model.joint("safe_hinge").qposadr[0])
        latch_ids = [model.equality(n).id for n in ("latch_bite", "latch_safe")]
    else:
        model = build_scene(sharpa_root=args.sharpa_root, knife_pos=KNIFE_POS[args.knife_state])
        ks = knife_qpos_slice(model)
        hinge_adr = (ks.start + 7, ks.start + 8)
        latch_ids = [model.equality("knife/" + n).id for n in ("latch_bite", "latch_safe")]

    data = mujoco.MjData(model)
    data.qpos[hinge_adr[0]], data.qpos[hinge_adr[1]] = HINGES[args.knife_state]
    data.eq_active[latch_ids] = args.latched and args.knife_state == "closed"
    mujoco.mj_forward(model, data)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main(tyro.cli(Args))
