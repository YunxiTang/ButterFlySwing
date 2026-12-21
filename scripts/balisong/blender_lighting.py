"""Blender lighting presets for scripts/balisong/blender_render.py (--preset): plain data, importable without bpy."""

import math

# Lights: (type, position, aim, settings), rig frame (m): camera looks along +x, +y left, floor z = 0.
AIM = (0.0, 0.0, 0.15)  # about the hands' height above the table


def _spot(position, energy, color, size=0.015, cone=55, blend=0.6, aim=AIM):
    return ("SPOT", position, aim, dict(energy=energy, color=color, shadow_soft_size=size,
                                        spot_size=math.radians(cone), spot_blend=blend))


def _area(position, energy, color, size, size_y=None, spread=180, aim=AIM):
    shape = dict(shape="DISK", size=size) if size_y is None else dict(shape="RECTANGLE", size=size, size_y=size_y)
    return ("AREA", position, aim, dict(energy=energy, color=color, spread=math.radians(spread), **shape))


PRESETS = {
    # Paper figure: a white set, one large soft key from high in front and a broad fill, faint shadows.
    "paper": dict(
        world=(0.4, 0.4, 0.41), backdrop=(0.9, 0.9, 0.91), roughness=0.95, look="AgX - Base Contrast", exposure=-0.6,
        lights={"key": _area((-0.9, 0.5, 1.6), 55.0, (1.0, 0.98, 0.95), 0.6, 0.6),
                "fill": _area((-1.2, -1.2, 0.8), 12.0, (0.95, 0.97, 1.0), 2.0, 2.0)}),
    # Product photography: a hard spot key (crisp shadows), a strip kicker, a faint fill, a wall glow.
    "studio": dict(
        world=(0.004, 0.0045, 0.005), backdrop=(0.07, 0.07, 0.075), roughness=0.7, look="AgX - Medium High Contrast",
        lights={"key": _spot((-1.0, 0.8, 1.4), 420.0, (1.0, 0.93, 0.84)),
                "rim": _area((0.7, -0.6, 0.5), 60.0, (0.88, 0.94, 1.0), 0.08, 0.8),
                "fill": _area((-0.9, -1.0, 0.4), 4.0, (0.8, 0.88, 1.0), 1.0, 1.0),
                "backdrop": _area((0.45, 0.0, 0.05), 10.0, (0.85, 0.92, 1.0), 0.3, aim=(1.3, 0.0, 1.0))}),
    # Low-key and deep: a large soft key 45 deg to the side, fill ~1/6 of it, a
    # restrained rim, practical lights pooling on the dark wall, a dark foreground.
    "cinematic": dict(
        world=(0.001, 0.0011, 0.0014), backdrop=(0.03, 0.029, 0.027), roughness=0.6, look="AgX - Medium High Contrast",
        lights={"key": _area((-0.65, 0.75, 0.55), 20.0, (1.0, 0.84, 0.66), 0.7, 0.7, spread=70),
                "fill": _area((-0.9, -0.7, 0.2), 1.2, (0.7, 0.8, 1.0), 1.2, 1.2, spread=90),
                "rim": _area((0.6, -0.55, 0.45), 6.0, (0.75, 0.88, 1.0), 0.06, 0.6, spread=60),
                "practical_left": _area((0.95, 0.9, 0.55), 2.5, (1.0, 0.7, 0.4), 0.04, aim=(1.1, 0.9, 0.3)),
                "practical_right": _area((1.0, -1.1, 1.0), 1.5, (0.55, 0.75, 1.0), 0.04, aim=(1.1, -1.1, 0.7))}),
    # Daylight by a window: a warm late-morning sun with sharp shadows, blue sky bouncing in.
    "natural": dict(
        world=(0.28, 0.38, 0.55), backdrop=(0.35, 0.3, 0.24), roughness=0.85, look="AgX - Base Contrast",
        lights={"sun": ("SUN", (-0.8, 0.9, 1.0), AIM, dict(energy=3.2, color=(1.0, 0.9, 0.76), angle=0.014)),
                "window": _area((-0.7, -1.2, 0.6), 25.0, (0.85, 0.92, 1.0), 1.5, 1.2)}),
    # Factory floor: a cool high-bay spot overhead, fluorescent tubes, concrete, a safety-amber accent.
    "industrial": dict(
        world=(0.01, 0.011, 0.012), backdrop=(0.085, 0.09, 0.095), roughness=0.95, look="AgX - Medium High Contrast",
        lights={"high_bay": _spot((0.1, 0.15, 1.6), 520.0, (0.88, 0.95, 1.0), size=0.02, cone=60, blend=0.3),
                "tube_left": _area((-0.2, 0.9, 0.9), 45.0, (0.8, 0.95, 0.9), 0.04, 1.6),
                "tube_right": _area((-0.2, -0.9, 0.9), 45.0, (0.8, 0.95, 0.9), 0.04, 1.6),
                "amber": _spot((0.8, 0.6, 0.3), 120.0, (1.0, 0.55, 0.1), size=0.01, cone=30, blend=0.4)}),
}
