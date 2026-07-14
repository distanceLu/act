"""Camera helpers for ManiSkill DrawTriangle-v1.

The default remains the upstream single ``base_camera``. Extra named cameras are
opt-in and use fixed, deterministic poses so ACT imitation learning and RL can
share the same observation geometry.
"""

from __future__ import annotations

DEFAULT_CAMERA_NAMES = "base_camera"
DEFAULT_CAMERA_WIDTH = 320
DEFAULT_CAMERA_HEIGHT = 240
DEFAULT_CAMERA_FOV = 1.2
DEFAULT_CAMERA_NEAR = 0.01
DEFAULT_CAMERA_FAR = 100.0

# eye, target. Keep base_camera exactly aligned with ManiSkill DrawTriangle's
# default camera so old checkpoints/data remain compatible.
DRAW_TRIANGLE_CAMERA_POSES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "base_camera": ((0.3, 0.0, 0.8), (0.0, 0.0, 0.1)),
    "left_camera": ((0.0, 0.45, 0.75), (-0.1, 0.0, 0.08)),
    "right_camera": ((0.0, -0.45, 0.75), (-0.1, 0.0, 0.08)),
    "front_camera": ((0.55, 0.0, 0.55), (-0.1, 0.0, 0.08)),
    "top_camera": ((-0.1, 0.0, 1.15), (-0.1, 0.0, 0.02)),
}


# Real-brush-like mounted cameras provided by DrawTriangleRealCamera-v1.
REAL_CAMERA_NAMES = ("pool", "scan_2d", "paper_aruco")

_ALL_SUPPORTED = tuple(DRAW_TRIANGLE_CAMERA_POSES) + REAL_CAMERA_NAMES


def parse_camera_names(value: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(value, str):
        names = [name.strip() for name in value.split(",") if name.strip()]
    else:
        names = [str(name).strip() for name in value if str(name).strip()]
    if not names:
        raise ValueError("At least one camera name is required")
    unknown = [name for name in names if name not in _ALL_SUPPORTED]
    if unknown:
        supported = ",".join(_ALL_SUPPORTED)
        raise ValueError(f"Unknown DrawTriangle camera(s): {unknown}. Supported cameras: {supported}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate camera names are not allowed: {names}")
    return names


def draw_triangle_env_id_for_cameras(camera_names: list[str] | tuple[str, ...] | str) -> str:
    names = parse_camera_names(camera_names)
    if names == ["base_camera"]:
        return "DrawTriangle-v1"
    if tuple(names) == REAL_CAMERA_NAMES:
        import rl.draw_triangle_real_cameras_env  # noqa: F401

        return "DrawTriangleRealCamera-v1"
    import rl.draw_triangle_multicam_env  # noqa: F401

    return "DrawTriangleMultiCamera-v1"


def draw_triangle_env_kwargs_for_cameras(
    camera_names: list[str] | tuple[str, ...] | str,
    *,
    width: int = DEFAULT_CAMERA_WIDTH,
    height: int = DEFAULT_CAMERA_HEIGHT,
    fov: float = DEFAULT_CAMERA_FOV,
    shader_pack: str = "default",
) -> dict:
    names = parse_camera_names(camera_names)
    if names == ["base_camera"]:
        return {"sensor_configs": {"shader_pack": shader_pack}}
    if tuple(names) == REAL_CAMERA_NAMES:
        return {
            "draw_triangle_real_camera_names": ",".join(names),
            "draw_triangle_real_camera_width": int(width),
            "draw_triangle_real_camera_height": int(height),
            "draw_triangle_real_camera_fov": float(fov),
            "draw_triangle_real_camera_shader": shader_pack,
        }
    return {
        "draw_triangle_camera_names": ",".join(names),
        "draw_triangle_camera_width": int(width),
        "draw_triangle_camera_height": int(height),
        "draw_triangle_camera_fov": float(fov),
        "draw_triangle_camera_shader": shader_pack,
    }


def describe_draw_triangle_cameras() -> str:
    names = ",".join(_ALL_SUPPORTED)
    return f"supported DrawTriangle cameras: {names}"
