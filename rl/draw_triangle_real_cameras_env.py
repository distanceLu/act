"""DrawTriangle variant with cameras named and arranged like the brush robot setup.

This module is intentionally additive: importing it only registers a new env ID,
``DrawTriangleRealCamera-v1``. Existing ``DrawTriangle-v1`` and
``DrawTriangleMultiCamera-v1`` behavior is unchanged.

Camera-name mapping requested by the real brush setup:
- pool: wrist-mounted camera, attached to panda_hand.
- scan_2d: tool/forward-looking camera, attached to panda_hand_tcp.
- paper_aruco: external side camera, fixed in the world.

The poses are first-pass approximations for visual inspection. Use
``scripts/preview_draw_triangle_real_cameras.py`` to render videos and tune them.
"""

from __future__ import annotations

import numpy as np
import sapien
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.drawing.draw_triangle import DrawTriangleEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env


REAL_CAMERA_NAMES = ("pool", "scan_2d", "paper_aruco")
DEFAULT_CAMERA_WIDTH = 320
DEFAULT_CAMERA_HEIGHT = 240
DEFAULT_CAMERA_FOV = np.pi / 2
DEFAULT_CAMERA_NEAR = 0.01
DEFAULT_CAMERA_FAR = 100.0


def _parse_camera_names(value: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(value, str):
        names = [name.strip() for name in value.split(",") if name.strip()]
    else:
        names = [str(name).strip() for name in value if str(name).strip()]
    if not names:
        raise ValueError("At least one camera is required")
    unknown = [name for name in names if name not in REAL_CAMERA_NAMES]
    if unknown:
        raise ValueError(f"Unknown real-layout camera(s): {unknown}; supported: {REAL_CAMERA_NAMES}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate camera names are not allowed: {names}")
    return names


@register_env("DrawTriangleRealCamera-v1", max_episode_steps=300)
class DrawTriangleRealCameraEnv(DrawTriangleEnv):
    """DrawTriangle with a real-brush-like three-camera layout."""

    def __init__(
        self,
        *args,
        draw_triangle_real_camera_names: str = ",".join(REAL_CAMERA_NAMES),
        draw_triangle_real_camera_width: int = DEFAULT_CAMERA_WIDTH,
        draw_triangle_real_camera_height: int = DEFAULT_CAMERA_HEIGHT,
        draw_triangle_real_camera_fov: float = DEFAULT_CAMERA_FOV,
        draw_triangle_real_camera_shader: str = "default",
        **kwargs,
    ):
        self._real_camera_names = _parse_camera_names(draw_triangle_real_camera_names)
        self._real_camera_width = int(draw_triangle_real_camera_width)
        self._real_camera_height = int(draw_triangle_real_camera_height)
        self._real_camera_fov = float(draw_triangle_real_camera_fov)
        self._real_camera_shader = draw_triangle_real_camera_shader
        super().__init__(*args, **kwargs)

    def _camera_common(self) -> dict:
        return dict(
            width=self._real_camera_width,
            height=self._real_camera_height,
            fov=self._real_camera_fov,
            near=DEFAULT_CAMERA_NEAR,
            far=DEFAULT_CAMERA_FAR,
            shader_pack=self._real_camera_shader,
        )

    @property
    def _default_sensor_configs(self):
        configs = []
        common = self._camera_common()

        if "pool" in self._real_camera_names:
            configs.append(
                CameraConfig(
                    uid="pool",
                    # Wrist camera: mounted on panda_hand, looking roughly down/forward
                    # toward the drawing surface. Tune after video inspection.
                    pose=sapien.Pose(
                        p=[0.04, 0.0, 0.045],
                        q=euler2quat(0.0, -np.pi / 2, 0.0),
                    ),
                    mount=self.agent.robot.links_map["panda_hand"],
                    **common,
                )
            )

        if "scan_2d" in self._real_camera_names:
            configs.append(
                CameraConfig(
                    uid="scan_2d",
                    # Tool forward camera: mounted at TCP, looking along the tool axis
                    # with a small backward offset so the brush tip/work area can enter view.
                    pose=sapien.Pose(
                        p=[-0.08, 0.0, 0.02],
                        q=euler2quat(0.0, -np.pi / 2, 0.0),
                    ),
                    mount=self.agent.robot.links_map["panda_hand_tcp"],
                    **common,
                )
            )

        if "paper_aruco" in self._real_camera_names:
            configs.append(
                CameraConfig(
                    uid="paper_aruco",
                    # External side camera: fixed in the world, watching the paper/table.
                    pose=sapien_utils.look_at(
                        eye=[0.15, -0.65, 0.55],
                        target=[-0.10, 0.00, 0.06],
                    ),
                    **common,
                )
            )

        return configs
