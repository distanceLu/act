"""Local multi-camera variant of ManiSkill DrawTriangle-v1."""

from __future__ import annotations

from mani_skill.envs.tasks.drawing.draw_triangle import DrawTriangleEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env

from rl.draw_triangle_cameras import (
    DEFAULT_CAMERA_FAR,
    DEFAULT_CAMERA_FOV,
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_NEAR,
    DEFAULT_CAMERA_NAMES,
    DEFAULT_CAMERA_WIDTH,
    DRAW_TRIANGLE_CAMERA_POSES,
    parse_camera_names,
)


@register_env("DrawTriangleMultiCamera-v1", max_episode_steps=300)
class DrawTriangleMultiCameraEnv(DrawTriangleEnv):
    def __init__(
        self,
        *args,
        draw_triangle_camera_names: str = DEFAULT_CAMERA_NAMES,
        draw_triangle_camera_width: int = DEFAULT_CAMERA_WIDTH,
        draw_triangle_camera_height: int = DEFAULT_CAMERA_HEIGHT,
        draw_triangle_camera_fov: float = DEFAULT_CAMERA_FOV,
        draw_triangle_camera_shader: str = "default",
        **kwargs,
    ):
        self._draw_triangle_camera_names = parse_camera_names(draw_triangle_camera_names)
        self._draw_triangle_camera_width = int(draw_triangle_camera_width)
        self._draw_triangle_camera_height = int(draw_triangle_camera_height)
        self._draw_triangle_camera_fov = float(draw_triangle_camera_fov)
        self._draw_triangle_camera_shader = draw_triangle_camera_shader
        super().__init__(*args, **kwargs)

    @property
    def _default_sensor_configs(self):
        configs = []
        for name in self._draw_triangle_camera_names:
            eye, target = DRAW_TRIANGLE_CAMERA_POSES[name]
            pose = sapien_utils.look_at(eye=list(eye), target=list(target))
            configs.append(
                CameraConfig(
                    name,
                    pose=pose,
                    width=self._draw_triangle_camera_width,
                    height=self._draw_triangle_camera_height,
                    fov=self._draw_triangle_camera_fov,
                    near=DEFAULT_CAMERA_NEAR,
                    far=DEFAULT_CAMERA_FAR,
                    shader_pack=self._draw_triangle_camera_shader,
                )
            )
        return configs
