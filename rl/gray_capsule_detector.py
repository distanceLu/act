#!/usr/bin/env python3
"""Detect the bright, horizontal capsule target on the dark backing sheet.

Unlike :mod:`detect_hollow_trace`, this detector does not look for a white paper
ROI or for nested dark/light contour topology.  It segments neutral bright RGB
pixels and then applies position and geometry constraints that describe the new
target fixture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from detect_hollow_trace import HollowTraceDetection


@dataclass(frozen=True)
class GrayCapsuleConfig:
    """Scale-independent constraints for the new camera layout."""

    min_rgb: int = 150
    max_rgb_spread: int = 65
    search_x_range: tuple[float, float] = (0.08, 0.98)
    search_y_range: tuple[float, float] = (0.24, 0.76)
    center_x_range: tuple[float, float] = (0.38, 0.76)
    center_y_range: tuple[float, float] = (0.34, 0.68)
    length_ratio_range: tuple[float, float] = (0.48, 0.86)
    width_ratio_range: tuple[float, float] = (0.075, 0.25)
    aspect_ratio_range: tuple[float, float] = (3.2, 14.0)
    area_ratio_range: tuple[float, float] = (0.035, 0.19)
    max_abs_angle_deg: float = 16.0
    min_fill_ratio: float = 0.68
    min_bright_fraction: float = 0.72


def _long_axis(rect: tuple) -> tuple[float, float, float]:
    (_, _), (rect_width, rect_height), angle = rect
    if rect_width >= rect_height:
        length, width, long_angle = rect_width, rect_height, angle
    else:
        length, width, long_angle = rect_height, rect_width, angle + 90.0
    long_angle = (long_angle + 90.0) % 180.0 - 90.0
    return float(length), float(width), float(long_angle)


def _left_tip(
    contour: np.ndarray, angle_deg: float, width_px: float
) -> tuple[float, float]:
    angle = math.radians(angle_deg)
    axis = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    if axis[0] < 0.0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]], dtype=float)
    points = contour.reshape(-1, 2).astype(float)
    along = points @ axis
    across = points @ normal
    minimum = float(along.min())
    apex = across[along <= minimum + max(2.0, width_px * 0.10)]
    tip = axis * minimum + normal * float(np.median(apex))
    return float(tip[0]), float(tip[1])


def _validate_config(config: GrayCapsuleConfig) -> None:
    if not 0 <= config.min_rgb <= 255:
        raise ValueError("min_rgb must be in 0..255")
    if not 0 <= config.max_rgb_spread <= 255:
        raise ValueError("max_rgb_spread must be in 0..255")
    for name in (
        "search_x_range",
        "search_y_range",
        "center_x_range",
        "center_y_range",
        "length_ratio_range",
        "width_ratio_range",
        "aspect_ratio_range",
        "area_ratio_range",
    ):
        lower, upper = getattr(config, name)
        if lower < 0 or lower >= upper:
            raise ValueError(f"invalid {name}: {(lower, upper)}")


def bright_neutral_mask(
    image: np.ndarray, config: GrayCapsuleConfig = GrayCapsuleConfig()
) -> np.ndarray:
    """Return the cleaned RGB mask used to propose capsule candidates."""
    _validate_config(config)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a BGR image, got shape {image.shape}")

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    channel_min = blurred.min(axis=2)
    channel_spread = blurred.max(axis=2) - channel_min
    mask = (
        (channel_min >= config.min_rgb)
        & (channel_spread <= config.max_rgb_spread)
    ).astype(np.uint8) * 255

    height, width = image.shape[:2]
    spatial = np.zeros((height, width), dtype=np.uint8)
    x0 = int(round(width * config.search_x_range[0]))
    x1 = int(round(width * config.search_x_range[1]))
    y0 = int(round(height * config.search_y_range[0]))
    y1 = int(round(height * config.search_y_range[1]))
    spatial[max(0, y0):min(height, y1), max(0, x0):min(width, x1)] = 255
    mask = cv2.bitwise_and(mask, spatial)

    scale = max(3, int(round(min(height, width) * 0.012)))
    if scale % 2 == 0:
        scale += 1
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale, scale)),
    )
    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )


def detect_gray_capsule(
    image: np.ndarray, config: GrayCapsuleConfig = GrayCapsuleConfig()
) -> HollowTraceDetection:
    """Find the single target supported by color, location and pill geometry.

    The returned type matches the established trajectory-recognition pipeline,
    allowing its brush-contact and temporal ink code to be reused unchanged.
    The contour is convexified to bridge tiny dark printing/JPEG gaps while
    retaining the observed target silhouette rather than fitting a generic box.
    """
    height, width = image.shape[:2]
    image_area = float(height * width)
    mask = bright_neutral_mask(image, config)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: HollowTraceDetection | None = None
    rejection_counts: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    for raw_contour in contours:
        raw_area = float(abs(cv2.contourArea(raw_contour)))
        area_ratio = raw_area / max(image_area, 1.0)
        if not config.area_ratio_range[0] <= area_ratio <= config.area_ratio_range[1]:
            reject("area")
            continue

        rect = cv2.minAreaRect(raw_contour)
        (center_x, center_y), _, _ = rect
        length, capsule_width, angle = _long_axis(rect)
        length_ratio = length / max(width, 1)
        width_ratio = capsule_width / max(height, 1)
        aspect = length / max(capsule_width, 1.0)
        if not config.length_ratio_range[0] <= length_ratio <= config.length_ratio_range[1]:
            reject("length")
            continue
        if not config.width_ratio_range[0] <= width_ratio <= config.width_ratio_range[1]:
            reject("width")
            continue
        if not config.aspect_ratio_range[0] <= aspect <= config.aspect_ratio_range[1]:
            reject("aspect")
            continue
        if abs(angle) > config.max_abs_angle_deg:
            reject("angle")
            continue
        if not config.center_x_range[0] <= center_x / width <= config.center_x_range[1]:
            reject("center_x")
            continue
        if not config.center_y_range[0] <= center_y / height <= config.center_y_range[1]:
            reject("center_y")
            continue

        x, y, contour_width, contour_height = cv2.boundingRect(raw_contour)
        if x <= 0 or y <= 0 or x + contour_width >= width or y + contour_height >= height:
            reject("border")
            continue
        rect_area = length * capsule_width
        fill_ratio = raw_area / max(rect_area, 1.0)
        if fill_ratio < config.min_fill_ratio:
            reject("fill")
            continue

        contour_mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(contour_mask, [raw_contour], 255)
        bright_fraction = float(np.mean(mask[contour_mask > 0] > 0))
        if bright_fraction < config.min_bright_fraction:
            reject("brightness")
            continue

        contour = cv2.convexHull(raw_contour)
        contour_area = float(abs(cv2.contourArea(contour)))
        tip_x, tip_y = _left_tip(contour, angle, capsule_width)
        # Prefer the observed fixture proportions and center.  Area is only a
        # weak tie-breaker so a large bright table edge cannot dominate.
        geometry_error = (
            3.0 * abs(length_ratio - 0.69)
            + 2.0 * abs(width_ratio - 0.16)
            + 0.8 * abs(center_x / width - 0.59)
            + 0.8 * abs(center_y / height - 0.53)
            + 0.03 * abs(angle)
        )
        score = 10000.0 - 1000.0 * geometry_error + 0.01 * contour_area
        detection = HollowTraceDetection(
            contour=contour,
            parent_contour=contour,
            child_contours=[],
            threshold=config.min_rgb,
            score=score,
            center_x=float(center_x),
            center_y=float(center_y),
            length_px=length,
            width_px=capsule_width,
            angle_deg=angle,
            tip_x=tip_x,
            tip_y=tip_y,
            cavity_area_px=contour_area,
            dark_mask=mask,
        )
        if best is None or detection.score > best.score:
            best = detection

    if best is None:
        detail = ", ".join(
            f"{name}={count}" for name, count in sorted(rejection_counts.items())
        ) or "no bright neutral components"
        raise RuntimeError(f"No central horizontal gray-white capsule was found ({detail})")
    return best

