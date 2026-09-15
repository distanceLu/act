#!/usr/bin/env python3
"""Coverage-only visual reward for the gray-white capsule scene."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any



ACT_ROOT = Path(__file__).resolve().parents[1]
BATCH_SCRIPT = (
    ACT_ROOT
    / "rl/batch_brush_capsule_coverage.py"
)


@dataclass(frozen=True)
class CapsuleVisualRewardConfig:
    # None means the complete camera frame.  All detector constraints are
    # ratios, so native 400x320 images and resized video frames both work.
    roi: tuple[int, int, int, int] | None = None
    reference_frame: int = 1
    median_window: int = 5
    min_rgb: int = 150
    max_rgb_spread: int = 65
    ink_min_darkening: int = 35
    ink_max_gray: int = 170
    ink_persistence_frames: int = 2
    brush_exclusion_radius_ratio: float = 2.0


def parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError("capsule visual reward ROI must be X,Y,WIDTH,HEIGHT")
    roi = tuple(int(part) for part in parts)
    if any(item < 0 for item in roi[:2]) or any(item <= 0 for item in roi[2:]):
        raise ValueError(f"invalid capsule visual reward ROI: {roi}")
    return roi  # type: ignore[return-value]


def run_capsule_conversion(
    sequence_dir: Path,
    output_dir: Path,
    config: CapsuleVisualRewardConfig,
    python_bin: str = sys.executable,
) -> Path:
    """Detect the target once, then run the established contact/ink pipeline."""
    if not BATCH_SCRIPT.is_file():
        raise FileNotFoundError(f"capsule converter not found: {BATCH_SCRIPT}")
    command = [
        str(python_bin),
        str(BATCH_SCRIPT),
        str(sequence_dir),
        "--reference-frame",
        str(config.reference_frame),
        "--output-dir",
        str(output_dir),
        "--median-window",
        str(config.median_window),
        "--capsule-min-rgb",
        str(config.min_rgb),
        "--capsule-max-rgb-spread",
        str(config.max_rgb_spread),
        "--ink-min-darkening",
        str(config.ink_min_darkening),
        "--ink-max-gray",
        str(config.ink_max_gray),
        "--ink-persistence-frames",
        str(config.ink_persistence_frames),
        "--brush-exclusion-radius-ratio",
        str(config.brush_exclusion_radius_ratio),
    ]
    if config.roi is not None:
        command += ["--roi", *(str(value) for value in config.roi)]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"capsule trajectory_rec failed ({completed.returncode}): {detail}")
    report_path = output_dir / "report.json"
    if not report_path.is_file():
        raise RuntimeError(f"capsule trajectory_rec did not create {report_path}")

    # Record the target-specific parameters in the otherwise legacy-compatible
    # detector report.  Overflow fields produced by the reused low-level ink
    # processor are diagnostics only and are never read by this reward module.
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["target_detector"] = "gray_white_capsule_rgb_geometry"
    report["capsule_detector"] = {
        "min_rgb": config.min_rgb,
        "max_rgb_spread": config.max_rgb_spread,
        "uses_paper_roi_detection": False,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report_path


def score_capsule_coverage(
    report: dict[str, Any],
    transition_macro_ids: list[int],
    config: CapsuleVisualRewardConfig,
) -> tuple[list[float], list[float], list[dict[str, float]], dict[str, float]]:
    """Score cumulative ink pixels strictly inside the capsule target."""
    if report.get("status") != "ok":
        raise RuntimeError(
            f"capsule detector report status={report.get('status')!r}"
        )
    target_pixels = int(report.get("target_pill_area_px", 0))
    if target_pixels <= 0:
        raise ValueError(f"invalid capsule target area: {target_pixels}")

    step_count = len(transition_macro_ids)
    _ = config
    ink_by_step: dict[int, dict[str, Any]] = {}
    for frame in report.get("ink_frames", []):
        step_id = int(frame["frame_one_based"]) - 2
        if 0 <= step_id < step_count:
            ink_by_step[step_id] = frame

    step_rewards = [0.0] * step_count
    step_metrics: list[dict[str, float]] = []
    previous_coverage = 0.0
    last_ink_pixels = 0
    for step_id in range(step_count):
        ink_frame = ink_by_step.get(step_id)
        if ink_frame is not None:
            measured = int(ink_frame.get("inside_target_pixels", 0))
            if not 0 <= measured <= target_pixels:
                raise ValueError(
                    f"invalid inside-target ink area at step {step_id}: {measured}"
                )
            # The detector reports a cumulative mask. Preserve that invariant
            # if a partially written report happens to contain an older frame.
            last_ink_pixels = max(last_ink_pixels, measured)

        coverage = last_ink_pixels / target_pixels
        reward = coverage - previous_coverage
        previous_coverage = coverage
        step_rewards[step_id] = reward
        step_metrics.append(
            {
                "reward": reward,
                "coverage": coverage,
                "converge": coverage,
                "score": coverage,
                "ink_pixels": float(last_ink_pixels),
                "target_pixels": float(target_pixels),
            }
        )

    macro_rewards = [0.0] * (max(transition_macro_ids, default=-1) + 1)
    for step_id, macro_id in enumerate(transition_macro_ids):
        macro_rewards[macro_id] += step_rewards[step_id]
    empty = {
        "reward": 0.0,
        "coverage": 0.0,
        "converge": 0.0,
        "score": 0.0,
        "ink_pixels": 0.0,
        "target_pixels": float(target_pixels),
    }
    final = dict(step_metrics[-1] if step_metrics else empty)
    return step_rewards, macro_rewards, step_metrics, final
