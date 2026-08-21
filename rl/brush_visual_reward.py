#!/usr/bin/env python3
"""Convert trajectory_rec contact detections into dense real-robot PPO rewards."""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ACT_ROOT = Path(__file__).resolve().parents[1]
BATCH_SCRIPT = ACT_ROOT / "trajectory_rec/brush_trace_detection/tools/batch_brush_contact_distance.py"


@dataclass(frozen=True)
class BrushVisualRewardConfig:
    roi: tuple[int, int, int, int] = (250, 180, 1400, 300)
    reference_frame: int = 1
    median_window: int = 5
    search_samples: int = 12
    overflow_coef: float = 0.3
    lateral_tolerance_ratio: float = 0.5
    contact_radius_ratio: float = 0.5
    max_connect_gap_frames: int = 3
    ink_min_darkening: int = 35
    ink_max_gray: int = 55
    ink_persistence_frames: int = 2
    overflow_margin_ratio: float = 1.0
    brush_exclusion_radius_ratio: float = 2.0
    template_report: Path | None = None
    prefer_template: bool = False


@dataclass
class BrushVisualRewardResult:
    step_rewards: list[float]
    macro_rewards: list[float]
    step_metrics: list[dict[str, float]]
    final_metrics: dict[str, float]
    detector_report: Path
    score_report: Path


def parse_roi(value: str) -> tuple[int, int, int, int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError("visual reward ROI must be X,Y,WIDTH,HEIGHT")
    roi = tuple(int(part) for part in parts)
    if any(item < 0 for item in roi[:2]) or any(item <= 0 for item in roi[2:]):
        raise ValueError(f"invalid visual reward ROI: {roi}")
    return roi  # type: ignore[return-value]


def run_trajectory_conversion(sequence_dir: Path, output_dir: Path,
                              config: BrushVisualRewardConfig,
                              python_bin: str = sys.executable) -> Path:
    if not BATCH_SCRIPT.is_file():
        raise FileNotFoundError(f"trajectory_rec converter not found: {BATCH_SCRIPT}")
    command = [str(python_bin), str(BATCH_SCRIPT), str(sequence_dir),
               "--reference-frame", str(config.reference_frame), "--roi",
               *(str(value) for value in config.roi),
               "--median-window", str(config.median_window),
               "--output-dir", str(output_dir), "--auto-search",
               "--search-samples", str(config.search_samples),
               "--ink-min-darkening", str(config.ink_min_darkening),
               "--ink-max-gray", str(config.ink_max_gray),
               "--ink-persistence-frames", str(config.ink_persistence_frames),
               "--overflow-margin-ratio", str(config.overflow_margin_ratio),
               "--brush-exclusion-radius-ratio",
               str(config.brush_exclusion_radius_ratio)]
    if config.template_report is not None:
        command += ["--trace-template-report", str(config.template_report)]
    if config.prefer_template:
        command += ["--prefer-trace-template"]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"trajectory_rec failed ({completed.returncode}): {detail}")
    report_path = output_dir / "report.json"
    if not report_path.is_file():
        raise RuntimeError(f"trajectory_rec did not create {report_path}")
    return report_path


def _mark(mask: np.ndarray, center: float, radius: int) -> None:
    index = int(round(float(np.clip(center, 0.0, len(mask) - 1))))
    mask[max(0, index - radius):min(len(mask), index + radius + 1)] = True


def score_detection_report(report: dict[str, Any], transition_macro_ids: list[int],
                           config: BrushVisualRewardConfig):
    if report.get("status") != "ok":
        raise RuntimeError(f"trajectory_rec report status={report.get('status')!r}")
    length = float(report["trace_length_px"])
    width = float(report["trace_width_px"])
    if not np.isfinite(length) or length <= 0 or not np.isfinite(width) or width <= 0:
        raise ValueError(f"invalid trace geometry: length={length}, width={width}")
    step_count = len(transition_macro_ids)
    covered = np.zeros(max(1, int(math.ceil(length)) + 1), dtype=bool)
    overflowed = np.zeros_like(covered)
    radius = max(1, int(round(width * config.contact_radius_ratio)))
    lateral_limit = width * config.lateral_tolerance_ratio
    by_step: dict[int, list[dict[str, Any]]] = {}
    for frame in report.get("frames", []):
        step_id = int(frame["frame_one_based"]) - 2
        if 0 <= step_id < step_count:
            by_step.setdefault(step_id, []).append(frame)
    pixel_by_step = {
        int(frame["frame_one_based"]) - 2: frame
        for frame in report.get("ink_frames", [])
        if 0 <= int(frame["frame_one_based"]) - 2 < step_count
    }
    use_pixel_overflow = (
        report.get("overflow_mode") == "target_pill_pixel_area"
        and float(report.get("target_pill_area_px", 0)) > 0
        and bool(pixel_by_step)
    )

    step_rewards = [0.0] * step_count
    step_metrics: list[dict[str, float]] = []
    previous_score = 0.0
    previous_detection: tuple[int, float, float] | None = None
    last_pixel_metric: dict[str, Any] | None = None
    for step_id in range(step_count):
        for detection in by_step.get(step_id, []):
            frame_id = int(detection["frame_one_based"])
            axial = float(detection["axial_distance_px"])
            lateral = float(detection["lateral_offset_px"])
            samples = [(axial, lateral)]
            if previous_detection is not None:
                old_frame, old_axial, old_lateral = previous_detection
                if frame_id - old_frame <= config.max_connect_gap_frames:
                    count = max(2, int(math.ceil(abs(axial - old_axial))) + 1)
                    samples = zip(np.linspace(old_axial, axial, count),
                                  np.linspace(old_lateral, lateral, count))
            for sample_axial, sample_lateral in samples:
                inside = 0.0 <= sample_axial <= length and abs(sample_lateral) <= lateral_limit
                _mark(covered if inside else overflowed, sample_axial, radius)
            previous_detection = (frame_id, axial, lateral)
        coverage = float(covered.mean())
        if use_pixel_overflow:
            pixel = pixel_by_step.get(step_id, last_pixel_metric)
            if pixel is None:
                pixel = {
                    "pixel_overflow": 0.0,
                    "pixel_overflow_paint_ratio": 0.0,
                    "overflow_pixels": 0.0,
                    "paint_pixels": 0.0,
                }
            last_pixel_metric = pixel
            overflow = float(pixel["pixel_overflow"])
            overflow_ratio = float(pixel["pixel_overflow_paint_ratio"])
            overflow_pixels = float(pixel["overflow_pixels"])
            paint_pixels = float(pixel["paint_pixels"])
            target_pill_pixels = float(report["target_pill_area_px"])
        else:
            overflow = float(overflowed.mean())
            visited = np.logical_or(covered, overflowed)
            overflow_ratio = float(overflowed.sum() / max(int(visited.sum()), 1))
            overflow_pixels = float(overflowed.sum())
            paint_pixels = float(visited.sum())
            target_pill_pixels = float(len(overflowed))
        score = coverage - config.overflow_coef * overflow
        reward = score - previous_score
        previous_score = score
        step_rewards[step_id] = reward
        step_metrics.append({"reward": reward, "coverage": coverage,
                             "converge": coverage, "overflow": overflow,
                             "overflow_paint_ratio": overflow_ratio, "score": score,
                             "overflow_pixels": overflow_pixels,
                             "paint_pixels": paint_pixels,
                             "target_pill_pixels": target_pill_pixels})

    macro_rewards = [0.0] * (max(transition_macro_ids, default=-1) + 1)
    for step_id, macro_id in enumerate(transition_macro_ids):
        macro_rewards[macro_id] += step_rewards[step_id]
    empty = {"reward": 0.0, "coverage": 0.0, "converge": 0.0,
             "overflow": 0.0, "overflow_paint_ratio": 0.0, "score": 0.0,
             "overflow_pixels": 0.0, "paint_pixels": 0.0,
             "target_pill_pixels": float(report.get("target_pill_area_px", 0))}
    return step_rewards, macro_rewards, step_metrics, dict(step_metrics[-1] if step_metrics else empty)


def rewrite_transition_rewards(csv_path: Path, step_rewards: list[float]) -> None:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if "reward" not in fields or "step_id" not in fields:
        raise ValueError(f"transition CSV lacks reward/step_id: {csv_path}")
    for row in rows:
        step_id = int(row["step_id"])
        row["reward"] = f"{float(step_rewards[step_id]):.9f}"
    temp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(csv_path)


def score_recorded_episode(session_dir: Path, transition_macro_ids: list[int],
                           config: BrushVisualRewardConfig,
                           python_bin: str = sys.executable, *,
                           detector_output_dir: Path | None = None,
                           score_report_path: Path | None = None,
                           rewrite_rewards: bool = True) -> BrushVisualRewardResult:
    session_dir = Path(session_dir)
    detector_output_dir = (
        Path(detector_output_dir)
        if detector_output_dir is not None
        else session_dir / "trajectory_rec_reward"
    )
    detector_report = run_trajectory_conversion(
        session_dir / "camera_paper_aruco", detector_output_dir,
        config, python_bin)
    report = json.loads(detector_report.read_text(encoding="utf-8"))
    step_rewards, macro_rewards, step_metrics, final_metrics = score_detection_report(
        report, transition_macro_ids, config)
    if rewrite_rewards:
        rewrite_transition_rewards(
            session_dir / "world_model_transitions.csv", step_rewards
        )
    score_report = Path(score_report_path or session_dir / "visual_reward.json")
    score_report.parent.mkdir(parents=True, exist_ok=True)
    score_report.write_text(json.dumps({
        "formula": "reward_t = delta(coverage - overflow_coef * overflow)",
        "overflow_coef": config.overflow_coef,
        "roi": list(config.roi),
        "lateral_tolerance_ratio": config.lateral_tolerance_ratio,
        "contact_radius_ratio": config.contact_radius_ratio,
        "max_connect_gap_frames": config.max_connect_gap_frames,
        "overflow_mode": report.get("overflow_mode", "legacy_contact_path"),
        "ink_min_darkening": config.ink_min_darkening,
        "ink_max_gray": config.ink_max_gray,
        "ink_persistence_frames": config.ink_persistence_frames,
        "overflow_margin_ratio": config.overflow_margin_ratio,
        "brush_exclusion_radius_ratio": config.brush_exclusion_radius_ratio,
        "prefer_template": config.prefer_template,
        "detector_report": str(detector_report), "final_metrics": final_metrics,
        "macro_rewards": macro_rewards, "step_metrics": step_metrics,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return BrushVisualRewardResult(step_rewards, macro_rewards, step_metrics,
                                   final_metrics, detector_report, score_report)
