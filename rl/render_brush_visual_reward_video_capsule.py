#!/usr/bin/env python3
from __future__ import annotations
"""Render coverage-only rewards for the gray-white capsule target scene."""
'''
处理原始图片目录的命令：

  cd /data/lcx_workspace

  act/trajectory_rec/brush_trace_detection/.venv/bin/python \
    act/rl/render_brush_visual_reward_video_capsule.py \
    outputs/data_collect/2026-09-02/17-19-57/camera_paper_aruco \
    --output-dir outputs/brush_capsule_pixel_coverage/2026-09-02/17-19-57 \
    --fps 20

  直接处理 MP4 的命令：

  cd /data/lcx_workspace

  act/trajectory_rec/brush_trace_detection/.venv/bin/python \
    act/rl/render_brush_visual_reward_video_capsule.py \
    outputs/data_collect/2026-09-04/16-47-51/camera_paper_aruco/000_camera_paper_aruco_400x320.mp4 \
    --output-dir outputs/brush_capsule_pixel_coverage/video_test
'''



import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from brush_visual_reward_capsule import (
    CapsuleVisualRewardConfig,
    parse_roi,
    run_capsule_conversion,
    score_capsule_coverage,
)
from render_brush_visual_reward_video import (
    discover_episode_sequences,
    encode_mp4,
    extract_video_frames,
    select_episode_sequences,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence_dir",
        type=Path,
        help="input video, camera_paper_aruco directory, or date directory with --ratio",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--ratio", type=float,
        help="batch mode: randomly process this fraction of valid episodes (0, 1]",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-dir-name", default="camera_paper_aruco")
    parser.add_argument("--video-name", default="brush_capsule_coverage_reward.mp4")
    parser.add_argument(
        "--fps", type=float,
        help="output FPS (video defaults to source FPS; image input defaults to 20)",
    )
    parser.add_argument(
        "--video-detection-width",
        type=int,
        default=0,
        help="video decode width; 0 preserves native resolution (default: 0)",
    )
    parser.add_argument(
        "--roi",
        help="optional X,Y,WIDTH,HEIGHT crop; default is the complete frame",
    )
    parser.add_argument(
        "--reference-frame", type=int, default=1,
        help="one-based unobstructed frame before the brush touches the target",
    )
    parser.add_argument("--median-window", type=int, default=5)
    parser.add_argument("--capsule-min-rgb", type=int, default=150)
    parser.add_argument("--capsule-max-rgb-spread", type=int, default=65)
    parser.add_argument("--ink-min-darkening", type=int, default=35)
    parser.add_argument("--ink-max-gray", type=int, default=170)
    parser.add_argument("--ink-persistence-frames", type=int, default=2)
    parser.add_argument("--brush-exclusion-radius-ratio", type=float, default=2.0)
    return parser.parse_args()


def metric_row(
    frame_id: int,
    source: Path,
    metric: dict[str, float],
    detection: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "frame_one_based": frame_id,
        "source": str(source),
        "reward": metric["reward"],
        "coverage": metric["coverage"],
        "converge": metric["converge"],
        "score": metric["score"],
        "ink_pixels": metric.get("ink_pixels", 0.0),
        "target_pixels": metric.get("target_pixels", 0.0),
        "detected": detection is not None,
        "touching_trace": bool(detection and detection.get("touching_trace", False)),
        "axial_distance_px": detection.get("axial_distance_px") if detection else None,
        "lateral_offset_px": detection.get("lateral_offset_px") if detection else None,
        "detection_method": detection.get("method") if detection else None,
    }


def draw_overlay(
    image: np.ndarray,
    row: dict[str, Any],
    total_frames: int,
    target_mask: np.ndarray | None = None,
    ink_mask: np.ndarray | None = None,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    output = image.copy()
    if target_mask is not None and roi is not None:
        roi_x, roi_y, roi_width, roi_height = roi
        if target_mask.shape == (roi_height, roi_width):
            view = output[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]
            if ink_mask is not None and ink_mask.shape == target_mask.shape:
                inside = (ink_mask > 0) & (target_mask > 0)
                original = view[inside].astype(np.float32)
                ink_color = np.array((255, 0, 255), dtype=np.float32)
                view[inside] = np.clip(
                    original * 0.25 + ink_color * 0.75, 0, 255
                ).astype(np.uint8)
            contours, _ = cv2.findContours(
                target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(view, contours, -1, (255, 255, 0), 2, cv2.LINE_AA)

    height, width = output.shape[:2]
    scale = max(0.42, min(0.85, width / 1100.0))
    line_step = max(22, int(round(34 * scale / 0.7)))
    panel_height = min(height - 8, 18 + line_step * 4)
    panel_width = min(width - 8, max(270, int(round(580 * scale))))
    overlay = output.copy()
    cv2.rectangle(overlay, (4, 4), (4 + panel_width, 4 + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.70, output, 0.30, 0.0, output)

    lines = [
        (f"Frame {row['frame_one_based']}/{total_frames}", (255, 255, 255)),
        (f"Reward = delta coverage: {float(row['reward']):+.6f}", (80, 230, 80)),
        (
            f"Ink (magenta): {int(float(row['ink_pixels']))}/"
            f"{int(float(row['target_pixels']))} px",
            (255, 120, 255),
        ),
        (f"Coverage: {float(row['coverage']):.6f}", (255, 220, 80)),
    ]
    for line_id, (label, color) in enumerate(lines):
        cv2.putText(
            output,
            label,
            (12, 25 + line_step * line_id),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1 if scale < 0.6 else 2,
            cv2.LINE_AA,
        )
    return output


def _config(args: argparse.Namespace) -> CapsuleVisualRewardConfig:
    if args.fps is None or args.fps <= 0:
        raise ValueError("fps must be positive")
    if args.video_detection_width < 0:
        raise ValueError("video detection width must be non-negative")
    if not 0 <= args.capsule_min_rgb <= 255:
        raise ValueError("capsule min RGB must be in 0..255")
    if not 0 <= args.capsule_max_rgb_spread <= 255:
        raise ValueError("capsule max RGB spread must be in 0..255")
    return CapsuleVisualRewardConfig(
        roi=parse_roi(args.roi),
        reference_frame=args.reference_frame,
        median_window=args.median_window,
        min_rgb=args.capsule_min_rgb,
        max_rgb_spread=args.capsule_max_rgb_spread,
        ink_min_darkening=args.ink_min_darkening,
        ink_max_gray=args.ink_max_gray,
        ink_persistence_frames=args.ink_persistence_frames,
        brush_exclusion_radius_ratio=args.brush_exclusion_radius_ratio,
    )


def render_sequence(
    args: argparse.Namespace,
    sequence_dir: Path,
    output_dir: Path,
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    images = sorted(sequence_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no JPG frames found in {sequence_dir}")
    config = _config(args)

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frames_dir.glob("frame_*.jpg"):
        old_frame.unlink()

    detector_report_path = run_capsule_conversion(
        sequence_dir, output_dir / "trajectory_rec_capsule", config
    )
    detector_report = json.loads(detector_report_path.read_text(encoding="utf-8"))
    transition_macro_ids = list(range(max(0, len(images) - 1)))
    step_rewards, _, step_metrics, final_metrics = score_capsule_coverage(
        detector_report, transition_macro_ids, config
    )
    zero = {
        "reward": 0.0,
        "coverage": 0.0,
        "converge": 0.0,
        "score": 0.0,
        "ink_pixels": 0.0,
        "target_pixels": float(detector_report["target_pill_area_px"]),
    }
    detections = {
        int(item["frame_one_based"]): item
        for item in detector_report.get("frames", [])
    }
    ink_frames = {
        int(item["frame_one_based"]): item
        for item in detector_report.get("ink_frames", [])
    }
    target_mask = cv2.imread(
        str(detector_report.get("target_pill_mask", "")), cv2.IMREAD_GRAYSCALE
    )
    roi = tuple(int(value) for value in detector_report["roi_xywh"])

    rows: list[dict[str, Any]] = []
    for index, source in enumerate(images):
        frame_id = index + 1
        metric = zero if index == 0 else step_metrics[index - 1]
        row = metric_row(frame_id, source, metric, detections.get(frame_id))
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"failed to read {source}")
        ink_frame = ink_frames.get(frame_id)
        ink_mask = (
            cv2.imread(str(ink_frame["accumulated_ink_mask"]), cv2.IMREAD_GRAYSCALE)
            if ink_frame is not None else None
        )
        annotated = draw_overlay(
            image, row, len(images), target_mask=target_mask, ink_mask=ink_mask, roi=roi
        )
        output_frame = frames_dir / f"frame_{frame_id:06d}.jpg"
        if not cv2.imwrite(str(output_frame), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"failed to write {output_frame}")
        rows.append(row)

    csv_path = output_dir / "frame_rewards.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    video_path = output_dir / args.video_name
    encode_mp4(frames_dir, video_path, args.fps)
    summary: dict[str, Any] = {
        "sequence_dir": str(sequence_dir),
        "frame_count": len(images),
        "fps": args.fps,
        "formula": "reward_t = coverage_t - coverage_(t-1)",
        "coverage_definition": "inside_target_ink_pixels / target_pixels",
        "target_detector": "gray_white_capsule_rgb_geometry",
        "config": {
            "roi": list(config.roi) if config.roi is not None else None,
            "reference_frame": config.reference_frame,
            "capsule_min_rgb": config.min_rgb,
            "capsule_max_rgb_spread": config.max_rgb_spread,
            "median_window": config.median_window,
            "ink_min_darkening": config.ink_min_darkening,
            "ink_max_gray": config.ink_max_gray,
            "ink_persistence_frames": config.ink_persistence_frames,
            "brush_exclusion_radius_ratio": config.brush_exclusion_radius_ratio,
        },
        "reward_sum": float(sum(step_rewards)),
        "reward_min": float(min(step_rewards, default=0.0)),
        "reward_max": float(max(step_rewards, default=0.0)),
        "final_metrics": final_metrics,
        "detector_report": str(detector_report_path),
        "frame_rewards_csv": str(csv_path),
        "annotated_frames_dir": str(frames_dir),
        "video": str(video_path),
    }
    if source_metadata is not None:
        summary["source_video"] = source_metadata
    summary_path = output_dir / "reward_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def run_batch(args: argparse.Namespace) -> int:
    sequences = discover_episode_sequences(args.sequence_dir, args.camera_dir_name)
    if not sequences:
        raise FileNotFoundError(
            f"no non-empty {args.camera_dir_name} directories found in {args.sequence_dir}"
        )
    selected = select_episode_sequences(sequences, args.ratio, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, (episode, sequence_dir) in enumerate(selected, start=1):
        episode_output = args.output_dir / episode
        print(f"[{index}/{len(selected)}] processing {episode}", file=sys.stderr, flush=True)
        try:
            summary = render_sequence(args, sequence_dir, episode_output)
        except Exception as error:
            failures.append({
                "episode": episode,
                "sequence_dir": str(sequence_dir),
                "error": f"{type(error).__name__}: {error}",
            })
            print(f"[{index}/{len(selected)}] failed {episode}: {error}", file=sys.stderr)
            continue
        results.append({
            "episode": episode,
            "reward_sum": summary["reward_sum"],
            "final_metrics": summary["final_metrics"],
            "video": summary["video"],
        })
    batch_summary = {
        "input_date_dir": str(args.sequence_dir),
        "ratio": args.ratio,
        "seed": args.seed,
        "valid_episode_count": len(sequences),
        "selected_episode_count": len(selected),
        "completed_episode_count": len(results),
        "failed_episode_count": len(failures),
        "results": results,
        "failures": failures,
    }
    path = args.output_dir / "batch_reward_summary.json"
    path.write_text(json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(batch_summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    if args.ratio is not None:
        if args.sequence_dir.is_file():
            raise ValueError("--ratio batch mode requires a date directory")
        if args.fps is None:
            args.fps = 20.0
        return run_batch(args)

    source_metadata: dict[str, Any] | None = None
    sequence_dir = args.sequence_dir
    if sequence_dir.is_file():
        source_video = sequence_dir.resolve()
        extracted_dir = args.output_dir / "source_frames"
        _, metadata = extract_video_frames(
            source_video, extracted_dir, args.video_detection_width
        )
        if args.fps is None:
            args.fps = float(metadata["fps"])
        source_metadata = {"path": str(source_video), **metadata}
        sequence_dir = extracted_dir
    elif args.fps is None:
        args.fps = 20.0

    summary = render_sequence(args, sequence_dir, args.output_dir, source_metadata)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

