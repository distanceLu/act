#!/usr/bin/env python3
"""Render trajectory_rec coverage/overflow rewards over raw paper-camera frames."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from brush_visual_reward import (
    BrushVisualRewardConfig,
    parse_roi,
    run_trajectory_conversion,
    score_detection_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score paper-camera frames and render H.264 reward videos. Pass a single "
            "camera_paper_aruco directory for the original single-sequence mode, or "
            "pass a date directory together with --ratio for batch mode."
        )
    )
    parser.add_argument(
        "sequence_dir",
        type=Path,
        help="camera_paper_aruco directory, or a date directory when --ratio is set",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="single-sequence output directory, or batch output root",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        help="batch mode: randomly process this fraction of valid episodes (0, 1]",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="batch-mode random seed (default: 0, for reproducible sampling)",
    )
    parser.add_argument(
        "--camera-dir-name",
        default="camera_paper_aruco",
        help="camera subdirectory to process in every episode",
    )
    parser.add_argument("--video-name", default="brush_visual_reward.mp4")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--roi", default="250,180,1400,300")
    parser.add_argument("--reference-frame", type=int, default=1)
    parser.add_argument("--median-window", type=int, default=5)
    parser.add_argument("--search-samples", type=int, default=12)
    parser.add_argument("--overflow-coef", type=float, default=0.3)
    parser.add_argument("--lateral-tolerance-ratio", type=float, default=0.5)
    parser.add_argument("--contact-radius-ratio", type=float, default=0.5)
    parser.add_argument("--max-connect-gap-frames", type=int, default=3)
    parser.add_argument("--ink-min-darkening", type=int, default=35)
    parser.add_argument("--ink-max-gray", type=int, default=55)
    parser.add_argument("--ink-persistence-frames", type=int, default=2)
    parser.add_argument("--overflow-margin-ratio", type=float, default=0.5)
    parser.add_argument("--brush-exclusion-radius-ratio", type=float, default=2.0)
    parser.add_argument("--template-report", type=Path)
    return parser.parse_args()


def discover_episode_sequences(
    date_dir: Path, camera_dir_name: str
) -> list[tuple[str, Path]]:
    """Return immediate child episodes containing a non-empty camera sequence."""
    if not date_dir.is_dir():
        raise NotADirectoryError(f"batch input directory does not exist: {date_dir}")

    sequences: list[tuple[str, Path]] = []
    for episode_dir in sorted(path for path in date_dir.iterdir() if path.is_dir()):
        sequence_dir = episode_dir / camera_dir_name
        if sequence_dir.is_dir() and any(sequence_dir.glob("*.jpg")):
            sequences.append((episode_dir.name, sequence_dir))
    return sequences


def select_episode_sequences(
    sequences: list[tuple[str, Path]], ratio: float, seed: int
) -> list[tuple[str, Path]]:
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in the interval (0, 1]")
    if not sequences:
        return []

    # ceil ensures any positive ratio processes at least one episode and never
    # silently undershoots the requested fraction.
    sample_count = min(len(sequences), math.ceil(len(sequences) * ratio))
    selected = random.Random(seed).sample(sequences, sample_count)
    return sorted(selected, key=lambda item: item[0])


def metric_row(frame_id: int, source: Path, metric: dict[str, float],
               detection: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "frame_one_based": frame_id,
        "source": str(source),
        "reward": metric["reward"],
        "coverage": metric["coverage"],
        "converge": metric["converge"],
        "overflow": metric["overflow"],
        "overflow_paint_ratio": metric["overflow_paint_ratio"],
        "overflow_pixels": metric.get("overflow_pixels", 0.0),
        "paint_pixels": metric.get("paint_pixels", 0.0),
        "target_pill_pixels": metric.get("target_pill_pixels", 0.0),
        "score": metric["score"],
        "detected": detection is not None,
        "touching_trace": bool(detection and detection.get("touching_trace", False)),
        "axial_distance_px": detection.get("axial_distance_px") if detection else None,
        "lateral_offset_px": detection.get("lateral_offset_px") if detection else None,
        "detection_method": detection.get("method") if detection else None,
    }


def draw_overlay(
    image: np.ndarray, row: dict[str, Any], total_frames: int,
    target_mask: np.ndarray | None = None, ink_mask: np.ndarray | None = None,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    output = image.copy()
    if target_mask is not None and ink_mask is not None and roi is not None:
        roi_x, roi_y, roi_width, roi_height = roi
        if target_mask.shape == ink_mask.shape == (roi_height, roi_width):
            view = output[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]
            paint = ink_mask > 0
            inside = paint & (target_mask > 0)
            overflow = paint & (target_mask == 0)
            tint = view.copy()
            tint[inside] = (40, 210, 40)
            tint[overflow] = (20, 20, 255)
            view[:] = cv2.addWeighted(tint, 0.48, view, 0.52, 0.0)
            contours, _ = cv2.findContours(
                target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(view, contours, -1, (255, 255, 0), 3, cv2.LINE_AA)

    overlay = output.copy()
    cv2.rectangle(overlay, (20, 20), (940, 328), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.72, output, 0.28, 0.0, output)

    reward = float(row["reward"])
    reward_color = (80, 230, 80) if reward >= 0.0 else (70, 70, 255)
    overflow_pixels = int(round(float(row.get("overflow_pixels", 0.0))))
    target_pixels = int(round(float(row.get("target_pill_pixels", 0.0))))
    lines = [
        (f"Frame: {row['frame_one_based']:04d}/{total_frames:04d}", (255, 255, 255)),
        (f"Reward: {reward:+.6f}", reward_color),
        (f"Coverage / Converge: {float(row['coverage']):.6f}", (255, 220, 80)),
        (f"Overflow: {float(row['overflow']):.6f} ({overflow_pixels}/{target_pixels} px)", (80, 150, 255)),
        (f"Overflow / paint: {float(row['overflow_paint_ratio']):.6f}", (100, 180, 255)),
        (f"Score: {float(row['score']):.6f}", (80, 255, 255)),
    ]
    for line_id, (label, color) in enumerate(lines):
        cv2.putText(
            output, label, (42, 63 + 48 * line_id), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, color, 2, cv2.LINE_AA,
        )
    return output


def encode_mp4(frames_dir: Path, video_path: Path, fps: float) -> None:
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", f"{fps:g}", "-start_number", "1",
        "-i", str(frames_dir / "frame_%06d.jpg"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({completed.returncode}): {completed.stderr.strip()}")


def render_sequence(
    args: argparse.Namespace, sequence_dir: Path, output_dir: Path
) -> dict[str, Any]:
    images = sorted(sequence_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"no JPG frames found in {sequence_dir}")
    if args.fps <= 0:
        raise ValueError("fps must be positive")

    config = BrushVisualRewardConfig(
        roi=parse_roi(args.roi),
        reference_frame=args.reference_frame,
        median_window=args.median_window,
        search_samples=args.search_samples,
        overflow_coef=args.overflow_coef,
        lateral_tolerance_ratio=args.lateral_tolerance_ratio,
        contact_radius_ratio=args.contact_radius_ratio,
        max_connect_gap_frames=args.max_connect_gap_frames,
        ink_min_darkening=args.ink_min_darkening,
        ink_max_gray=args.ink_max_gray,
        ink_persistence_frames=args.ink_persistence_frames,
        overflow_margin_ratio=args.overflow_margin_ratio,
        brush_exclusion_radius_ratio=args.brush_exclusion_radius_ratio,
        template_report=args.template_report,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    detector_report_path = run_trajectory_conversion(
        sequence_dir, output_dir / "trajectory_rec", config
    )
    detector_report = json.loads(detector_report_path.read_text(encoding="utf-8"))

    # Frame 1 is the pre-transition baseline. Frame N contains the cumulative
    # metric and delta reward for transition frame N-1 -> frame N.
    transition_macro_ids = list(range(max(0, len(images) - 1)))
    step_rewards, _, step_metrics, final_metrics = score_detection_report(
        detector_report, transition_macro_ids, config
    )
    zero = {
        "reward": 0.0, "coverage": 0.0, "converge": 0.0,
        "overflow": 0.0, "overflow_paint_ratio": 0.0, "score": 0.0,
        "overflow_pixels": 0.0, "paint_pixels": 0.0,
        "target_pill_pixels": float(detector_report.get("target_pill_area_px", 0)),
    }
    detections = {
        int(item["frame_one_based"]): item for item in detector_report.get("frames", [])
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
    summary = {
        "sequence_dir": str(sequence_dir),
        "frame_count": len(images),
        "fps": args.fps,
        "formula": "reward_t = delta(coverage - overflow_coef * overflow)",
        "config": {
            "roi": list(config.roi),
            "reference_frame": config.reference_frame,
            "median_window": config.median_window,
            "search_samples": config.search_samples,
            "overflow_coef": config.overflow_coef,
            "lateral_tolerance_ratio": config.lateral_tolerance_ratio,
            "contact_radius_ratio": config.contact_radius_ratio,
            "max_connect_gap_frames": config.max_connect_gap_frames,
            "ink_min_darkening": config.ink_min_darkening,
            "ink_max_gray": config.ink_max_gray,
            "ink_persistence_frames": config.ink_persistence_frames,
            "overflow_margin_ratio": config.overflow_margin_ratio,
            "brush_exclusion_radius_ratio": config.brush_exclusion_radius_ratio,
        },
        "overflow_mode": detector_report.get("overflow_mode", "legacy_contact_path"),
        "reward_sum": float(sum(step_rewards)),
        "reward_min": float(min(step_rewards, default=0.0)),
        "reward_max": float(max(step_rewards, default=0.0)),
        "final_metrics": final_metrics,
        "detector_report": str(detector_report_path),
        "frame_rewards_csv": str(csv_path),
        "annotated_frames_dir": str(frames_dir),
        "video": str(video_path),
    }
    summary_path = output_dir / "reward_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def run_batch(args: argparse.Namespace) -> int:
    sequences = discover_episode_sequences(args.sequence_dir, args.camera_dir_name)
    if not sequences:
        raise FileNotFoundError(
            f"no non-empty {args.camera_dir_name} directories found in "
            f"{args.sequence_dir}"
        )
    selected = select_episode_sequences(sequences, args.ratio, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, (episode, sequence_dir) in enumerate(selected, start=1):
        episode_output_dir = args.output_dir / episode
        print(
            f"[{index}/{len(selected)}] processing {episode}: {sequence_dir}",
            file=sys.stderr,
            flush=True,
        )
        try:
            summary = render_sequence(args, sequence_dir, episode_output_dir)
        except Exception as error:
            failures.append(
                {
                    "episode": episode,
                    "sequence_dir": str(sequence_dir),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(f"[{index}/{len(selected)}] failed {episode}: {error}", file=sys.stderr)
            continue
        results.append(
            {
                "episode": episode,
                "sequence_dir": str(sequence_dir),
                "output_dir": str(episode_output_dir),
                "reward_sum": summary["reward_sum"],
                "final_metrics": summary["final_metrics"],
                "reward_summary": str(episode_output_dir / "reward_summary.json"),
                "video": summary["video"],
            }
        )

    batch_summary = {
        "input_date_dir": str(args.sequence_dir),
        "output_dir": str(args.output_dir),
        "camera_dir_name": args.camera_dir_name,
        "ratio": args.ratio,
        "seed": args.seed,
        "rounding": "ceil",
        "valid_episode_count": len(sequences),
        "selected_episode_count": len(selected),
        "selected_episodes": [episode for episode, _ in selected],
        "completed_episode_count": len(results),
        "failed_episode_count": len(failures),
        "results": results,
        "failures": failures,
    }
    batch_summary_path = args.output_dir / "batch_reward_summary.json"
    batch_summary_path.write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(batch_summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    if args.ratio is not None:
        return run_batch(args)

    summary = render_sequence(args, args.sequence_dir, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
