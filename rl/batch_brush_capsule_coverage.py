#!/usr/bin/env python3
"""Run trajectory_rec with the gray-white capsule detector.

The established batch processor is reused for brush contact, temporal ink
confirmation and report rendering.  Only its target detector is replaced in
this process; the legacy entry point and its behavior remain untouched.
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

TOOLS_DIR = (
    Path(__file__).resolve().parents[1]
    / "trajectory_rec/brush_trace_detection/tools"
)
sys.path.insert(0, str(TOOLS_DIR))

import batch_brush_contact_distance as batch
from gray_capsule_detector import GrayCapsuleConfig, detect_gray_capsule

_legacy_target_pill_masks = batch._target_pill_masks


def _target_only_masks(trace, image_shape, _overflow_margin_ratio):
    """Use the capsule itself as the only legal ink-detection region."""
    target, _, _ = _legacy_target_pill_masks(trace, image_shape, 1.0)
    return target, target.copy(), 0


def _capsule_options(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--capsule-min-rgb", type=int, default=150)
    parser.add_argument("--capsule-max-rgb-spread", type=int, default=65)
    return parser.parse_known_args(argv)


def main() -> int:
    options, remaining = _capsule_options(sys.argv[1:])
    config = GrayCapsuleConfig(
        min_rgb=options.capsule_min_rgb,
        max_rgb_spread=options.capsule_max_rgb_spread,
    )
    # batch._choose_reference resolves this module global at call time.  The
    # assignment is local to this new subprocess and cannot alter legacy runs.
    batch.detect_hollow_trace = functools.partial(detect_gray_capsule, config=config)
    batch._target_pill_masks = _target_only_masks
    sys.argv = [sys.argv[0], *remaining]
    return batch.main()


if __name__ == "__main__":
    raise SystemExit(main())

