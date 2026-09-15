#!/usr/bin/env python3
"""Tests for the dark-sheet gray-white capsule detector."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


RL_DIR = Path(__file__).resolve().parent
TOOLS_DIR = RL_DIR.parent / "trajectory_rec/brush_trace_detection/tools"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(RL_DIR))

from gray_capsule_detector import detect_gray_capsule  # noqa: E402


def _scene(include_capsule: bool = True) -> np.ndarray:
    image = np.full((320, 400, 3), (92, 96, 98), dtype=np.uint8)
    # Real-scene distractors: saturated green knob, bright edge tape and a
    # vertical neutral brush nib.  None satisfies all capsule constraints.
    cv2.circle(image, (20, 180), 45, (85, 230, 170), -1)
    cv2.rectangle(image, (0, 105), (55, 148), (205, 207, 208), -1)
    cv2.rectangle(image, (300, 0), (325, 125), (218, 216, 212), -1)
    if include_capsule:
        cv2.rectangle(image, (113, 142), (355, 194), (218, 220, 219), -1)
        cv2.circle(image, (113, 168), 26, (218, 220, 219), -1)
        cv2.circle(image, (355, 168), 26, (218, 220, 219), -1)
    return image


class DetectGrayCapsuleTest(unittest.TestCase):
    def test_selects_capsule_over_scene_distractors(self) -> None:
        detection = detect_gray_capsule(_scene())

        self.assertAlmostEqual(detection.center_x, 234.0, delta=5.0)
        self.assertAlmostEqual(detection.center_y, 168.0, delta=4.0)
        self.assertGreater(detection.length_px, 285.0)
        self.assertLess(abs(detection.angle_deg), 2.0)

    def test_rejects_distractors_without_capsule(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "gray-white capsule"):
            detect_gray_capsule(_scene(include_capsule=False))


if __name__ == "__main__":
    unittest.main()

