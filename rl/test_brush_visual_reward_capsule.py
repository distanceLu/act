#!/usr/bin/env python3
"""Unit tests for coverage-only capsule reward scoring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

from brush_visual_reward_capsule import (  # noqa: E402
    CapsuleVisualRewardConfig,
    score_capsule_coverage,
)


class CapsuleCoverageRewardTest(unittest.TestCase):
    def test_reward_is_inside_ink_pixel_ratio_delta(self) -> None:
        report = {
            "status": "ok",
            "target_pill_area_px": 1000,
            "ink_frames": [
                {
                    "frame_one_based": 2,
                    "inside_target_pixels": 125,
                    "overflow_pixels": 900,
                },
                {
                    "frame_one_based": 3,
                    "inside_target_pixels": 400,
                    "overflow_pixels": 1200,
                },
            ],
        }

        rewards, _, metrics, final = score_capsule_coverage(
            report, [0, 1], CapsuleVisualRewardConfig()
        )

        self.assertAlmostEqual(rewards[0], 0.125)
        self.assertAlmostEqual(rewards[1], 0.275)
        self.assertAlmostEqual(sum(rewards), final["coverage"])
        self.assertAlmostEqual(final["coverage"], 0.4)
        self.assertEqual(final["ink_pixels"], 400.0)
        self.assertEqual(final["target_pixels"], 1000.0)
        self.assertEqual(metrics[-1]["score"], metrics[-1]["coverage"])
        self.assertNotIn("overflow", metrics[-1])


if __name__ == "__main__":
    unittest.main()
