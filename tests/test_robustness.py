"""Checks added after the freeze: seed-averaged choice, pilot rules and 14-day blocks."""

import unittest

import numpy as np
import pandas as pd

from hotel_cancellation.metrics import paired_mean_gain
from hotel_cancellation.pilot import success_probability
from hotel_cancellation.robustness import (
    block_lifts,
    block_summary,
    first_value,
    rule_probabilities,
    seed_averaged_gain,
)


def ranked_days(days: int = 30, per_day: int = 40, seed: int = 7) -> pd.DataFrame:
    """Two hotels with ``per_day`` candidates a day and three noisy scores of one risk."""
    rng = np.random.default_rng(seed)
    n = days * per_day * 2
    risk = rng.random(n)
    frame = pd.DataFrame(
        {
            "hotel": np.repeat(["City Hotel", "Resort Hotel"], days * per_day),
            "snapshot_date": np.tile(
                np.repeat(pd.date_range("2016-06-01", periods=days), per_day), 2
            ),
            "label": (rng.random(n) < 0.05 + 0.3 * risk).astype(np.int64),
        }
    )
    for name, noise in (("a", 0.2), ("b", 0.4), ("reference", 1.5)):
        frame[name] = risk + noise * rng.standard_normal(n)
    return frame


class SeedAveragedGainTests(unittest.TestCase):
    def test_one_model_reproduces_the_stage_2_gain_and_its_standard_error(self) -> None:
        frame = ranked_days()
        ours = seed_averaged_gain(frame, ["a"], "reference", k=5, block_days=7, samples=300)
        stage_2 = paired_mean_gain(frame, "a", "reference", 5, 7, 300, 42)
        for key in ("gain", "standard_error", "gain_low", "gain_high"):
            self.assertAlmostEqual(ours[key], stage_2[key], places=12)

    def test_gain_of_several_seeds_is_the_mean_of_their_gains(self) -> None:
        frame = ranked_days()
        both = seed_averaged_gain(frame, ["a", "b"], "reference", k=5, block_days=7, samples=50)
        single = [
            seed_averaged_gain(frame, [name], "reference", k=5, block_days=7, samples=50)["gain"]
            for name in ("a", "b")
        ]
        self.assertAlmostEqual(both["gain"], float(np.mean(single)), places=12)
        by_hotel = both["City Hotel: gain"] + both["Resort Hotel: gain"]
        self.assertAlmostEqual(by_hotel, 2 * both["gain"], places=12)


class PilotRuleTests(unittest.TestCase):
    def test_former_rule_matches_the_stage_2_power_without_a_contact_effect(self) -> None:
        chances = rule_probabilities(840, 0.2, 0.13, 0.0375, deff=2.0)
        stage_2 = success_probability(840, 0.13, 0.0375, 2.0)
        self.assertAlmostEqual(chances["former"], stage_2, delta=0.02)
        self.assertLessEqual(chances["revised"], chances["holdout"])

    def test_contact_effect_in_arm_m_hurts_only_the_former_rule(self) -> None:
        base = rule_probabilities(840, 0.3, 0.157, 0.0375, deff=1.8)
        saved = rule_probabilities(840, 0.3, 0.157, 0.0375, deff=1.8, effect_model=0.75)
        self.assertEqual(saved["holdout"], base["holdout"])
        self.assertLess(saved["former"], base["former"] - 0.3)
        self.assertAlmostEqual(saved["revised"], saved["holdout"], delta=0.01)

    def test_a_larger_holdout_helps_the_revised_rule(self) -> None:
        small = rule_probabilities(840, 0.2, 0.13, 0.0375, deff=2.0)
        large = rule_probabilities(840, 0.4, 0.13, 0.0375, deff=2.0)
        self.assertGreater(large["revised"], small["revised"])


class BlockLiftTests(unittest.TestCase):
    def test_blocks_are_whole_fourteen_day_spans_per_hotel(self) -> None:
        blocks = block_lifts({"window": ranked_days(days=30)}, models=("a", "reference"))
        self.assertEqual(len(blocks), 2 * 2 * 2)
        self.assertTrue(blocks["days"].eq(14).all())
        summary = block_summary(blocks)
        self.assertTrue(summary["share_below_2"].between(0, 1).all())
        self.assertEqual(set(summary["model"]), {"a", "reference"})

    def test_first_value_filters_on_every_keyword(self) -> None:
        table = pd.DataFrame(
            {"arm": ["M", "C", "M"], "hotels": ["both", "both", "City"], "rate": [0.1, 0.2, 0.3]}
        )
        self.assertEqual(first_value(table, "rate", arm="M", hotels="City"), 0.3)
        self.assertEqual(first_value(table, "rate"), 0.1)


if __name__ == "__main__":
    unittest.main()
