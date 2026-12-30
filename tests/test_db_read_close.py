import unittest

import numpy as np
import pandas as pd

from scripts.exploratory.db_read_close import score_pair, score_plays


class ReadCloseTests(unittest.TestCase):
    def setUp(self):
        self.offsets = np.arange(-300, 900, 100)
        self.release = 1000
        self.arrival = 1800
        # The target travels four yards to the evaluation point at x=10.
        self.receiver = self.track(np.linspace(6, 10, len(self.offsets)))

    def track(self, x):
        return pd.DataFrame({"ms": self.release + self.offsets, "x": x, "y": 0.0})

    def test_signed_closure_and_arrival(self):
        defender = self.track(6 + 0.4 * np.maximum(self.offsets / 100, 0))
        score = score_pair(defender, self.receiver, self.release, self.arrival)
        self.assertEqual(score["status"], "scored")
        self.assertAlmostEqual(score["read_close_05_yd"], 2)
        self.assertAlmostEqual(score["travel_needed_yd"], 2)
        self.assertAlmostEqual(score["travel_05_yd"], 2)
        self.assertAlmostEqual(score["travel_05_ratio"], 1)
        self.assertAlmostEqual(score["target_gap_at_release_yd"], 12 / 11)
        self.assertEqual(score["response_state"], "post-release close")
        self.assertAlmostEqual(score["post_onset_03_yd"], 1.2)
        self.assertAlmostEqual(score["time_to_2yd_s"], 0.5)
        self.assertTrue(score["within_2yd_at_arrival"])

        defender["x"] = 6 - 0.4 * np.maximum(self.offsets / 100, 0)
        away = score_pair(defender, self.receiver, self.release, self.arrival)
        self.assertAlmostEqual(away["read_close_05_yd"], -2)
        self.assertEqual(away["response_state"], "no sustained close")
        self.assertTrue(np.isnan(away["time_to_2yd_s"]))
        self.assertAlmostEqual(away["travel_05_ratio"], 1)

    def test_travel_counts_path_length(self):
        defender = self.track(6)
        defender["y"] = [0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0]
        score = score_pair(defender, self.receiver, self.release, self.arrival)
        self.assertAlmostEqual(score["read_close_05_yd"], 0)
        self.assertAlmostEqual(score["travel_05_yd"], 4)
        self.assertAlmostEqual(score["travel_05_ratio"], 2)

    def test_pass_outcome_uses_result_and_touchdown_tag(self):
        defender = self.track(6).assign(game_id=1, play_id=1, nfl_id=2, event=None)
        receiver = self.receiver.assign(game_id=1, play_id=1, nfl_id=3, event=None)
        receiver.loc[receiver.ms.eq(self.release), "event"] = "pass_forward"
        receiver.loc[receiver.ms.eq(self.arrival), "event"] = "pass_arrived"
        final_frame = receiver.tail(1).assign(ms=self.arrival + 100, event="pass_outcome_touchdown")
        tracking = pd.concat([defender, receiver, final_frame], ignore_index=True)
        pairs = pd.DataFrame({
            "game_id": [1, 1], "play_id": [1, 1], "nfl_id": [2, 2], "target_id": [3, 3],
            "pass_result": ["C", "I"],
        })
        self.assertEqual(score_plays(pairs, tracking).pass_outcome.tolist(), ["touchdown", "incomplete"])
        self.assertEqual(score_plays(pairs, tracking.iloc[:-1]).pass_outcome.tolist(), ["catch", "incomplete"])

    def test_already_closing_and_stationary(self):
        moving = self.track(6 + 0.3 * self.offsets / 100)
        score = score_pair(moving, self.receiver, self.release, self.arrival)
        self.assertEqual(score["response_state"], "already closing")
        self.assertTrue(np.isnan(score["release_to_close_s"]))
        stationary = score_pair(self.track(6), self.receiver, self.release, self.arrival)
        self.assertAlmostEqual(stationary["read_close_05_yd"], 0)

    def test_exclusions(self):
        defender = self.track(6)
        self.assertEqual(
            score_pair(defender, self.receiver, self.release, self.release + 400)["status"],
            "flight under 0.5 s",
        )
        self.assertEqual(
            score_pair(defender.drop(index=5), self.receiver, self.release, self.arrival)["status"],
            "incomplete or invalid tracking window",
        )

    def test_already_in_range_is_observed_without_a_ratio(self):
        defender = self.track(8 - 0.3 * np.maximum(self.offsets / 100, 0))
        score = score_pair(defender, self.receiver, self.release, self.arrival)
        self.assertEqual(score["status"], "already within 2 yd at release")
        self.assertEqual(score["travel_needed_yd"], 0)
        self.assertAlmostEqual(score["travel_05_yd"], 1.5)
        self.assertTrue(np.isnan(score["travel_05_ratio"]))
        self.assertTrue(score["within_2yd_by_arrival"])
        self.assertFalse(score["within_2yd_at_arrival"])


if __name__ == "__main__":
    unittest.main()
