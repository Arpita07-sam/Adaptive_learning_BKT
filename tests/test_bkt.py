"""Unit tests for the pure Bayesian Knowledge Tracing calculations."""

import os
import unittest
from unittest.mock import patch

import bkt


PARAMETERS = {
    "p_l0": 0.20,
    "p_t": 0.30,
    "p_g": 0.20,
    "p_s": 0.10,
}


class BKTFormulaTests(unittest.TestCase):
    def test_initial_probability_uses_p_l0(self):
        result = bkt.update_mastery_detailed(
            None,
            True,
            **PARAMETERS,
        )

        self.assertAlmostEqual(result["prior"], PARAMETERS["p_l0"])

    def test_correct_answer_posterior_and_transition(self):
        result = bkt.update_mastery_detailed(
            0.20,
            True,
            **PARAMETERS,
        )

        expected_posterior = (0.20 * 0.90) / (
            (0.20 * 0.90) + (0.80 * 0.20)
        )
        expected_new = expected_posterior + (
            (1.0 - expected_posterior) * 0.30
        )

        self.assertAlmostEqual(result["posterior"], expected_posterior)
        self.assertAlmostEqual(result["new_probability"], expected_new)
        self.assertTrue(result["updated"])

    def test_incorrect_answer_posterior_and_transition(self):
        result = bkt.update_mastery_detailed(
            0.20,
            False,
            **PARAMETERS,
        )

        expected_posterior = (0.20 * 0.10) / (
            (0.20 * 0.10) + (0.80 * 0.80)
        )
        expected_new = expected_posterior + (
            (1.0 - expected_posterior) * 0.30
        )

        self.assertAlmostEqual(result["posterior"], expected_posterior)
        self.assertAlmostEqual(result["new_probability"], expected_new)
        self.assertTrue(result["updated"])

    def test_missing_response_does_not_change_mastery(self):
        result = bkt.update_mastery_detailed(
            0.60,
            None,
            **PARAMETERS,
        )

        self.assertEqual(result["observed"], None)
        self.assertFalse(result["updated"])
        self.assertAlmostEqual(result["prior"], 0.60)
        self.assertAlmostEqual(result["posterior"], 0.60)
        self.assertAlmostEqual(result["new_probability"], 0.60)

    def test_guessing_correctly_still_updates_probability(self):
        result = bkt.update_mastery_detailed(
            0.05,
            True,
            **PARAMETERS,
        )

        self.assertGreater(result["posterior"], 0.05)
        self.assertGreater(result["new_probability"], result["posterior"])

    def test_slip_despite_high_mastery(self):
        result = bkt.update_mastery_detailed(
            0.95,
            False,
            **PARAMETERS,
        )

        # A slip lowers posterior belief, but the learning transition keeps
        # the next probability from collapsing to zero.
        self.assertLess(result["posterior"], 0.95)
        self.assertGreater(result["new_probability"], result["posterior"])

    def test_multiple_correct_answers_increase_mastery(self):
        probability = 0.20
        probabilities = []

        for _ in range(5):
            probability = bkt.update_mastery(
                probability,
                True,
                **PARAMETERS,
            )
            probabilities.append(probability)

        self.assertEqual(probabilities, sorted(probabilities))
        self.assertGreater(probabilities[-1], 0.95)

    def test_multiple_incorrect_answers_remain_a_gap(self):
        probability = 0.20
        probabilities = []

        for _ in range(10):
            probability = bkt.update_mastery(
                probability,
                False,
                **PARAMETERS,
            )
            probabilities.append(probability)

        # BKT's learning transition means the value can move slightly even
        # after wrong answers, but it must remain in the knowledge-gap band.
        self.assertLess(probabilities[-1], 0.50)

    def test_zero_guess_and_slip_do_not_divide_by_zero(self):
        result = bkt.update_mastery_detailed(
            0.50,
            True,
            p_l0=0.20,
            p_t=0.30,
            p_g=0.0,
            p_s=0.0,
        )

        self.assertAlmostEqual(result["posterior"], 1.0)
        self.assertAlmostEqual(result["new_probability"], 1.0)

    def test_invalid_mastery_is_clamped(self):
        low = bkt.update_mastery_detailed(-3, True, **PARAMETERS)
        high = bkt.update_mastery_detailed(42, True, **PARAMETERS)

        self.assertGreaterEqual(low["new_probability"], 0.0)
        self.assertLessEqual(high["new_probability"], 1.0)

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            bkt.update_mastery_detailed(
                0.2, True, p_l0=-0.1, p_t=0.3, p_g=0.2, p_s=0.1
            )

        with self.assertRaises(ValueError):
            bkt.update_mastery_detailed(
                0.2, True, p_l0=0.2, p_t=0.3, p_g=1.0, p_s=0.1
            )

        with self.assertRaises(ValueError):
            bkt.update_mastery_detailed(
                0.2, True, p_l0=0.2, p_t=0.3, p_g=0.2, p_s=1.0
            )

    def test_invalid_observation_is_rejected(self):
        with self.assertRaises(ValueError):
            bkt.update_mastery_detailed(
                0.2,
                "maybe",
                **PARAMETERS,
            )

    def test_classification_thresholds(self):
        self.assertEqual(
            bkt.classify_mastery(0.80, 0.80, 0.50),
            bkt.MASTERED,
        )
        self.assertEqual(
            bkt.classify_mastery(0.79, 0.80, 0.50),
            bkt.DEVELOPING,
        )
        self.assertEqual(
            bkt.classify_mastery(0.50, 0.80, 0.50),
            bkt.DEVELOPING,
        )
        self.assertEqual(
            bkt.classify_mastery(0.49, 0.80, 0.50),
            bkt.KNOWLEDGE_GAP,
        )

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            bkt.validate_thresholds(0.50, 0.80)

        with self.assertRaises(ValueError):
            bkt.validate_thresholds(1.2, 0.50)

    def test_environment_configuration(self):
        environment = {
            "BKT_P_L0": "0.35",
            "BKT_P_T": "0.25",
            "BKT_P_G": "0.15",
            "BKT_P_S": "0.05",
            "BKT_MASTERED_THRESHOLD": "0.85",
            "BKT_DEVELOPING_THRESHOLD": "0.55",
        }

        with patch.dict(os.environ, environment, clear=False):
            parameters = bkt.get_default_parameters()
            thresholds = bkt.get_thresholds()

        self.assertAlmostEqual(parameters["p_l0"], 0.35)
        self.assertAlmostEqual(parameters["p_t"], 0.25)
        self.assertAlmostEqual(parameters["p_g"], 0.15)
        self.assertAlmostEqual(parameters["p_s"], 0.05)
        self.assertAlmostEqual(thresholds["mastered"], 0.85)
        self.assertAlmostEqual(thresholds["developing"], 0.55)

    def test_recommended_difficulty_uses_application_labels(self):
        self.assertEqual(bkt.recommended_difficulty(0.20), "Beginner")
        self.assertEqual(
            bkt.recommended_difficulty(0.65), "Intermediate"
        )
        self.assertEqual(bkt.recommended_difficulty(0.90), "Advanced")


if __name__ == "__main__":
    unittest.main()
