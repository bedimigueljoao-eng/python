"""Testes unitários em Python puro (stdlib unittest, zero dependências externas)."""

import tempfile
import unittest
from pathlib import Path

from bacbo_motor import (
    NO_SUGGESTION,
    SCREENSHOT_BAC_BO_SAMPLE,
    StandalonePredictionService,
    analyze_historical_frequency,
    analyze_markov_models,
    analyze_moving_frequency,
    analyze_patterns,
    analyze_sequences,
    analyze_statistical_tests,
    build_causal_features,
    build_supervised_dataset,
    run_ml_strategies,
    run_walk_forward_backtest,
)


class TestPurePythonMotor(unittest.TestCase):
    def test_causal_features_no_leakage(self):
        seq = SCREENSHOT_BAC_BO_SAMPLE[:50]
        X1, _ = build_supervised_dataset(seq, min_prefix=5)
        seq_mod = list(seq[:30]) + ["T"] * 20
        X2, _ = build_supervised_dataset(seq_mod, min_prefix=5)
        self.assertEqual(X1[24], X2[24])
        self.assertEqual(build_causal_features(seq[:30]), build_causal_features(seq_mod[:30]))

    def test_all_strategies_pure_python(self):
        seq = SCREENSHOT_BAC_BO_SAMPLE[:90]
        res = [
            analyze_historical_frequency(seq),
            analyze_moving_frequency(seq),
            analyze_sequences(seq),
            analyze_markov_models(seq),
            analyze_patterns(seq),
            analyze_statistical_tests(seq),
        ] + run_ml_strategies(seq, skip_oos=False)

        self.assertEqual(len(res), 11)
        for r in res:
            self.assertAlmostEqual(sum(r.probabilities.values()), 1.0, places=3)
            self.assertIn(r.prediction, ("P", "B", "T", NO_SUGGESTION))

    def test_service_immutability_and_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = StandalonePredictionService(db_path=str(Path(tmp) / "test.db"))
            svc.ingest_bulk(SCREENSHOT_BAC_BO_SAMPLE[:30])
            d1 = svc.get_dashboard()
            self.assertEqual(d1["total_rounds"], 30)
            self.assertEqual(d1["next_position"], 31)
            self.assertGreater(len(d1["visual_bar"]), 0)

            d2 = svc.correct_round(20, "T", "Correção de teste")
            self.assertEqual(len(d2["revisions"]), 1)

    def test_walk_forward_backtest(self):
        bt = run_walk_forward_backtest(SCREENSHOT_BAC_BO_SAMPLE[:65], warmup=20, max_steps=25)
        self.assertTrue(bt["ok"])
        self.assertEqual(bt["steps_evaluated"], 25)
        self.assertGreaterEqual(len(bt["strategies"]), 8)


if __name__ == "__main__":
    unittest.main()
