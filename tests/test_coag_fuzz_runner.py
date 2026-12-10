"""Unit tests for coag_fuzz_runner."""

import unittest

from aramid_bath_align.coag_fuzz_runner import CoagFuzzRunner, build_synthetic_bath_records


class TestCoagFuzzRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CoagFuzzRunner()

    def test_five_way_parity_all_modes_match_exactly(self) -> None:
        parity = self.runner.run_five_way_parity(seed=9715, tolerance=1e-11)
        self.assertTrue(parity.all_matched, msg=str(parity.mode_details))
        self.assertLessEqual(parity.max_weight_diff, 1e-11)
        self.assertLessEqual(parity.max_grad_diff, 1e-11)
        self.assertEqual(len(parity.mode_weights), 5)

    def test_five_way_parity_accepts_custom_shuffled_dataset(self) -> None:
        rows = build_synthetic_bath_records(count=13, seed=77, include_sentinel=True)
        parity = self.runner.run_five_way_parity(records=rows, seed=77, tolerance=1e-11)
        self.assertTrue(parity.all_matched)
        self.assertEqual(parity.sample_count, 13)

    def test_fault_replay_passes_all_adversarial_checks(self) -> None:
        report = self.runner.run_fault_replay(seed=9715)
        self.assertTrue(report.passed, msg=str(report.checks))
        self.assertTrue(all(report.checks.values()))

    def test_linear_bench_reports_bounded_memory_and_linear_scaling(self) -> None:
        bench = self.runner.run_linear_bench(items=300, batch_size=30)
        self.assertEqual(bench.items, 300)
        self.assertEqual(bench.batch_size, 30)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertGreater(bench.scaling_ratio, 0.0)

    def test_synthetic_generator_is_deterministic_with_seed(self) -> None:
        r1 = build_synthetic_bath_records(count=6, seed=123)
        r2 = build_synthetic_bath_records(count=6, seed=123)
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
