import math
import unittest

from task1b.metrics import (
    jensen_shannon_distance,
    period_sort_key,
    spearman_correlation,
)


class MetricsTests(unittest.TestCase):
    def test_identical_distributions_have_zero_distance(self):
        self.assertEqual(jensen_shannon_distance([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_disjoint_distributions_have_unit_distance_in_base_two(self):
        self.assertAlmostEqual(
            jensen_shannon_distance([1.0, 0.0], [0.0, 1.0]), 1.0
        )

    def test_spearman_perfect_positive_and_negative(self):
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [4, 5, 6]), 1.0)
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [6, 5, 4]), -1.0)

    def test_spearman_returns_none_for_constant_values(self):
        self.assertIsNone(spearman_correlation([1, 1, 1], [1, 2, 3]))

    def test_periods_sort_by_first_year(self):
        periods = ["2010-2015", "1880-1883", "1912-1915"]
        self.assertEqual(
            sorted(periods, key=period_sort_key),
            ["1880-1883", "1912-1915", "2010-2015"],
        )


if __name__ == "__main__":
    unittest.main()

