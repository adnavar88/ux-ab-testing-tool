"""
Test suite for the statistics module.

Run with: pytest tests/test_statistics.py -v
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statistics import (
    chi_square_test,
    independent_t_test,
    cohens_d,
    cramers_v,
    proportion_confidence_interval,
    mean_confidence_interval,
    bayesian_proportion_test,
    bonferroni_correction,
    ResultStatus
)
from sample_size import (
    sample_size_proportion,
    sample_size_mean,
    calculate_power_proportion
)


class TestChiSquareTest:
    """Tests for chi-square test function."""

    def test_significant_difference(self):
        """Test detection of significant difference in conversion rates."""
        # 150/500 = 30% vs 100/500 = 20%
        result = chi_square_test(150, 500, 100, 500, 0.95, "conversion")

        assert result.is_significant is True
        assert result.p_value < 0.05
        assert result.status == ResultStatus.WINNING
        assert "statistically significant" in result.interpretation.lower()

    def test_no_significant_difference(self):
        """Test when there's no significant difference."""
        # 52/500 = 10.4% vs 50/500 = 10%
        result = chi_square_test(52, 500, 50, 500, 0.95, "conversion")

        assert result.is_significant is False
        assert result.p_value > 0.05
        assert result.status == ResultStatus.INCONCLUSIVE

    def test_lower_conversion(self):
        """Test when treatment has lower conversion."""
        # 80/500 = 16% vs 120/500 = 24%
        result = chi_square_test(80, 500, 120, 500, 0.95, "conversion")

        assert result.is_significant is True
        assert result.status == ResultStatus.LOSING

    def test_empty_data(self):
        """Test handling of empty data."""
        result = chi_square_test(0, 0, 0, 0, 0.95, "conversion")

        assert result.is_significant is False
        assert result.status == ResultStatus.INCONCLUSIVE


class TestIndependentTTest:
    """Tests for independent t-test function."""

    def test_significant_difference(self):
        """Test detection of significant difference in means."""
        np.random.seed(42)
        group_a = np.random.normal(50, 10, 100)  # Mean ~50
        group_b = np.random.normal(60, 10, 100)  # Mean ~60

        result = independent_t_test(group_a, group_b, 0.95, "time", higher_is_better=False)

        assert result.is_significant is True
        assert result.p_value < 0.05

    def test_no_significant_difference(self):
        """Test when means are similar."""
        np.random.seed(42)
        group_a = np.random.normal(50, 10, 50)
        group_b = np.random.normal(51, 10, 50)

        result = independent_t_test(group_a, group_b, 0.95, "time", higher_is_better=False)

        assert result.is_significant is False
        assert result.status == ResultStatus.INCONCLUSIVE

    def test_small_sample(self):
        """Test handling of small samples."""
        group_a = np.array([1.0])
        group_b = np.array([2.0])

        result = independent_t_test(group_a, group_b, 0.95, "time")

        assert result.status == ResultStatus.INCONCLUSIVE
        assert "not enough data" in result.interpretation.lower()


class TestEffectSizes:
    """Tests for effect size calculations."""

    def test_cohens_d_large_effect(self):
        """Test Cohen's d for large effect."""
        group1 = np.array([10, 11, 12, 13, 14])
        group2 = np.array([5, 6, 7, 8, 9])

        d = cohens_d(group1, group2)

        assert d > 0.8  # Large effect

    def test_cohens_d_small_effect(self):
        """Test Cohen's d for small effect."""
        group1 = np.array([10.2, 10.3, 10.1, 10.4, 10.2])
        group2 = np.array([10.0, 10.1, 9.9, 10.2, 10.0])

        d = cohens_d(group1, group2)

        assert d < 0.5  # Small to medium effect

    def test_cramers_v(self):
        """Test Cramér's V calculation."""
        # Strong association
        contingency = np.array([[90, 10], [10, 90]])
        v = cramers_v(contingency)

        assert v > 0.5  # Strong association


class TestConfidenceIntervals:
    """Tests for confidence interval calculations."""

    def test_proportion_ci(self):
        """Test proportion confidence interval."""
        ci = proportion_confidence_interval(50, 100, 0.95)

        assert ci[0] < 0.5 < ci[1]  # 50% should be in interval
        assert ci[0] > 0
        assert ci[1] < 1

    def test_proportion_ci_edge_cases(self):
        """Test CI with edge cases."""
        # Zero successes
        ci_zero = proportion_confidence_interval(0, 100, 0.95)
        assert ci_zero[0] == 0

        # All successes
        ci_all = proportion_confidence_interval(100, 100, 0.95)
        assert ci_all[1] == 1

    def test_mean_ci(self):
        """Test mean confidence interval."""
        data = np.array([10, 12, 11, 13, 9, 11, 10, 12])
        ci = mean_confidence_interval(data, 0.95)

        mean = np.mean(data)
        assert ci[0] < mean < ci[1]


class TestBayesianAnalysis:
    """Tests for Bayesian analysis functions."""

    def test_bayesian_clear_winner(self):
        """Test Bayesian analysis with clear winner."""
        result = bayesian_proportion_test(
            successes_a=150, total_a=500,
            successes_b=100, total_b=500
        )

        assert result['probability_a_better'] > 0.95
        assert 'winning' in result['status']

    def test_bayesian_inconclusive(self):
        """Test Bayesian analysis with similar rates."""
        result = bayesian_proportion_test(
            successes_a=51, total_a=500,
            successes_b=50, total_b=500
        )

        assert 0.3 < result['probability_a_better'] < 0.7
        assert result['status'] == 'inconclusive'


class TestSampleSize:
    """Tests for sample size calculations."""

    def test_sample_size_proportion(self):
        """Test sample size calculation for proportions."""
        result = sample_size_proportion(
            baseline_rate=0.10,
            minimum_detectable_effect=0.20,
            confidence_level=0.95,
            power=0.80
        )

        assert result.sample_size_per_variant > 0
        assert result.total_sample_size == result.sample_size_per_variant * 2
        assert result.power == 0.80

    def test_sample_size_smaller_effect_needs_more(self):
        """Test that smaller effects require larger samples."""
        result_large = sample_size_proportion(0.10, 0.30, 0.95, 0.80)
        result_small = sample_size_proportion(0.10, 0.10, 0.95, 0.80)

        assert result_small.sample_size_per_variant > result_large.sample_size_per_variant

    def test_power_calculation(self):
        """Test power calculation."""
        result = calculate_power_proportion(
            sample_size_per_group=500,
            baseline_rate=0.10,
            treatment_rate=0.12,
            confidence_level=0.95
        )

        assert 0 < result['power'] < 1


class TestMultipleComparisons:
    """Tests for multiple comparison corrections."""

    def test_bonferroni(self):
        """Test Bonferroni correction."""
        p_values = [0.01, 0.03, 0.04]
        result = bonferroni_correction(p_values, alpha=0.05)

        # Corrected alpha should be 0.05/3 ≈ 0.0167
        assert result['corrected_alpha'] == pytest.approx(0.05 / 3)

        # Only first p-value should remain significant
        assert result['results'][0]['significant_after_correction'] is True
        assert result['results'][1]['significant_after_correction'] is False
        assert result['results'][2]['significant_after_correction'] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
