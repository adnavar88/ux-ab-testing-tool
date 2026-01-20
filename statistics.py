"""
Statistical Analysis Module for AB Testing Platform

Provides comprehensive statistical tests for UX research experiments:
- Chi-square tests for categorical outcomes (conversion, completion)
- Independent t-tests for continuous metrics (time, clicks)
- Confidence intervals for all metrics
- Effect size calculations (Cohen's d, Cramér's V)
- Bayesian credible intervals
- Multiple comparison corrections (Bonferroni)

All functions return results with plain-language interpretations.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind, mannwhitneyu
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum


class SignificanceLevel(Enum):
    """Common significance levels for hypothesis testing."""
    NINETY = 0.10
    NINETY_FIVE = 0.05
    NINETY_NINE = 0.01


class ResultStatus(Enum):
    """Possible outcomes of a statistical test."""
    WINNING = "winning"
    LOSING = "losing"
    INCONCLUSIVE = "inconclusive"


@dataclass
class TestResult:
    """
    Standardized container for statistical test results.
    Includes both technical metrics and plain-language interpretation.
    """
    test_name: str
    statistic: float
    p_value: float
    is_significant: bool
    confidence_level: float
    effect_size: Optional[float]
    effect_size_name: Optional[str]
    confidence_interval: Tuple[float, float]
    status: ResultStatus
    interpretation: str
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for easy serialization."""
        return {
            'test_name': self.test_name,
            'statistic': self.statistic,
            'p_value': self.p_value,
            'is_significant': self.is_significant,
            'confidence_level': self.confidence_level,
            'effect_size': self.effect_size,
            'effect_size_name': self.effect_size_name,
            'confidence_interval_lower': self.confidence_interval[0],
            'confidence_interval_upper': self.confidence_interval[1],
            'status': self.status.value,
            'interpretation': self.interpretation,
            'details': self.details
        }


# =============================================================================
# EFFECT SIZE CALCULATIONS
# =============================================================================

def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Calculate Cohen's d effect size for comparing two groups.

    Cohen's d interpretation:
    - Small: 0.2
    - Medium: 0.5
    - Large: 0.8

    Args:
        group1: First group's values
        group2: Second group's values

    Returns:
        Cohen's d value
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    return (np.mean(group1) - np.mean(group2)) / pooled_std


def cramers_v(contingency_table: np.ndarray) -> float:
    """
    Calculate Cramér's V effect size for categorical data.

    Cramér's V interpretation (for df=1):
    - Small: 0.1
    - Medium: 0.3
    - Large: 0.5

    Args:
        contingency_table: 2D array of observed frequencies

    Returns:
        Cramér's V value
    """
    chi2 = chi2_contingency(contingency_table)[0]
    n = contingency_table.sum()
    min_dim = min(contingency_table.shape) - 1

    if min_dim == 0 or n == 0:
        return 0.0

    return np.sqrt(chi2 / (n * min_dim))


def interpret_cohens_d(d: float) -> str:
    """Provide plain-language interpretation of Cohen's d."""
    abs_d = abs(d)
    direction = "higher" if d > 0 else "lower"

    if abs_d < 0.2:
        return f"Very small difference ({direction})"
    elif abs_d < 0.5:
        return f"Small difference ({direction})"
    elif abs_d < 0.8:
        return f"Medium difference ({direction})"
    else:
        return f"Large difference ({direction})"


def interpret_cramers_v(v: float) -> str:
    """Provide plain-language interpretation of Cramér's V."""
    if v < 0.1:
        return "Very weak association"
    elif v < 0.3:
        return "Weak association"
    elif v < 0.5:
        return "Moderate association"
    else:
        return "Strong association"


# =============================================================================
# CONFIDENCE INTERVALS
# =============================================================================

def proportion_confidence_interval(
    successes: int,
    n: int,
    confidence_level: float = 0.95
) -> Tuple[float, float]:
    """
    Calculate confidence interval for a proportion using Wilson score method.
    More accurate than normal approximation, especially for small samples.

    Args:
        successes: Number of successes (conversions, completions, etc.)
        n: Total sample size
        confidence_level: Desired confidence level (0.90, 0.95, 0.99)

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if n == 0:
        return (0.0, 0.0)

    p = successes / n
    z = stats.norm.ppf(1 - (1 - confidence_level) / 2)

    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denominator

    return (max(0, center - margin), min(1, center + margin))


def mean_confidence_interval(
    data: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[float, float]:
    """
    Calculate confidence interval for a mean using t-distribution.

    Args:
        data: Array of values
        confidence_level: Desired confidence level

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if len(data) < 2:
        return (np.nan, np.nan)

    n = len(data)
    mean = np.mean(data)
    se = stats.sem(data)
    h = se * stats.t.ppf((1 + confidence_level) / 2, n - 1)

    return (mean - h, mean + h)


def difference_confidence_interval(
    group1: np.ndarray,
    group2: np.ndarray,
    confidence_level: float = 0.95
) -> Tuple[float, float]:
    """
    Calculate confidence interval for the difference between two means.

    Args:
        group1: First group's values (treatment)
        group2: Second group's values (control)
        confidence_level: Desired confidence level

    Returns:
        Tuple of (lower_bound, upper_bound) for the difference
    """
    n1, n2 = len(group1), len(group2)

    if n1 < 2 or n2 < 2:
        return (np.nan, np.nan)

    mean_diff = np.mean(group1) - np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)

    # Standard error of the difference
    se_diff = np.sqrt(var1 / n1 + var2 / n2)

    # Welch's degrees of freedom
    df = (var1 / n1 + var2 / n2)**2 / (
        (var1 / n1)**2 / (n1 - 1) + (var2 / n2)**2 / (n2 - 1)
    )

    t_crit = stats.t.ppf((1 + confidence_level) / 2, df)
    margin = t_crit * se_diff

    return (mean_diff - margin, mean_diff + margin)


# =============================================================================
# CATEGORICAL TESTS (Chi-square)
# =============================================================================

def chi_square_test(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
    confidence_level: float = 0.95,
    metric_name: str = "conversion"
) -> TestResult:
    """
    Perform chi-square test for comparing two proportions.
    Used for conversion rates, task completion rates, etc.

    Args:
        successes_a: Successes in variant A (treatment)
        total_a: Total in variant A
        successes_b: Successes in variant B (control)
        total_b: Total in variant B
        confidence_level: Desired confidence level
        metric_name: Name of the metric being tested

    Returns:
        TestResult with all statistical details and interpretation
    """
    alpha = 1 - confidence_level

    # Handle edge cases
    if total_a == 0 or total_b == 0:
        return TestResult(
            test_name="Chi-square test",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            confidence_level=confidence_level,
            effect_size=0.0,
            effect_size_name="Cramér's V",
            confidence_interval=(0.0, 0.0),
            status=ResultStatus.INCONCLUSIVE,
            interpretation="Not enough data to perform analysis.",
            details={'error': 'Insufficient sample size'}
        )

    # Calculate rates
    rate_a = successes_a / total_a
    rate_b = successes_b / total_b
    rate_diff = rate_a - rate_b
    relative_change = (rate_diff / rate_b * 100) if rate_b > 0 else 0

    # Build contingency table
    failures_a = total_a - successes_a
    failures_b = total_b - successes_b
    contingency = np.array([
        [successes_a, failures_a],
        [successes_b, failures_b]
    ])

    # Perform chi-square test
    try:
        chi2, p_value, dof, expected = chi2_contingency(contingency)
    except ValueError:
        # Handle cases with zero cells
        chi2, p_value = 0.0, 1.0

    # Calculate effect size
    effect_size = cramers_v(contingency)

    # Calculate confidence interval for the difference in proportions
    se_diff = np.sqrt(
        rate_a * (1 - rate_a) / total_a +
        rate_b * (1 - rate_b) / total_b
    )
    z = stats.norm.ppf(1 - alpha / 2)
    ci_lower = rate_diff - z * se_diff
    ci_upper = rate_diff + z * se_diff

    # Determine significance and status
    is_significant = p_value < alpha

    if is_significant:
        status = ResultStatus.WINNING if rate_a > rate_b else ResultStatus.LOSING
    else:
        status = ResultStatus.INCONCLUSIVE

    # Generate interpretation
    interpretation = _generate_proportion_interpretation(
        rate_a, rate_b, rate_diff, relative_change,
        p_value, is_significant, confidence_level, metric_name, status
    )

    return TestResult(
        test_name="Chi-square test",
        statistic=chi2,
        p_value=p_value,
        is_significant=is_significant,
        confidence_level=confidence_level,
        effect_size=effect_size,
        effect_size_name="Cramér's V",
        confidence_interval=(ci_lower, ci_upper),
        status=status,
        interpretation=interpretation,
        details={
            'rate_a': rate_a,
            'rate_b': rate_b,
            'rate_difference': rate_diff,
            'relative_change_percent': relative_change,
            'successes_a': successes_a,
            'successes_b': successes_b,
            'total_a': total_a,
            'total_b': total_b,
            'effect_size_interpretation': interpret_cramers_v(effect_size)
        }
    )


def _generate_proportion_interpretation(
    rate_a: float,
    rate_b: float,
    rate_diff: float,
    relative_change: float,
    p_value: float,
    is_significant: bool,
    confidence_level: float,
    metric_name: str,
    status: ResultStatus
) -> str:
    """Generate plain-language interpretation for proportion test."""
    conf_pct = int(confidence_level * 100)
    direction = "higher" if rate_a > rate_b else "lower"

    if is_significant:
        return (
            f"The variant has a {metric_name} rate of {rate_a:.1%} compared to "
            f"{rate_b:.1%} for the control ({abs(relative_change):.1f}% {direction}). "
            f"This difference is statistically significant at the {conf_pct}% confidence level "
            f"(p = {p_value:.4f}). "
            f"We can be {conf_pct}% confident this is a real difference, not due to chance."
        )
    else:
        return (
            f"The variant has a {metric_name} rate of {rate_a:.1%} compared to "
            f"{rate_b:.1%} for the control ({abs(relative_change):.1f}% {direction}). "
            f"However, this difference is NOT statistically significant (p = {p_value:.4f}). "
            f"The observed difference could be due to random chance. "
            f"Consider collecting more data or the difference may be too small to detect reliably."
        )


# =============================================================================
# CONTINUOUS TESTS (t-test)
# =============================================================================

def independent_t_test(
    group_a: np.ndarray,
    group_b: np.ndarray,
    confidence_level: float = 0.95,
    metric_name: str = "metric",
    higher_is_better: bool = True
) -> TestResult:
    """
    Perform independent samples t-test for comparing two means.
    Used for time on task, number of clicks, etc.

    Args:
        group_a: Values for variant A (treatment)
        group_b: Values for variant B (control)
        confidence_level: Desired confidence level
        metric_name: Name of the metric being tested
        higher_is_better: Whether higher values are desirable

    Returns:
        TestResult with all statistical details and interpretation
    """
    alpha = 1 - confidence_level

    # Remove NaN values
    group_a = np.array(group_a)
    group_b = np.array(group_b)
    group_a = group_a[~np.isnan(group_a)]
    group_b = group_b[~np.isnan(group_b)]

    n_a, n_b = len(group_a), len(group_b)

    # Handle edge cases
    if n_a < 2 or n_b < 2:
        return TestResult(
            test_name="Independent t-test",
            statistic=0.0,
            p_value=1.0,
            is_significant=False,
            confidence_level=confidence_level,
            effect_size=0.0,
            effect_size_name="Cohen's d",
            confidence_interval=(np.nan, np.nan),
            status=ResultStatus.INCONCLUSIVE,
            interpretation="Not enough data to perform analysis. Need at least 2 samples per group.",
            details={'error': 'Insufficient sample size'}
        )

    # Calculate statistics
    mean_a, mean_b = np.mean(group_a), np.mean(group_b)
    std_a, std_b = np.std(group_a, ddof=1), np.std(group_b, ddof=1)
    mean_diff = mean_a - mean_b

    # Perform Welch's t-test (doesn't assume equal variances)
    t_stat, p_value = ttest_ind(group_a, group_b, equal_var=False)

    # Calculate effect size
    effect_size = cohens_d(group_a, group_b)

    # Calculate confidence interval for the difference
    ci_lower, ci_upper = difference_confidence_interval(group_a, group_b, confidence_level)

    # Determine significance and status
    is_significant = p_value < alpha

    if is_significant:
        if higher_is_better:
            status = ResultStatus.WINNING if mean_a > mean_b else ResultStatus.LOSING
        else:
            status = ResultStatus.WINNING if mean_a < mean_b else ResultStatus.LOSING
    else:
        status = ResultStatus.INCONCLUSIVE

    # Generate interpretation
    interpretation = _generate_mean_interpretation(
        mean_a, mean_b, mean_diff, std_a, std_b, n_a, n_b,
        p_value, is_significant, confidence_level, metric_name,
        effect_size, higher_is_better, status
    )

    return TestResult(
        test_name="Independent t-test",
        statistic=t_stat,
        p_value=p_value,
        is_significant=is_significant,
        confidence_level=confidence_level,
        effect_size=effect_size,
        effect_size_name="Cohen's d",
        confidence_interval=(ci_lower, ci_upper),
        status=status,
        interpretation=interpretation,
        details={
            'mean_a': mean_a,
            'mean_b': mean_b,
            'std_a': std_a,
            'std_b': std_b,
            'n_a': n_a,
            'n_b': n_b,
            'mean_difference': mean_diff,
            'percent_difference': (mean_diff / mean_b * 100) if mean_b != 0 else 0,
            'effect_size_interpretation': interpret_cohens_d(effect_size)
        }
    )


def _generate_mean_interpretation(
    mean_a: float,
    mean_b: float,
    mean_diff: float,
    std_a: float,
    std_b: float,
    n_a: int,
    n_b: int,
    p_value: float,
    is_significant: bool,
    confidence_level: float,
    metric_name: str,
    effect_size: float,
    higher_is_better: bool,
    status: ResultStatus
) -> str:
    """Generate plain-language interpretation for t-test."""
    conf_pct = int(confidence_level * 100)
    direction = "higher" if mean_a > mean_b else "lower"
    pct_diff = abs(mean_diff / mean_b * 100) if mean_b != 0 else 0
    effect_interp = interpret_cohens_d(effect_size)

    if is_significant:
        quality = "better" if status == ResultStatus.WINNING else "worse"
        return (
            f"The variant shows an average {metric_name} of {mean_a:.2f} compared to "
            f"{mean_b:.2f} for the control ({pct_diff:.1f}% {direction}). "
            f"This difference is statistically significant (p = {p_value:.4f}). "
            f"The effect size is {abs(effect_size):.2f} ({effect_interp.lower()}). "
            f"The variant performs {quality} than the control."
        )
    else:
        return (
            f"The variant shows an average {metric_name} of {mean_a:.2f} compared to "
            f"{mean_b:.2f} for the control ({pct_diff:.1f}% {direction}). "
            f"This difference is NOT statistically significant (p = {p_value:.4f}). "
            f"We cannot confidently say there's a real difference between the variants."
        )


# =============================================================================
# BAYESIAN ANALYSIS
# =============================================================================

def bayesian_proportion_test(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    credible_level: float = 0.95,
    n_samples: int = 100000
) -> Dict[str, Any]:
    """
    Bayesian analysis for comparing two proportions using Beta-Binomial model.

    This provides an alternative to frequentist chi-square test, giving
    probability statements that are often more intuitive.

    Args:
        successes_a: Successes in variant A
        total_a: Total in variant A
        successes_b: Successes in variant B
        total_b: Total in variant B
        prior_alpha: Beta prior alpha parameter (1 for uniform prior)
        prior_beta: Beta prior beta parameter (1 for uniform prior)
        credible_level: Desired credible interval level
        n_samples: Number of Monte Carlo samples

    Returns:
        Dictionary with Bayesian analysis results
    """
    # Posterior parameters
    post_alpha_a = prior_alpha + successes_a
    post_beta_a = prior_beta + total_a - successes_a
    post_alpha_b = prior_alpha + successes_b
    post_beta_b = prior_beta + total_b - successes_b

    # Sample from posterior distributions
    samples_a = np.random.beta(post_alpha_a, post_beta_a, n_samples)
    samples_b = np.random.beta(post_alpha_b, post_beta_b, n_samples)

    # Calculate probability that A > B
    prob_a_better = np.mean(samples_a > samples_b)

    # Calculate difference distribution
    diff_samples = samples_a - samples_b

    # Credible intervals
    alpha_ci = (1 - credible_level) / 2
    ci_a = np.percentile(samples_a, [alpha_ci * 100, (1 - alpha_ci) * 100])
    ci_b = np.percentile(samples_b, [alpha_ci * 100, (1 - alpha_ci) * 100])
    ci_diff = np.percentile(diff_samples, [alpha_ci * 100, (1 - alpha_ci) * 100])

    # Expected values
    expected_a = post_alpha_a / (post_alpha_a + post_beta_a)
    expected_b = post_alpha_b / (post_alpha_b + post_beta_b)

    # Risk of choosing wrong variant
    risk_a = np.mean(np.maximum(0, samples_b - samples_a))  # Expected loss if choose A
    risk_b = np.mean(np.maximum(0, samples_a - samples_b))  # Expected loss if choose B

    # Generate interpretation
    if prob_a_better > 0.95:
        recommendation = "Strong evidence that Variant A is better"
        status = "winning"
    elif prob_a_better > 0.75:
        recommendation = "Moderate evidence that Variant A may be better"
        status = "likely_winning"
    elif prob_a_better < 0.05:
        recommendation = "Strong evidence that Control (B) is better"
        status = "losing"
    elif prob_a_better < 0.25:
        recommendation = "Moderate evidence that Control (B) may be better"
        status = "likely_losing"
    else:
        recommendation = "No clear winner - results are inconclusive"
        status = "inconclusive"

    return {
        'probability_a_better': prob_a_better,
        'probability_b_better': 1 - prob_a_better,
        'expected_rate_a': expected_a,
        'expected_rate_b': expected_b,
        'credible_interval_a': tuple(ci_a),
        'credible_interval_b': tuple(ci_b),
        'credible_interval_difference': tuple(ci_diff),
        'expected_difference': np.mean(diff_samples),
        'risk_choosing_a': risk_a,
        'risk_choosing_b': risk_b,
        'recommendation': recommendation,
        'status': status,
        'interpretation': (
            f"There is a {prob_a_better:.1%} probability that the variant performs "
            f"better than the control. {recommendation}. "
            f"If we choose the variant and it's actually worse, we'd lose on average "
            f"{risk_a:.2%} in conversion rate."
        )
    }


def bayesian_mean_comparison(
    group_a: np.ndarray,
    group_b: np.ndarray,
    credible_level: float = 0.95,
    n_samples: int = 100000
) -> Dict[str, Any]:
    """
    Bayesian comparison of two means using Normal-Inverse-Gamma model.
    Simplified implementation using Normal approximation for large samples.

    Args:
        group_a: Values for variant A
        group_b: Values for variant B
        credible_level: Desired credible interval level
        n_samples: Number of Monte Carlo samples

    Returns:
        Dictionary with Bayesian analysis results
    """
    group_a = np.array(group_a)[~np.isnan(group_a)]
    group_b = np.array(group_b)[~np.isnan(group_b)]

    n_a, n_b = len(group_a), len(group_b)

    if n_a < 2 or n_b < 2:
        return {
            'error': 'Insufficient sample size for Bayesian analysis',
            'probability_a_better': 0.5,
            'status': 'inconclusive'
        }

    mean_a, mean_b = np.mean(group_a), np.mean(group_b)
    std_a, std_b = np.std(group_a, ddof=1), np.std(group_b, ddof=1)

    # Sample from posterior (using t-distribution approximation)
    samples_a = stats.t.rvs(n_a - 1, loc=mean_a, scale=std_a / np.sqrt(n_a), size=n_samples)
    samples_b = stats.t.rvs(n_b - 1, loc=mean_b, scale=std_b / np.sqrt(n_b), size=n_samples)

    # Calculate probability that A > B
    prob_a_better = np.mean(samples_a > samples_b)

    # Difference distribution
    diff_samples = samples_a - samples_b

    # Credible intervals
    alpha_ci = (1 - credible_level) / 2
    ci_a = np.percentile(samples_a, [alpha_ci * 100, (1 - alpha_ci) * 100])
    ci_b = np.percentile(samples_b, [alpha_ci * 100, (1 - alpha_ci) * 100])
    ci_diff = np.percentile(diff_samples, [alpha_ci * 100, (1 - alpha_ci) * 100])

    return {
        'probability_a_better': prob_a_better,
        'probability_b_better': 1 - prob_a_better,
        'expected_mean_a': mean_a,
        'expected_mean_b': mean_b,
        'credible_interval_a': tuple(ci_a),
        'credible_interval_b': tuple(ci_b),
        'credible_interval_difference': tuple(ci_diff),
        'expected_difference': np.mean(diff_samples),
        'status': 'winning' if prob_a_better > 0.95 else ('losing' if prob_a_better < 0.05 else 'inconclusive')
    }


# =============================================================================
# MULTIPLE COMPARISON CORRECTIONS
# =============================================================================

def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> Dict[str, Any]:
    """
    Apply Bonferroni correction for multiple comparisons.

    When testing multiple hypotheses, the chance of false positives increases.
    Bonferroni correction adjusts the significance threshold.

    Args:
        p_values: List of p-values from multiple tests
        alpha: Original significance level

    Returns:
        Dictionary with corrected significance results
    """
    n_tests = len(p_values)
    corrected_alpha = alpha / n_tests

    results = []
    for i, p in enumerate(p_values):
        results.append({
            'test_index': i,
            'original_p_value': p,
            'significant_before_correction': p < alpha,
            'significant_after_correction': p < corrected_alpha
        })

    return {
        'original_alpha': alpha,
        'corrected_alpha': corrected_alpha,
        'n_tests': n_tests,
        'results': results,
        'interpretation': (
            f"With {n_tests} comparisons, the significance threshold is adjusted from "
            f"{alpha:.3f} to {corrected_alpha:.4f} to control for multiple testing. "
            f"This makes it harder to claim significance, reducing false positive risk."
        )
    }


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> Dict[str, Any]:
    """
    Apply Holm-Bonferroni step-down correction (more powerful than Bonferroni).

    Args:
        p_values: List of p-values from multiple tests
        alpha: Original significance level

    Returns:
        Dictionary with corrected significance results
    """
    n_tests = len(p_values)

    # Sort p-values with their indices
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    significant = np.zeros(n_tests, dtype=bool)

    for i, (idx, p) in enumerate(zip(sorted_indices, sorted_p)):
        adjusted_alpha = alpha / (n_tests - i)
        if p < adjusted_alpha:
            significant[idx] = True
        else:
            break

    results = []
    for i, p in enumerate(p_values):
        results.append({
            'test_index': i,
            'original_p_value': p,
            'significant_before_correction': p < alpha,
            'significant_after_correction': significant[i]
        })

    return {
        'original_alpha': alpha,
        'method': 'Holm-Bonferroni',
        'n_tests': n_tests,
        'results': results,
        'interpretation': (
            f"Holm-Bonferroni correction applied to {n_tests} tests. "
            f"This method is more powerful than standard Bonferroni while still "
            f"controlling the family-wise error rate."
        )
    }


# =============================================================================
# COMPREHENSIVE ANALYSIS
# =============================================================================

def analyze_experiment(
    df: pd.DataFrame,
    control_name: str,
    treatment_name: str,
    confidence_level: float = 0.95
) -> Dict[str, Any]:
    """
    Perform comprehensive statistical analysis comparing two variants.

    Args:
        df: DataFrame with session data
        control_name: Name of the control variant
        treatment_name: Name of the treatment variant
        confidence_level: Desired confidence level

    Returns:
        Dictionary with all analysis results
    """
    control = df[df['variant_name'] == control_name]
    treatment = df[df['variant_name'] == treatment_name]

    results = {
        'sample_sizes': {
            'control': len(control),
            'treatment': len(treatment)
        },
        'tests': {}
    }

    # Conversion rate (if data exists)
    if 'converted' in df.columns:
        conv_control = control['converted'].sum()
        conv_treatment = treatment['converted'].sum()

        results['tests']['conversion_rate'] = chi_square_test(
            conv_treatment, len(treatment),
            conv_control, len(control),
            confidence_level,
            "conversion"
        ).to_dict()

        results['tests']['conversion_rate_bayesian'] = bayesian_proportion_test(
            conv_treatment, len(treatment),
            conv_control, len(control),
            credible_level=confidence_level
        )

    # Task completion (if data exists)
    if 'task_completed' in df.columns:
        comp_control = control['task_completed'].sum()
        comp_treatment = treatment['task_completed'].sum()

        results['tests']['completion_rate'] = chi_square_test(
            comp_treatment, len(treatment),
            comp_control, len(control),
            confidence_level,
            "task completion"
        ).to_dict()

    # Time on task (if data exists)
    if 'time_on_task' in df.columns:
        time_control = control['time_on_task'].dropna().values
        time_treatment = treatment['time_on_task'].dropna().values

        if len(time_control) > 1 and len(time_treatment) > 1:
            results['tests']['time_on_task'] = independent_t_test(
                time_treatment, time_control,
                confidence_level,
                "time on task",
                higher_is_better=False  # Lower time is better
            ).to_dict()

    # Number of clicks (if data exists)
    if 'number_of_clicks' in df.columns:
        clicks_control = control['number_of_clicks'].dropna().values
        clicks_treatment = treatment['number_of_clicks'].dropna().values

        if len(clicks_control) > 1 and len(clicks_treatment) > 1:
            results['tests']['clicks'] = independent_t_test(
                clicks_treatment, clicks_control,
                confidence_level,
                "clicks",
                higher_is_better=False  # Fewer clicks is better
            ).to_dict()

    # Error count (if data exists)
    if 'error_count' in df.columns:
        errors_control = control['error_count'].dropna().values
        errors_treatment = treatment['error_count'].dropna().values

        if len(errors_control) > 1 and len(errors_treatment) > 1:
            results['tests']['error_count'] = independent_t_test(
                errors_treatment, errors_control,
                confidence_level,
                "errors",
                higher_is_better=False  # Fewer errors is better
            ).to_dict()

    # SUS score (if data exists)
    if 'sus_score' in df.columns:
        sus_control = control['sus_score'].dropna().values
        sus_treatment = treatment['sus_score'].dropna().values

        if len(sus_control) > 1 and len(sus_treatment) > 1:
            results['tests']['sus_score'] = independent_t_test(
                sus_treatment, sus_control,
                confidence_level,
                "SUS score",
                higher_is_better=True  # Higher SUS is better
            ).to_dict()

    # Satisfaction rating (if data exists)
    if 'satisfaction_rating' in df.columns:
        sat_control = control['satisfaction_rating'].dropna().values
        sat_treatment = treatment['satisfaction_rating'].dropna().values

        if len(sat_control) > 1 and len(sat_treatment) > 1:
            results['tests']['satisfaction'] = independent_t_test(
                sat_treatment, sat_control,
                confidence_level,
                "satisfaction",
                higher_is_better=True
            ).to_dict()

    return results


def get_recommendation(analysis_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate overall recommendation based on analysis results.

    Args:
        analysis_results: Results from analyze_experiment()

    Returns:
        Dictionary with recommendation and confidence
    """
    tests = analysis_results.get('tests', {})

    winning_count = 0
    losing_count = 0
    significant_tests = 0

    for test_name, result in tests.items():
        if isinstance(result, dict) and 'status' in result:
            status = result['status']
            if status == 'winning':
                winning_count += 1
                significant_tests += 1
            elif status == 'losing':
                losing_count += 1
                significant_tests += 1

    if significant_tests == 0:
        return {
            'recommendation': 'inconclusive',
            'confidence': 'low',
            'summary': (
                "No statistically significant differences were found. "
                "Consider collecting more data or the variants may perform similarly."
            )
        }

    if winning_count > losing_count and losing_count == 0:
        return {
            'recommendation': 'implement_variant',
            'confidence': 'high' if winning_count >= 2 else 'medium',
            'summary': (
                f"The variant shows improvement in {winning_count} metric(s). "
                f"Recommend implementing the variant."
            )
        }

    if losing_count > winning_count and winning_count == 0:
        return {
            'recommendation': 'keep_control',
            'confidence': 'high' if losing_count >= 2 else 'medium',
            'summary': (
                f"The control performs better in {losing_count} metric(s). "
                f"Recommend keeping the current design."
            )
        }

    return {
        'recommendation': 'mixed_results',
        'confidence': 'medium',
        'summary': (
            f"Mixed results: variant wins in {winning_count} metric(s), "
            f"control wins in {losing_count}. Further investigation recommended."
        )
    }
