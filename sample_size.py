"""
Sample Size Calculator Module for AB Testing Platform

Provides power analysis and sample size calculations for:
- Proportion tests (conversion rates)
- Mean comparisons (time, clicks, ratings)
- Sequential testing boundaries

Helps UX researchers plan experiments with adequate statistical power.
"""

import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class SampleSizeResult:
    """Container for sample size calculation results."""
    sample_size_per_variant: int
    total_sample_size: int
    power: float
    effect_size: float
    confidence_level: float
    details: Dict[str, Any]
    interpretation: str


# =============================================================================
# SAMPLE SIZE FOR PROPORTIONS
# =============================================================================

def sample_size_proportion(
    baseline_rate: float,
    minimum_detectable_effect: float,
    confidence_level: float = 0.95,
    power: float = 0.80,
    alternative: str = 'two-sided'
) -> SampleSizeResult:
    """
    Calculate required sample size for comparing two proportions.
    Used for conversion rate, task completion rate experiments.

    Args:
        baseline_rate: Expected rate in control group (e.g., 0.10 for 10%)
        minimum_detectable_effect: Smallest effect worth detecting (relative, e.g., 0.20 for 20% lift)
        confidence_level: Desired confidence level (0.90, 0.95, 0.99)
        power: Statistical power (typically 0.80)
        alternative: 'two-sided' or 'one-sided'

    Returns:
        SampleSizeResult with sample size and interpretation
    """
    alpha = 1 - confidence_level

    # Calculate expected treatment rate
    treatment_rate = baseline_rate * (1 + minimum_detectable_effect)

    # Ensure valid rates
    treatment_rate = min(max(treatment_rate, 0.001), 0.999)
    baseline_rate = min(max(baseline_rate, 0.001), 0.999)

    # Z-scores
    if alternative == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)

    z_beta = stats.norm.ppf(power)

    # Pooled proportion
    p_pooled = (baseline_rate + treatment_rate) / 2

    # Sample size formula for two proportions
    numerator = (
        z_alpha * np.sqrt(2 * p_pooled * (1 - p_pooled)) +
        z_beta * np.sqrt(baseline_rate * (1 - baseline_rate) +
                         treatment_rate * (1 - treatment_rate))
    ) ** 2
    denominator = (treatment_rate - baseline_rate) ** 2

    n_per_group = int(np.ceil(numerator / denominator))

    # Calculate effect size (Cohen's h for proportions)
    h = 2 * (np.arcsin(np.sqrt(treatment_rate)) - np.arcsin(np.sqrt(baseline_rate)))

    return SampleSizeResult(
        sample_size_per_variant=n_per_group,
        total_sample_size=n_per_group * 2,
        power=power,
        effect_size=abs(h),
        confidence_level=confidence_level,
        details={
            'baseline_rate': baseline_rate,
            'expected_treatment_rate': treatment_rate,
            'relative_effect': minimum_detectable_effect,
            'absolute_effect': treatment_rate - baseline_rate,
            'alpha': alpha,
            'cohens_h': h
        },
        interpretation=_interpret_proportion_sample_size(
            n_per_group, baseline_rate, treatment_rate,
            minimum_detectable_effect, power, confidence_level
        )
    )


def _interpret_proportion_sample_size(
    n: int,
    baseline: float,
    treatment: float,
    mde: float,
    power: float,
    confidence: float
) -> str:
    """Generate plain-language interpretation for proportion sample size."""
    return (
        f"You need approximately {n:,} participants per variant "
        f"({n * 2:,} total) to detect a {mde:.0%} relative change in your rate "
        f"(from {baseline:.1%} to {treatment:.1%}). "
        f"This gives you {power:.0%} power at {confidence:.0%} confidence. "
        f"This means if there truly is a {mde:.0%} difference, you have a "
        f"{power:.0%} chance of detecting it."
    )


# =============================================================================
# SAMPLE SIZE FOR MEANS
# =============================================================================

def sample_size_mean(
    baseline_mean: float,
    baseline_std: float,
    minimum_detectable_effect: float,
    confidence_level: float = 0.95,
    power: float = 0.80,
    alternative: str = 'two-sided'
) -> SampleSizeResult:
    """
    Calculate required sample size for comparing two means.
    Used for time on task, number of clicks, SUS scores, etc.

    Args:
        baseline_mean: Expected mean in control group
        baseline_std: Expected standard deviation (from pilot data or estimates)
        minimum_detectable_effect: Smallest effect worth detecting (relative, e.g., 0.20 for 20%)
        confidence_level: Desired confidence level
        power: Statistical power (typically 0.80)
        alternative: 'two-sided' or 'one-sided'

    Returns:
        SampleSizeResult with sample size and interpretation
    """
    alpha = 1 - confidence_level

    # Calculate expected effect in absolute terms
    absolute_effect = baseline_mean * minimum_detectable_effect

    # Z-scores
    if alternative == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)

    z_beta = stats.norm.ppf(power)

    # Cohen's d effect size
    d = abs(absolute_effect) / baseline_std

    # Sample size formula (per group)
    n_per_group = int(np.ceil(2 * ((z_alpha + z_beta) / d) ** 2))

    return SampleSizeResult(
        sample_size_per_variant=n_per_group,
        total_sample_size=n_per_group * 2,
        power=power,
        effect_size=d,
        confidence_level=confidence_level,
        details={
            'baseline_mean': baseline_mean,
            'baseline_std': baseline_std,
            'expected_treatment_mean': baseline_mean + absolute_effect,
            'relative_effect': minimum_detectable_effect,
            'absolute_effect': absolute_effect,
            'alpha': alpha,
            'cohens_d': d
        },
        interpretation=_interpret_mean_sample_size(
            n_per_group, baseline_mean, absolute_effect,
            minimum_detectable_effect, power, confidence_level
        )
    )


def _interpret_mean_sample_size(
    n: int,
    baseline: float,
    absolute_effect: float,
    mde: float,
    power: float,
    confidence: float
) -> str:
    """Generate plain-language interpretation for mean sample size."""
    direction = "increase" if absolute_effect > 0 else "decrease"
    return (
        f"You need approximately {n:,} participants per variant "
        f"({n * 2:,} total) to detect a {mde:.0%} {direction} in your metric "
        f"(from {baseline:.1f} to {baseline + absolute_effect:.1f}). "
        f"This gives you {power:.0%} power at {confidence:.0%} confidence."
    )


# =============================================================================
# SAMPLE SIZE FROM COHEN'S D
# =============================================================================

def sample_size_from_cohens_d(
    effect_size: float,
    confidence_level: float = 0.95,
    power: float = 0.80,
    alternative: str = 'two-sided'
) -> SampleSizeResult:
    """
    Calculate sample size directly from Cohen's d effect size.
    Useful when you know the expected effect size directly.

    Standard Cohen's d benchmarks:
    - Small: 0.2
    - Medium: 0.5
    - Large: 0.8

    Args:
        effect_size: Expected Cohen's d
        confidence_level: Desired confidence level
        power: Statistical power
        alternative: 'two-sided' or 'one-sided'

    Returns:
        SampleSizeResult with sample size
    """
    alpha = 1 - confidence_level

    if alternative == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)

    z_beta = stats.norm.ppf(power)

    n_per_group = int(np.ceil(2 * ((z_alpha + z_beta) / effect_size) ** 2))

    effect_label = (
        "small" if effect_size <= 0.3 else
        "medium" if effect_size <= 0.6 else "large"
    )

    return SampleSizeResult(
        sample_size_per_variant=n_per_group,
        total_sample_size=n_per_group * 2,
        power=power,
        effect_size=effect_size,
        confidence_level=confidence_level,
        details={
            'cohens_d': effect_size,
            'effect_category': effect_label,
            'alpha': alpha
        },
        interpretation=(
            f"To detect a {effect_label} effect (d = {effect_size}), you need "
            f"{n_per_group:,} participants per variant ({n_per_group * 2:,} total) "
            f"with {power:.0%} power at {confidence:.0%} confidence."
        )
    )


# =============================================================================
# POWER ANALYSIS
# =============================================================================

def calculate_power_proportion(
    sample_size_per_group: int,
    baseline_rate: float,
    treatment_rate: float,
    confidence_level: float = 0.95,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Calculate achieved power given a sample size for proportion comparison.

    Args:
        sample_size_per_group: Number of participants per variant
        baseline_rate: Control group rate
        treatment_rate: Treatment group rate
        confidence_level: Confidence level
        alternative: 'two-sided' or 'one-sided'

    Returns:
        Dictionary with power and interpretation
    """
    alpha = 1 - confidence_level

    if alternative == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)

    # Pooled proportion
    p_pooled = (baseline_rate + treatment_rate) / 2

    # Standard error under null hypothesis
    se_null = np.sqrt(2 * p_pooled * (1 - p_pooled) / sample_size_per_group)

    # Standard error under alternative hypothesis
    se_alt = np.sqrt(
        (baseline_rate * (1 - baseline_rate) +
         treatment_rate * (1 - treatment_rate)) / sample_size_per_group
    )

    # Effect size (difference in proportions)
    effect = abs(treatment_rate - baseline_rate)

    # Calculate power
    z_power = (effect - z_alpha * se_null) / se_alt
    power = stats.norm.cdf(z_power)

    return {
        'power': power,
        'sample_size_per_group': sample_size_per_group,
        'baseline_rate': baseline_rate,
        'treatment_rate': treatment_rate,
        'effect_size': effect,
        'interpretation': (
            f"With {sample_size_per_group:,} participants per variant, you have "
            f"{power:.1%} power to detect a change from {baseline_rate:.1%} to "
            f"{treatment_rate:.1%}. "
            + ("This is adequate power (>80%)." if power >= 0.8 else
               "Warning: Power is below 80%. Consider increasing sample size.")
        )
    }


def calculate_power_mean(
    sample_size_per_group: int,
    effect_size: float,
    confidence_level: float = 0.95,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Calculate achieved power given a sample size for mean comparison.

    Args:
        sample_size_per_group: Number of participants per variant
        effect_size: Cohen's d effect size
        confidence_level: Confidence level
        alternative: 'two-sided' or 'one-sided'

    Returns:
        Dictionary with power and interpretation
    """
    alpha = 1 - confidence_level

    if alternative == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)

    # Non-centrality parameter
    ncp = effect_size * np.sqrt(sample_size_per_group / 2)

    # Power calculation
    power = 1 - stats.norm.cdf(z_alpha - ncp)

    return {
        'power': power,
        'sample_size_per_group': sample_size_per_group,
        'effect_size': effect_size,
        'interpretation': (
            f"With {sample_size_per_group:,} participants per variant and "
            f"effect size d = {effect_size:.2f}, you have {power:.1%} power. "
            + ("This is adequate power (>80%)." if power >= 0.8 else
               "Warning: Power is below 80%. Consider increasing sample size.")
        )
    }


# =============================================================================
# POWER CURVE DATA
# =============================================================================

def power_curve_data(
    baseline_rate: float,
    minimum_detectable_effect: float,
    confidence_level: float = 0.95,
    max_sample: int = 10000
) -> Dict[str, Any]:
    """
    Generate data for plotting a power curve.
    Shows how power increases with sample size.

    Args:
        baseline_rate: Control group rate
        minimum_detectable_effect: Relative effect to detect
        confidence_level: Confidence level
        max_sample: Maximum sample size to consider

    Returns:
        Dictionary with sample sizes and corresponding powers
    """
    treatment_rate = baseline_rate * (1 + minimum_detectable_effect)

    sample_sizes = np.unique(np.logspace(1, np.log10(max_sample), 100).astype(int))
    powers = []

    for n in sample_sizes:
        result = calculate_power_proportion(
            n, baseline_rate, treatment_rate, confidence_level
        )
        powers.append(result['power'])

    # Find sample size for 80% power
    n_80_power = None
    for n, p in zip(sample_sizes, powers):
        if p >= 0.8:
            n_80_power = n
            break

    return {
        'sample_sizes': sample_sizes.tolist(),
        'powers': powers,
        'n_for_80_power': n_80_power,
        'baseline_rate': baseline_rate,
        'treatment_rate': treatment_rate,
        'effect': minimum_detectable_effect
    }


# =============================================================================
# SEQUENTIAL TESTING
# =============================================================================

def sequential_test_boundaries(
    n_looks: int,
    alpha: float = 0.05,
    power: float = 0.80,
    method: str = 'obrien_fleming'
) -> Dict[str, Any]:
    """
    Calculate boundaries for sequential testing (early stopping).

    Sequential testing allows checking results before collecting all data,
    while controlling the false positive rate.

    Args:
        n_looks: Number of planned interim analyses
        alpha: Overall significance level
        power: Desired power
        method: 'obrien_fleming' or 'pocock'

    Returns:
        Dictionary with boundaries for each look
    """
    looks = np.arange(1, n_looks + 1)
    information_fractions = looks / n_looks

    if method == 'obrien_fleming':
        # O'Brien-Fleming: more conservative early, less at end
        z_boundaries = stats.norm.ppf(1 - alpha / 2) / np.sqrt(information_fractions)
    else:  # Pocock
        # Pocock: constant boundary (requires adjustment)
        z_boundaries = np.full(n_looks, stats.norm.ppf(1 - alpha / (2 * n_looks)))

    p_boundaries = 2 * (1 - stats.norm.cdf(z_boundaries))

    results = []
    for i, (frac, z, p) in enumerate(zip(information_fractions, z_boundaries, p_boundaries)):
        results.append({
            'look': i + 1,
            'information_fraction': frac,
            'z_boundary': z,
            'p_boundary': p
        })

    return {
        'method': method,
        'n_looks': n_looks,
        'overall_alpha': alpha,
        'boundaries': results,
        'interpretation': (
            f"Using {method.replace('_', '-').title()} method with {n_looks} looks: "
            f"You can stop early if your test statistic exceeds these boundaries. "
            f"{'Early looks require stronger evidence (higher z-scores).' if method == 'obrien_fleming' else 'All looks use the same boundary.'}"
        )
    }


# =============================================================================
# QUICK CALCULATORS
# =============================================================================

def quick_sample_size_table(
    baseline_rate: float,
    confidence_level: float = 0.95,
    power: float = 0.80
) -> Dict[str, Any]:
    """
    Generate a quick reference table of sample sizes for common effects.

    Args:
        baseline_rate: Control group rate
        confidence_level: Confidence level
        power: Statistical power

    Returns:
        Dictionary with sample sizes for various effect sizes
    """
    effects = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    rows = []
    for effect in effects:
        result = sample_size_proportion(
            baseline_rate, effect, confidence_level, power
        )
        treatment_rate = baseline_rate * (1 + effect)
        rows.append({
            'relative_effect': f"{effect:.0%}",
            'baseline_rate': f"{baseline_rate:.1%}",
            'treatment_rate': f"{treatment_rate:.1%}",
            'sample_per_variant': result.sample_size_per_variant,
            'total_sample': result.total_sample_size
        })

    return {
        'baseline_rate': baseline_rate,
        'confidence_level': confidence_level,
        'power': power,
        'table': rows
    }


def estimate_experiment_duration(
    required_sample: int,
    daily_traffic: int,
    traffic_allocation: float = 1.0,
    n_variants: int = 2
) -> Dict[str, Any]:
    """
    Estimate how long an experiment will take to complete.

    Args:
        required_sample: Required sample size per variant
        daily_traffic: Expected daily visitors/users
        traffic_allocation: Fraction of traffic in experiment (0-1)
        n_variants: Number of variants

    Returns:
        Dictionary with duration estimates
    """
    effective_daily = daily_traffic * traffic_allocation
    per_variant_daily = effective_daily / n_variants

    days_needed = int(np.ceil(required_sample / per_variant_daily))
    weeks_needed = days_needed / 7

    return {
        'required_per_variant': required_sample,
        'daily_traffic': daily_traffic,
        'effective_daily_traffic': effective_daily,
        'per_variant_daily': per_variant_daily,
        'days_needed': days_needed,
        'weeks_needed': round(weeks_needed, 1),
        'interpretation': (
            f"With {daily_traffic:,} daily visitors and {traffic_allocation:.0%} "
            f"traffic allocation across {n_variants} variants, you'll get about "
            f"{int(per_variant_daily):,} visitors per variant per day. "
            f"Reaching {required_sample:,} per variant will take approximately "
            f"{days_needed} days ({weeks_needed:.1f} weeks)."
        )
    }
