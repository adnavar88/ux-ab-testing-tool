"""
Utility Module for AB Testing Platform

Provides helper functions for:
- Data export (CSV, PDF)
- APA format reporting
- Plain language explanations
- Tooltips and help text
- Data validation
- Template experiments
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional
import io
import json

# Try to import reportlab for PDF generation
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# =============================================================================
# TOOLTIPS AND EXPLANATIONS
# =============================================================================

TOOLTIPS = {
    # Statistical concepts
    'p_value': (
        "The p-value tells you how likely it is to see these results if there was "
        "actually no difference between variants. A small p-value (below 0.05) suggests "
        "the difference is real, not just random chance."
    ),
    'confidence_interval': (
        "The confidence interval shows the range where the true value likely falls. "
        "A 95% CI means if we repeated this experiment 100 times, about 95 of those "
        "intervals would contain the true value."
    ),
    'statistical_significance': (
        "Statistical significance means the observed difference is unlikely to be "
        "due to random chance alone. It doesn't mean the difference is large or "
        "practically important - just that it's probably real."
    ),
    'effect_size': (
        "Effect size measures how big the difference is, regardless of sample size. "
        "Small effect (~0.2): subtle difference. Medium (~0.5): noticeable. "
        "Large (~0.8): substantial difference."
    ),
    'power': (
        "Statistical power is the probability of detecting a real effect when it exists. "
        "80% power means if there's a real difference, you have an 80% chance of "
        "finding it statistically significant."
    ),
    'sample_size': (
        "Sample size is the number of participants per variant. Larger samples "
        "give more reliable results but take longer to collect. Use the calculator "
        "to find the minimum needed for your goals."
    ),
    'confidence_level': (
        "Confidence level is how certain you want to be before claiming a difference. "
        "95% is standard - it means accepting a 5% chance of a false positive. "
        "Use 99% for critical decisions, 90% for exploratory research."
    ),
    'minimum_detectable_effect': (
        "The smallest improvement worth detecting. For example, 10% means you want "
        "to detect if the new design is at least 10% better. Smaller effects need "
        "larger sample sizes to detect reliably."
    ),

    # Metrics
    'conversion_rate': (
        "The percentage of users who completed the desired action (signed up, "
        "purchased, clicked, etc.). Higher is usually better."
    ),
    'task_completion_rate': (
        "The percentage of users who successfully finished the given task. "
        "This measures whether users can accomplish their goals."
    ),
    'time_on_task': (
        "How long users take to complete a task, usually in seconds. "
        "Lower times often indicate better usability, but context matters."
    ),
    'sus_score': (
        "System Usability Scale score (0-100). Based on a 10-question survey. "
        "Above 68 is considered above average. Above 80 is excellent."
    ),
    'error_rate': (
        "The average number of errors users make. Fewer errors typically means "
        "the design is easier to use correctly."
    ),

    # Bayesian
    'bayesian_probability': (
        "Unlike p-values, Bayesian probability directly tells you: 'There's an X% "
        "chance the variant is better.' This is often more intuitive than "
        "traditional statistics."
    ),
    'credible_interval': (
        "Similar to confidence intervals, but with a more intuitive interpretation: "
        "There's a 95% probability the true value is within this range."
    ),

    # Test types
    'chi_square_test': (
        "Chi-square test compares proportions (like conversion rates) between groups. "
        "It tells you if the difference in rates is statistically significant."
    ),
    't_test': (
        "T-test compares averages (like time on task) between groups. "
        "It tells you if the difference in means is statistically significant."
    ),
    'bonferroni_correction': (
        "When running multiple tests, your chance of false positives increases. "
        "Bonferroni correction adjusts for this by using a stricter threshold."
    )
}


def get_tooltip(key: str) -> str:
    """Get tooltip text for a statistical concept."""
    return TOOLTIPS.get(key, "No explanation available.")


# =============================================================================
# PLAIN LANGUAGE TRANSLATIONS
# =============================================================================

def explain_result_status(status: str, metric_name: str = "metric") -> str:
    """Generate plain language explanation of result status."""
    explanations = {
        'winning': (
            f"Good news! The new design shows a statistically significant improvement "
            f"in {metric_name}. This means the difference is very unlikely to be due to "
            f"random chance. Consider implementing this change."
        ),
        'losing': (
            f"The new design performs worse than the current one for {metric_name}, "
            f"and this difference is statistically significant. You should probably "
            f"stick with the current design or try a different approach."
        ),
        'inconclusive': (
            f"We can't confidently say whether the new design is better or worse for "
            f"{metric_name}. This could mean: (1) there's no real difference, "
            f"(2) the difference is too small to detect, or (3) we need more data. "
            f"Consider running the test longer or accepting that the designs are similar."
        )
    }
    return explanations.get(status, "Unable to determine result status.")


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a decimal as a percentage string."""
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def format_number(value: float, decimals: int = 2) -> str:
    """Format a number with appropriate precision."""
    if pd.isna(value):
        return "N/A"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{decimals}f}"


# =============================================================================
# DATA VALIDATION
# =============================================================================

def validate_csv_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate imported CSV data and return validation results.

    Args:
        df: DataFrame to validate

    Returns:
        Dictionary with validation results and any issues found
    """
    issues = []
    warnings = []

    # Check for required columns
    if 'variant' not in df.columns:
        issues.append("Missing required 'variant' column. Please include a column named 'variant' to identify which group each session belongs to.")

    # Check for at least some data
    if len(df) == 0:
        issues.append("The file appears to be empty. Please add data rows.")

    # Check for useful columns
    useful_columns = ['converted', 'task_completed', 'time_on_task', 'clicks',
                      'number_of_clicks', 'errors', 'error_count', 'sus_score',
                      'satisfaction', 'satisfaction_rating']
    found_useful = [c for c in useful_columns if c in df.columns]

    if not found_useful:
        warnings.append(
            "No recognized metric columns found. Consider including columns like: "
            "converted, task_completed, time_on_task, clicks, sus_score, satisfaction"
        )

    # Check data types
    if 'variant' in df.columns:
        n_variants = df['variant'].nunique()
        if n_variants < 2:
            issues.append(f"Found only {n_variants} variant(s). A/B testing requires at least 2 variants.")

        # Check for empty variant names
        if df['variant'].isna().any():
            warnings.append("Some rows have missing variant names. These rows will be skipped during import.")

    # Check for reasonable values
    if 'converted' in df.columns:
        unique_vals = df['converted'].dropna().unique()
        valid_vals = {0, 1, True, False, 'yes', 'no', 'Yes', 'No', 'YES', 'NO'}
        invalid = set(unique_vals) - valid_vals
        if invalid:
            warnings.append(f"'converted' column has unexpected values: {invalid}. Expected 0/1 or yes/no.")

    if 'sus_score' in df.columns:
        sus_range = df['sus_score'].dropna()
        if (sus_range < 0).any() or (sus_range > 100).any():
            warnings.append("SUS scores should be between 0 and 100.")

    return {
        'is_valid': len(issues) == 0,
        'issues': issues,
        'warnings': warnings,
        'row_count': len(df),
        'column_count': len(df.columns),
        'columns': list(df.columns),
        'variants': list(df['variant'].unique()) if 'variant' in df.columns else [],
        'useful_columns_found': found_useful
    }


def clean_csv_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize CSV data for import.

    Args:
        df: Raw DataFrame

    Returns:
        Cleaned DataFrame
    """
    df = df.copy()

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    # Handle boolean columns
    bool_columns = ['converted', 'task_completed']
    for col in bool_columns:
        if col in df.columns:
            df[col] = df[col].map({
                1: True, 0: False,
                '1': True, '0': False,
                'yes': True, 'no': False,
                'Yes': True, 'No': False,
                'YES': True, 'NO': False,
                True: True, False: False
            })

    # Handle numeric columns
    numeric_columns = ['time_on_task', 'number_of_clicks', 'clicks', 'error_count',
                       'errors', 'sus_score', 'satisfaction_rating', 'satisfaction']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Rename common alternative column names
    column_mapping = {
        'clicks': 'number_of_clicks',
        'errors': 'error_count',
        'satisfaction': 'satisfaction_rating',
        'time': 'time_on_task',
        'sus': 'sus_score'
    }
    for old_name, new_name in column_mapping.items():
        if old_name in df.columns and new_name not in df.columns:
            df = df.rename(columns={old_name: new_name})

    return df


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================

def export_results_csv(
    experiment: Dict[str, Any],
    summary_df: pd.DataFrame,
    analysis_results: Dict[str, Any]
) -> str:
    """
    Export experiment results to CSV format.

    Returns:
        CSV string
    """
    output = io.StringIO()

    # Write experiment info
    output.write("# Experiment Summary\n")
    output.write(f"Name,{experiment.get('name', 'Unnamed')}\n")
    output.write(f"Status,{experiment.get('status', 'unknown')}\n")
    output.write(f"Confidence Level,{experiment.get('confidence_level', 0.95)}\n")
    output.write(f"Created,{experiment.get('created_at', '')}\n")
    output.write("\n")

    # Write variant summary
    output.write("# Variant Summary\n")
    summary_df.to_csv(output, index=False)
    output.write("\n")

    # Write test results
    output.write("# Statistical Tests\n")
    tests = analysis_results.get('tests', {})
    for test_name, result in tests.items():
        if isinstance(result, dict):
            output.write(f"\n## {test_name}\n")
            for key, value in result.items():
                if not isinstance(value, dict):
                    output.write(f"{key},{value}\n")

    return output.getvalue()


def export_results_pdf(
    experiment: Dict[str, Any],
    summary_df: pd.DataFrame,
    analysis_results: Dict[str, Any],
    recommendation: Dict[str, Any]
) -> Optional[bytes]:
    """
    Export experiment results to PDF format.

    Returns:
        PDF bytes or None if reportlab not available
    """
    if not REPORTLAB_AVAILABLE:
        return None

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5*inch)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=20,
        alignment=TA_CENTER
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=10,
        spaceBefore=15
    )
    body_style = styles['Normal']

    story = []

    # Title
    story.append(Paragraph(f"A/B Test Results: {experiment.get('name', 'Unnamed')}", title_style))
    story.append(Spacer(1, 12))

    # Experiment info
    story.append(Paragraph("Experiment Details", heading_style))
    info_data = [
        ["Status", experiment.get('status', 'Unknown').title()],
        ["Hypothesis", experiment.get('hypothesis', 'Not specified')[:100]],
        ["Confidence Level", f"{experiment.get('confidence_level', 0.95):.0%}"],
        ["Primary Metric", experiment.get('primary_metric', 'Not specified')],
        ["Created", experiment.get('created_at', 'Unknown')[:10]]
    ]
    info_table = Table(info_data, colWidths=[2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('PADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 20))

    # Recommendation
    story.append(Paragraph("Recommendation", heading_style))
    rec_text = recommendation.get('summary', 'No recommendation available.')
    story.append(Paragraph(rec_text, body_style))
    story.append(Spacer(1, 20))

    # Results summary
    story.append(Paragraph("Results Summary", heading_style))

    tests = analysis_results.get('tests', {})
    for test_name, result in tests.items():
        if isinstance(result, dict) and 'interpretation' in result:
            story.append(Paragraph(f"<b>{test_name.replace('_', ' ').title()}</b>", body_style))
            story.append(Paragraph(result['interpretation'], body_style))
            story.append(Spacer(1, 10))

    # Footer
    story.append(Spacer(1, 30))
    footer_text = f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')} by UX A/B Testing Platform"
    story.append(Paragraph(footer_text, ParagraphStyle('Footer', fontSize=8, textColor=colors.grey)))

    doc.build(story)
    return buffer.getvalue()


# =============================================================================
# APA FORMAT
# =============================================================================

def format_apa_chi_square(
    chi2: float,
    df: int,
    n: int,
    p: float,
    cramers_v: float
) -> str:
    """
    Format chi-square test results in APA style.

    Example: χ²(1, N = 200) = 4.52, p = .034, V = .15
    """
    p_formatted = f"< .001" if p < 0.001 else f"= {p:.3f}".lstrip('0')
    return f"χ²({df}, N = {n}) = {chi2:.2f}, p {p_formatted}, V = {cramers_v:.2f}"


def format_apa_t_test(
    t: float,
    df: float,
    p: float,
    d: float,
    ci_lower: float,
    ci_upper: float
) -> str:
    """
    Format independent t-test results in APA style.

    Example: t(98) = 2.45, p = .016, d = 0.49, 95% CI [0.12, 0.86]
    """
    p_formatted = f"< .001" if p < 0.001 else f"= {p:.3f}".lstrip('0')
    return f"t({df:.0f}) = {t:.2f}, p {p_formatted}, d = {d:.2f}, 95% CI [{ci_lower:.2f}, {ci_upper:.2f}]"


def generate_apa_results_section(
    experiment: Dict[str, Any],
    analysis_results: Dict[str, Any]
) -> str:
    """
    Generate a complete APA-style results section for the experiment.

    Returns:
        Formatted text suitable for research papers
    """
    lines = []
    lines.append("Results\n")

    sample_sizes = analysis_results.get('sample_sizes', {})
    total_n = sum(sample_sizes.values())

    lines.append(
        f"A total of N = {total_n} participants were randomly assigned to "
        f"either the control condition (n = {sample_sizes.get('control', 'N/A')}) "
        f"or the treatment condition (n = {sample_sizes.get('treatment', 'N/A')}).\n"
    )

    tests = analysis_results.get('tests', {})

    # Conversion rate results
    if 'conversion_rate' in tests:
        result = tests['conversion_rate']
        details = result.get('details', {})

        if result.get('is_significant'):
            conclusion = "significantly different from"
        else:
            conclusion = "not significantly different from"

        lines.append(
            f"Conversion rates were analyzed using a chi-square test. "
            f"The treatment group ({details.get('rate_a', 0):.1%}) was {conclusion} "
            f"the control group ({details.get('rate_b', 0):.1%}), "
            f"{format_apa_chi_square(result.get('statistic', 0), 1, total_n, result.get('p_value', 1), result.get('effect_size', 0))}.\n"
        )

    # Time on task results
    if 'time_on_task' in tests:
        result = tests['time_on_task']
        details = result.get('details', {})

        if result.get('is_significant'):
            conclusion = "significantly"
        else:
            conclusion = "not significantly"

        lines.append(
            f"An independent-samples t-test was conducted to compare time on task. "
            f"Treatment group (M = {details.get('mean_a', 0):.2f}, SD = {details.get('std_a', 0):.2f}) "
            f"was {conclusion} different from the control group "
            f"(M = {details.get('mean_b', 0):.2f}, SD = {details.get('std_b', 0):.2f}), "
            f"{format_apa_t_test(result.get('statistic', 0), details.get('n_a', 0) + details.get('n_b', 0) - 2, result.get('p_value', 1), result.get('effect_size', 0), result.get('confidence_interval_lower', 0), result.get('confidence_interval_upper', 0))}.\n"
        )

    return "\n".join(lines)


# =============================================================================
# EXPERIMENT TEMPLATES
# =============================================================================

EXPERIMENT_TEMPLATES = {
    'conversion_test': {
        'name': 'Conversion Rate Test',
        'description': 'Compare conversion rates between two design variants',
        'hypothesis': 'The new design will increase conversion rate by at least 10%',
        'primary_metric': 'conversion_rate',
        'secondary_metrics': ['time_on_task', 'number_of_clicks'],
        'variants': [
            {'name': 'Control', 'description': 'Current design', 'is_control': True},
            {'name': 'Variant A', 'description': 'New design', 'is_control': False}
        ],
        'suggested_sample': 500
    },
    'usability_test': {
        'name': 'Usability Comparison',
        'description': 'Compare overall usability metrics between designs',
        'hypothesis': 'The new design will improve task completion and reduce errors',
        'primary_metric': 'task_completion_rate',
        'secondary_metrics': ['time_on_task', 'error_count', 'sus_score', 'satisfaction_rating'],
        'variants': [
            {'name': 'Current Design', 'description': 'Existing interface', 'is_control': True},
            {'name': 'Redesign', 'description': 'Updated interface', 'is_control': False}
        ],
        'suggested_sample': 30  # Usability tests typically need fewer participants
    },
    'multivariate_test': {
        'name': 'Multi-Variant Test',
        'description': 'Compare multiple design variations',
        'hypothesis': 'One of the new designs will outperform the current design',
        'primary_metric': 'conversion_rate',
        'secondary_metrics': ['task_completion_rate', 'satisfaction_rating'],
        'variants': [
            {'name': 'Control', 'description': 'Current design', 'is_control': True},
            {'name': 'Variant A', 'description': 'Design option A', 'is_control': False},
            {'name': 'Variant B', 'description': 'Design option B', 'is_control': False},
            {'name': 'Variant C', 'description': 'Design option C', 'is_control': False}
        ],
        'suggested_sample': 1000  # Need more for multiple comparisons
    },
    'checkout_flow': {
        'name': 'Checkout Flow Optimization',
        'description': 'Test checkout process improvements',
        'hypothesis': 'Simplified checkout will increase completion rate',
        'primary_metric': 'task_completion_rate',
        'secondary_metrics': ['time_on_task', 'drop_off_point', 'error_count'],
        'variants': [
            {'name': 'Current Checkout', 'description': '4-step checkout process', 'is_control': True},
            {'name': 'Simplified Checkout', 'description': '2-step checkout process', 'is_control': False}
        ],
        'suggested_sample': 200
    },
    'form_design': {
        'name': 'Form Design Test',
        'description': 'Compare form layout and field designs',
        'hypothesis': 'New form design will reduce errors and completion time',
        'primary_metric': 'error_count',
        'secondary_metrics': ['time_on_task', 'task_completion_rate'],
        'variants': [
            {'name': 'Original Form', 'description': 'Current form layout', 'is_control': True},
            {'name': 'New Form', 'description': 'Redesigned form with inline validation', 'is_control': False}
        ],
        'suggested_sample': 50
    }
}


def get_template(template_name: str) -> Optional[Dict[str, Any]]:
    """Get an experiment template by name."""
    return EXPERIMENT_TEMPLATES.get(template_name)


def list_templates() -> List[Dict[str, str]]:
    """List all available templates with descriptions."""
    return [
        {'name': template['name'], 'description': template['description']}
        for name, template in EXPERIMENT_TEMPLATES.items()
    ]


# =============================================================================
# ANALYTICS INTEGRATION HELPERS
# =============================================================================

def generate_ga4_tracking_code(experiment_id: int, variant_name: str) -> str:
    """
    Generate Google Analytics 4 tracking code snippet.

    Args:
        experiment_id: Experiment identifier
        variant_name: Name of the variant

    Returns:
        JavaScript code snippet
    """
    return f"""
// GA4 A/B Test Tracking
gtag('event', 'experiment_impression', {{
  'experiment_id': '{experiment_id}',
  'variant_name': '{variant_name}'
}});

// Track conversion (call this on successful conversion)
function trackConversion() {{
  gtag('event', 'experiment_conversion', {{
    'experiment_id': '{experiment_id}',
    'variant_name': '{variant_name}'
  }});
}}
"""


def generate_mixpanel_tracking_code(experiment_id: int, variant_name: str) -> str:
    """
    Generate Mixpanel tracking code snippet.

    Args:
        experiment_id: Experiment identifier
        variant_name: Name of the variant

    Returns:
        JavaScript code snippet
    """
    return f"""
// Mixpanel A/B Test Tracking
mixpanel.track('Experiment Viewed', {{
  'experiment_id': '{experiment_id}',
  'variant': '{variant_name}'
}});

// Set user property for the experiment
mixpanel.people.set({{
  'experiment_{experiment_id}': '{variant_name}'
}});

// Track conversion (call this on successful conversion)
function trackConversion() {{
  mixpanel.track('Experiment Conversion', {{
    'experiment_id': '{experiment_id}',
    'variant': '{variant_name}'
  }});
}}
"""
