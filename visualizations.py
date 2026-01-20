"""
Visualization Module for AB Testing Platform

Provides interactive Plotly charts for:
- Side-by-side metric comparisons
- Confidence interval plots
- Sample size progress tracking
- Funnel visualizations
- Power curves
- Box plots for distributions

All charts use a consistent color scheme with accessibility in mind.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple


# =============================================================================
# COLOR SCHEME
# =============================================================================

COLORS = {
    'control': '#6366f1',       # Indigo - control variant
    'treatment': '#8b5cf6',     # Purple - treatment variant
    'winning': '#22c55e',       # Green - significant positive
    'losing': '#ef4444',        # Red - significant negative
    'inconclusive': '#f59e0b',  # Amber - not significant
    'neutral': '#64748b',       # Slate - neutral/background
    'background': '#f8fafc',    # Light gray background
    'grid': '#e2e8f0',          # Grid lines
    'text': '#1e293b',          # Dark text
    'text_muted': '#64748b',    # Muted text
}

VARIANT_COLORS = [
    '#6366f1',  # Indigo (Control)
    '#8b5cf6',  # Purple
    '#ec4899',  # Pink
    '#f97316',  # Orange
    '#14b8a6',  # Teal
    '#84cc16',  # Lime
]


def get_status_color(status: str) -> str:
    """Get color based on result status."""
    if status in ['winning', 'implement_variant']:
        return COLORS['winning']
    elif status in ['losing', 'keep_control']:
        return COLORS['losing']
    else:
        return COLORS['inconclusive']


# =============================================================================
# METRIC COMPARISON CHARTS
# =============================================================================

def create_rate_comparison_chart(
    variant_names: List[str],
    rates: List[float],
    confidence_intervals: List[Tuple[float, float]],
    metric_name: str = "Conversion Rate",
    status: str = "inconclusive"
) -> go.Figure:
    """
    Create a bar chart comparing rates across variants with confidence intervals.

    Args:
        variant_names: Names of variants
        rates: Rate values for each variant
        confidence_intervals: List of (lower, upper) tuples
        metric_name: Name of the metric
        status: 'winning', 'losing', or 'inconclusive'

    Returns:
        Plotly Figure object
    """
    # Calculate error bars
    errors_lower = [r - ci[0] for r, ci in zip(rates, confidence_intervals)]
    errors_upper = [ci[1] - r for r, ci in zip(rates, confidence_intervals)]

    # Assign colors
    colors = [COLORS['control']] + [COLORS['treatment']] * (len(variant_names) - 1)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=variant_names,
        y=[r * 100 for r in rates],  # Convert to percentage
        error_y=dict(
            type='data',
            symmetric=False,
            array=[e * 100 for e in errors_upper],
            arrayminus=[e * 100 for e in errors_lower],
            color=COLORS['text_muted'],
            thickness=2,
            width=6
        ),
        marker_color=colors,
        text=[f"{r:.1%}" for r in rates],
        textposition='outside',
        textfont=dict(size=14, color=COLORS['text']),
        hovertemplate=(
            "<b>%{x}</b><br>" +
            f"{metric_name}: %{{y:.1f}}%<br>" +
            "95% CI: %{customdata}<extra></extra>"
        ),
        customdata=[f"{ci[0]:.1%} - {ci[1]:.1%}" for ci in confidence_intervals]
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>{metric_name} Comparison</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Variant",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        yaxis=dict(
            title=f"{metric_name} (%)",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid'],
            rangemode='tozero'
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        showlegend=False,
        height=400,
        margin=dict(t=60, b=60, l=60, r=40)
    )

    return fig


def create_metric_comparison_chart(
    variant_names: List[str],
    means: List[float],
    confidence_intervals: List[Tuple[float, float]],
    metric_name: str = "Time on Task",
    unit: str = "seconds"
) -> go.Figure:
    """
    Create a bar chart comparing continuous metrics across variants.

    Args:
        variant_names: Names of variants
        means: Mean values for each variant
        confidence_intervals: List of (lower, upper) tuples
        metric_name: Name of the metric
        unit: Unit of measurement

    Returns:
        Plotly Figure object
    """
    errors_lower = [m - ci[0] for m, ci in zip(means, confidence_intervals)]
    errors_upper = [ci[1] - m for m, ci in zip(means, confidence_intervals)]

    colors = [COLORS['control']] + [COLORS['treatment']] * (len(variant_names) - 1)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=variant_names,
        y=means,
        error_y=dict(
            type='data',
            symmetric=False,
            array=errors_upper,
            arrayminus=errors_lower,
            color=COLORS['text_muted'],
            thickness=2,
            width=6
        ),
        marker_color=colors,
        text=[f"{m:.1f}" for m in means],
        textposition='outside',
        textfont=dict(size=14, color=COLORS['text']),
        hovertemplate=(
            "<b>%{x}</b><br>" +
            f"{metric_name}: %{{y:.1f}} {unit}<br>" +
            "95% CI: %{customdata}<extra></extra>"
        ),
        customdata=[f"{ci[0]:.1f} - {ci[1]:.1f}" for ci in confidence_intervals]
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>{metric_name} Comparison</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Variant",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        yaxis=dict(
            title=f"{metric_name} ({unit})",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid'],
            rangemode='tozero'
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        showlegend=False,
        height=400,
        margin=dict(t=60, b=60, l=60, r=40)
    )

    return fig


# =============================================================================
# CONFIDENCE INTERVAL PLOTS
# =============================================================================

def create_confidence_interval_plot(
    metrics: List[str],
    differences: List[float],
    confidence_intervals: List[Tuple[float, float]],
    statuses: List[str],
    title: str = "Effect Sizes with Confidence Intervals"
) -> go.Figure:
    """
    Create a forest plot showing effect sizes with confidence intervals.

    Args:
        metrics: Names of metrics
        differences: Point estimates (differences)
        confidence_intervals: List of (lower, upper) tuples
        statuses: Status for each metric ('winning', 'losing', 'inconclusive')
        title: Chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    colors = [get_status_color(s) for s in statuses]

    # Add horizontal line at 0
    fig.add_hline(
        y=0,
        line=dict(color=COLORS['neutral'], width=1, dash='dash'),
        annotation_text="No Effect",
        annotation_position="right"
    )

    # Add confidence intervals
    for i, (metric, diff, ci, color) in enumerate(zip(metrics, differences, confidence_intervals, colors)):
        # Error bar
        fig.add_trace(go.Scatter(
            x=[ci[0], ci[1]],
            y=[metric, metric],
            mode='lines',
            line=dict(color=color, width=3),
            showlegend=False,
            hoverinfo='skip'
        ))

        # Point estimate
        fig.add_trace(go.Scatter(
            x=[diff],
            y=[metric],
            mode='markers',
            marker=dict(color=color, size=12, symbol='diamond'),
            showlegend=False,
            hovertemplate=(
                f"<b>{metric}</b><br>" +
                f"Difference: {diff:.3f}<br>" +
                f"95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]<extra></extra>"
            )
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Difference (Treatment - Control)",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid'],
            zeroline=True,
            zerolinecolor=COLORS['neutral']
        ),
        yaxis=dict(
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        height=max(300, len(metrics) * 60),
        margin=dict(t=60, b=60, l=150, r=40)
    )

    return fig


# =============================================================================
# SAMPLE SIZE PROGRESS
# =============================================================================

def create_sample_progress_chart(
    variant_names: List[str],
    current_samples: List[int],
    required_sample: int,
    title: str = "Sample Size Progress"
) -> go.Figure:
    """
    Create a chart showing progress toward required sample size.

    Args:
        variant_names: Names of variants
        current_samples: Current sample count per variant
        required_sample: Required sample per variant
        title: Chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    # Calculate percentages
    percentages = [min(100, s / required_sample * 100) for s in current_samples]
    remaining = [max(0, 100 - p) for p in percentages]

    # Current progress
    fig.add_trace(go.Bar(
        x=variant_names,
        y=percentages,
        name='Collected',
        marker_color=COLORS['control'],
        text=[f"{s:,} ({p:.0f}%)" for s, p in zip(current_samples, percentages)],
        textposition='inside',
        textfont=dict(color='white', size=12)
    ))

    # Remaining
    fig.add_trace(go.Bar(
        x=variant_names,
        y=remaining,
        name='Remaining',
        marker_color=COLORS['grid'],
        text=[f"{max(0, required_sample - s):,}" for s in current_samples],
        textposition='inside',
        textfont=dict(color=COLORS['text_muted'], size=12)
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><sub>Target: {required_sample:,} per variant</sub>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Variant",
            tickfont=dict(size=12)
        ),
        yaxis=dict(
            title="Progress (%)",
            tickfont=dict(size=12),
            range=[0, 105],
            gridcolor=COLORS['grid']
        ),
        barmode='stack',
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        height=400,
        margin=dict(t=80, b=60, l=60, r=40)
    )

    return fig


# =============================================================================
# BOX PLOTS
# =============================================================================

def create_distribution_boxplot(
    df: pd.DataFrame,
    metric: str,
    variant_column: str = 'variant_name',
    title: str = None,
    unit: str = ""
) -> go.Figure:
    """
    Create a box plot showing distribution of a metric across variants.

    Args:
        df: DataFrame with data
        metric: Column name for the metric
        variant_column: Column name for variant identifier
        title: Chart title
        unit: Unit of measurement

    Returns:
        Plotly Figure object
    """
    if title is None:
        title = f"{metric.replace('_', ' ').title()} Distribution"

    variants = df[variant_column].unique()

    fig = go.Figure()

    for i, variant in enumerate(variants):
        variant_data = df[df[variant_column] == variant][metric].dropna()

        fig.add_trace(go.Box(
            y=variant_data,
            name=variant,
            marker_color=VARIANT_COLORS[i % len(VARIANT_COLORS)],
            boxmean='sd',
            hovertemplate=(
                f"<b>{variant}</b><br>" +
                "Value: %{y:.1f}<extra></extra>"
            )
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Variant",
            tickfont=dict(size=12)
        ),
        yaxis=dict(
            title=f"{metric.replace('_', ' ').title()}" + (f" ({unit})" if unit else ""),
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        showlegend=False,
        height=400,
        margin=dict(t=60, b=60, l=60, r=40)
    )

    return fig


# =============================================================================
# FUNNEL VISUALIZATION
# =============================================================================

def create_funnel_chart(
    stages: List[str],
    variant_data: Dict[str, List[int]],
    title: str = "Conversion Funnel"
) -> go.Figure:
    """
    Create a funnel chart comparing variants across stages.

    Args:
        stages: Names of funnel stages
        variant_data: Dict mapping variant name to list of counts per stage
        title: Chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    for i, (variant, counts) in enumerate(variant_data.items()):
        # Calculate percentages relative to first stage
        base = counts[0] if counts[0] > 0 else 1
        percentages = [c / base * 100 for c in counts]

        fig.add_trace(go.Funnel(
            name=variant,
            y=stages,
            x=percentages,
            textinfo="value+percent initial",
            marker_color=VARIANT_COLORS[i % len(VARIANT_COLORS)],
            textfont=dict(color='white'),
            customdata=counts,
            hovertemplate=(
                f"<b>{variant}</b><br>" +
                "%{y}<br>" +
                "Count: %{customdata}<br>" +
                "Rate: %{x:.1f}%<extra></extra>"
            )
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        height=500,
        margin=dict(t=80, b=40, l=40, r=40)
    )

    return fig


# =============================================================================
# POWER CURVE
# =============================================================================

def create_power_curve(
    sample_sizes: List[int],
    powers: List[float],
    n_for_80_power: Optional[int] = None,
    title: str = "Statistical Power vs Sample Size"
) -> go.Figure:
    """
    Create a power curve showing how power changes with sample size.

    Args:
        sample_sizes: List of sample sizes
        powers: Corresponding power values
        n_for_80_power: Sample size needed for 80% power
        title: Chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    # Main power curve
    fig.add_trace(go.Scatter(
        x=sample_sizes,
        y=[p * 100 for p in powers],
        mode='lines',
        line=dict(color=COLORS['control'], width=3),
        name='Power',
        hovertemplate="Sample: %{x:,}<br>Power: %{y:.1f}%<extra></extra>"
    ))

    # 80% power line
    fig.add_hline(
        y=80,
        line=dict(color=COLORS['winning'], width=2, dash='dash'),
        annotation_text="80% Power (Recommended)",
        annotation_position="right"
    )

    # Mark sample size for 80% power
    if n_for_80_power:
        fig.add_vline(
            x=n_for_80_power,
            line=dict(color=COLORS['winning'], width=2, dash='dot'),
            annotation_text=f"n = {n_for_80_power:,}",
            annotation_position="top"
        )

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Sample Size (per variant)",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid'],
            type='log'
        ),
        yaxis=dict(
            title="Statistical Power (%)",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid'],
            range=[0, 105]
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        showlegend=False,
        height=400,
        margin=dict(t=60, b=60, l=60, r=40)
    )

    return fig


# =============================================================================
# BAYESIAN PROBABILITY CHART
# =============================================================================

def create_bayesian_probability_chart(
    prob_a_better: float,
    variant_name: str = "Variant",
    control_name: str = "Control"
) -> go.Figure:
    """
    Create a visual representation of Bayesian probability results.

    Args:
        prob_a_better: Probability that variant A is better
        variant_name: Name of treatment variant
        control_name: Name of control variant

    Returns:
        Plotly Figure object
    """
    prob_b_better = 1 - prob_a_better

    fig = go.Figure()

    # Stacked bar showing probabilities
    fig.add_trace(go.Bar(
        x=[prob_a_better * 100],
        y=[''],
        orientation='h',
        name=f'{variant_name} wins',
        marker_color=COLORS['treatment'],
        text=f"{prob_a_better:.1%}",
        textposition='inside',
        textfont=dict(color='white', size=16)
    ))

    fig.add_trace(go.Bar(
        x=[prob_b_better * 100],
        y=[''],
        orientation='h',
        name=f'{control_name} wins',
        marker_color=COLORS['control'],
        text=f"{prob_b_better:.1%}",
        textposition='inside',
        textfont=dict(color='white', size=16)
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>Probability of Winning</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Probability (%)",
            tickfont=dict(size=12),
            range=[0, 100],
            gridcolor=COLORS['grid']
        ),
        yaxis=dict(
            showticklabels=False
        ),
        barmode='stack',
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        height=200,
        margin=dict(t=80, b=40, l=40, r=40)
    )

    return fig


# =============================================================================
# MULTI-METRIC DASHBOARD
# =============================================================================

def create_metrics_dashboard(
    metrics_data: Dict[str, Dict[str, Any]],
    variant_names: List[str]
) -> go.Figure:
    """
    Create a dashboard with multiple metric comparisons.

    Args:
        metrics_data: Dict of metric name -> {'values': [], 'ci': [], 'status': str}
        variant_names: Names of variants

    Returns:
        Plotly Figure with subplots
    """
    n_metrics = len(metrics_data)
    cols = min(2, n_metrics)
    rows = (n_metrics + 1) // 2

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=list(metrics_data.keys()),
        horizontal_spacing=0.12,
        vertical_spacing=0.15
    )

    for idx, (metric_name, data) in enumerate(metrics_data.items()):
        row = idx // cols + 1
        col = idx % cols + 1

        values = data.get('values', [])
        status = data.get('status', 'inconclusive')

        colors = [COLORS['control']] + [get_status_color(status)] * (len(variant_names) - 1)

        fig.add_trace(
            go.Bar(
                x=variant_names,
                y=values,
                marker_color=colors,
                text=[f"{v:.2f}" for v in values],
                textposition='outside',
                showlegend=False
            ),
            row=row,
            col=col
        )

    fig.update_layout(
        height=300 * rows,
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        margin=dict(t=60, b=40, l=60, r=40)
    )

    return fig


# =============================================================================
# TIMELINE / TREND CHART
# =============================================================================

def create_cumulative_chart(
    df: pd.DataFrame,
    metric: str,
    variant_column: str = 'variant_name',
    date_column: str = 'created_at',
    title: str = "Cumulative Performance Over Time"
) -> go.Figure:
    """
    Create a cumulative chart showing metric evolution over time.

    Args:
        df: DataFrame with session data
        metric: Metric to track
        variant_column: Column with variant names
        date_column: Column with dates
        title: Chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    for i, variant in enumerate(df[variant_column].unique()):
        variant_df = df[df[variant_column] == variant].sort_values(date_column)

        if metric in ['converted', 'task_completed']:
            # Cumulative rate
            variant_df['cumulative'] = variant_df[metric].expanding().mean() * 100
            y_label = f"Cumulative {metric.replace('_', ' ').title()} Rate (%)"
        else:
            # Cumulative mean
            variant_df['cumulative'] = variant_df[metric].expanding().mean()
            y_label = f"Cumulative {metric.replace('_', ' ').title()}"

        fig.add_trace(go.Scatter(
            x=list(range(1, len(variant_df) + 1)),
            y=variant_df['cumulative'],
            mode='lines',
            name=variant,
            line=dict(color=VARIANT_COLORS[i % len(VARIANT_COLORS)], width=2)
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=18, color=COLORS['text']),
            x=0.5
        ),
        xaxis=dict(
            title="Sample Number",
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        yaxis=dict(
            title=y_label,
            tickfont=dict(size=12),
            gridcolor=COLORS['grid']
        ),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        height=400,
        margin=dict(t=80, b=60, l=60, r=40)
    )

    return fig


# =============================================================================
# CLICK HEATMAP VISUALIZATION
# =============================================================================

def create_click_heatmap(
    click_data: pd.DataFrame,
    image_width: int = 800,
    image_height: int = 600,
    title: str = "Click Heatmap"
) -> go.Figure:
    """
    Create a heatmap visualization of click locations.

    Args:
        click_data: DataFrame with x, y, count columns
        image_width: Width of the design image
        image_height: Height of the design image
        title: Chart title

    Returns:
        Plotly Figure object
    """
    if click_data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No click data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS['text_muted'])
        )
        fig.update_layout(height=400, plot_bgcolor=COLORS['background'])
        return fig

    fig = go.Figure()

    fig.add_trace(go.Histogram2d(
        x=click_data['x'] * image_width,
        y=(1 - click_data['y']) * image_height,
        nbinsx=30,
        nbinsy=30,
        colorscale=[
            [0, 'rgba(255,255,255,0)'],
            [0.2, 'rgba(255,255,0,0.3)'],
            [0.5, 'rgba(255,165,0,0.5)'],
            [0.8, 'rgba(255,69,0,0.7)'],
            [1, 'rgba(255,0,0,0.9)']
        ],
        showscale=True,
        colorbar=dict(title="Clicks")
    ))

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=18, color=COLORS['text']), x=0.5),
        xaxis=dict(title="X Position", range=[0, image_width], showgrid=False),
        yaxis=dict(title="Y Position", range=[0, image_height], showgrid=False, scaleanchor="x"),
        plot_bgcolor='rgba(240,240,240,0.5)',
        paper_bgcolor='white',
        height=500,
        margin=dict(t=60, b=60, l=60, r=60)
    )

    return fig


def create_first_click_comparison(
    control_data: pd.DataFrame,
    treatment_data: pd.DataFrame,
    control_name: str = "Control",
    treatment_name: str = "Variant",
    title: str = "First Click Comparison"
) -> go.Figure:
    """Compare first click locations between variants."""
    fig = go.Figure()

    if not control_data.empty:
        fig.add_trace(go.Scatter(
            x=control_data['x'] * 100, y=(1 - control_data['y']) * 100,
            mode='markers', name=control_name,
            marker=dict(size=12, color=COLORS['control'], opacity=0.7, symbol='circle')
        ))

    if not treatment_data.empty:
        fig.add_trace(go.Scatter(
            x=treatment_data['x'] * 100, y=(1 - treatment_data['y']) * 100,
            mode='markers', name=treatment_name,
            marker=dict(size=12, color=COLORS['treatment'], opacity=0.7, symbol='diamond')
        ))

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=18, color=COLORS['text']), x=0.5),
        xaxis=dict(title="X Position (%)", range=[0, 100], gridcolor=COLORS['grid']),
        yaxis=dict(title="Y Position (%)", range=[0, 100], gridcolor=COLORS['grid']),
        plot_bgcolor=COLORS['background'],
        paper_bgcolor='white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
        height=500
    )

    return fig


def create_preference_pie_chart(preferences: Dict[str, int], title: str = "Design Preference") -> go.Figure:
    """Create a pie chart showing design preferences."""
    if not preferences:
        fig = go.Figure()
        fig.add_annotation(text="No preference data", x=0.5, y=0.5, showarrow=False)
        return fig

    labels = list(preferences.keys())
    values = list(preferences.values())
    colors = [COLORS['control']] + [COLORS['treatment']] * (len(labels) - 1)

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.4,
        marker_colors=colors[:len(labels)],
        textinfo='label+percent', textfont=dict(size=14)
    )])

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=18, color=COLORS['text']), x=0.5),
        paper_bgcolor='white',
        height=400
    )

    return fig
