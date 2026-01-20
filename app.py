"""
UX A/B Testing Platform - Simplified 3-Step Wizard

A simple tool for UX researchers to run A/B tests in under 5 minutes.
"""

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import io
import base64

import database as db
import statistics as stats
import sample_size as ss
import visualizations as viz

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="A/B Test",
    page_icon="🧪",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Clean, minimal CSS
st.markdown("""
<style>
    .main > div { max-width: 900px; margin: auto; }
    .stProgress > div > div { background-color: #6366f1; }
    .big-verdict { font-size: 2em; font-weight: bold; text-align: center; padding: 30px; border-radius: 15px; margin: 20px 0; }
    .winner { background-color: #dcfce7; color: #166534; }
    .loser { background-color: #fee2e2; color: #991b1b; }
    .inconclusive { background-color: #fef3c7; color: #92400e; }
    .step-header { font-size: 1.5em; font-weight: 600; margin-bottom: 10px; }
    .metric-card { background: #f8fafc; padding: 20px; border-radius: 10px; text-align: center; }
    div[data-testid="stSidebar"] { display: none; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_or_create_experiment():
    """Get current experiment or create new one."""
    if 'experiment_id' not in st.session_state:
        experiments = db.get_all_experiments()
        if experiments:
            st.session_state['experiment_id'] = experiments[0]['id']
        else:
            return None
    return db.get_experiment(st.session_state['experiment_id'])


def calculate_sample_size(baseline_rate: float, effect: float) -> int:
    """Quick sample size calculation with sensible defaults."""
    result = ss.sample_size_proportion(
        baseline_rate=baseline_rate,
        minimum_detectable_effect=effect,
        confidence_level=0.95,
        power=0.80
    )
    return result.sample_size_per_variant


def get_verdict(p_value: float, effect_direction: str, metric_name: str, total_participants: int = 0) -> dict:
    """Get simple verdict based on results."""
    # Check for very small sample sizes first
    if total_participants < 10:
        return {
            "text": "Too early to tell",
            "subtext": "Results are inconclusive - consider testing more participants for reliable results.",
            "class": "inconclusive"
        }

    if p_value < 0.05:
        if effect_direction == "better":
            return {
                "text": f"Design B wins! 🎉",
                "subtext": f"B has significantly better {metric_name}",
                "class": "winner"
            }
        else:
            return {
                "text": f"Design A wins! 🎉",
                "subtext": f"A has significantly better {metric_name}",
                "class": "winner"
            }
    elif p_value < 0.10:
        return {
            "text": "Leaning toward a winner...",
            "subtext": "Results are inconclusive - consider testing more participants to confirm.",
            "class": "inconclusive"
        }
    else:
        return {
            "text": "No clear winner",
            "subtext": "Results are inconclusive - consider testing more participants or designs may perform similarly.",
            "class": "inconclusive"
        }


def display_image_from_bytes(data: bytes, width: int = 300):
    """Display image from bytes."""
    if data:
        try:
            image = Image.open(io.BytesIO(data))
            st.image(image, width=width)
        except Exception:
            st.info("Preview not available")


# =============================================================================
# STEP 1: SETUP
# =============================================================================

def render_step1_setup():
    """Render the setup step."""
    st.markdown('<p class="step-header">Step 1: Set Up Your Test</p>', unsafe_allow_html=True)

    # Experiment name
    exp_name = st.text_input(
        "What are you testing?",
        placeholder="e.g., New checkout flow, Homepage redesign",
        key="exp_name"
    )

    hypothesis = st.text_input(
        "Your hypothesis (optional)",
        placeholder="e.g., The new design will increase signups by 20%",
        key="hypothesis"
    )

    st.markdown("---")

    # Design uploads side by side
    st.markdown("**Upload your designs**")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Design A** (Current)")
        design_a = st.file_uploader(
            "Upload Design A",
            type=['png', 'jpg', 'jpeg'],
            key="design_a",
            label_visibility="collapsed"
        )
        if design_a:
            st.image(design_a, width=300)
        else:
            st.info("Drop image here")

    with col2:
        st.markdown("**Design B** (New)")
        design_b = st.file_uploader(
            "Upload Design B",
            type=['png', 'jpg', 'jpeg'],
            key="design_b",
            label_visibility="collapsed"
        )
        if design_b:
            st.image(design_b, width=300)
        else:
            st.info("Drop image here")

    st.markdown("---")

    # Simple metric selection
    st.markdown("**What do you want to measure?**")
    metric = st.selectbox(
        "Primary metric",
        options=[
            "Conversion rate (% who completed goal)",
            "Task completion (% who finished task)",
            "Time on task (seconds)",
            "Satisfaction score (1-7 rating)"
        ],
        label_visibility="collapsed"
    )

    # Map to metric key
    metric_map = {
        "Conversion rate (% who completed goal)": "conversion",
        "Task completion (% who finished task)": "completion",
        "Time on task (seconds)": "time",
        "Satisfaction score (1-7 rating)": "satisfaction"
    }
    selected_metric = metric_map[metric]

    st.markdown("---")

    # Create experiment button
    if st.button("Start Test →", type="primary", use_container_width=True):
        if not exp_name:
            st.error("Please enter a name for your test")
            return

        # Create experiment
        exp_id = db.create_experiment(
            name=exp_name,
            hypothesis=hypothesis,
            confidence_level=0.95,
            primary_metric=selected_metric
        )

        # Create variants
        variant_a_id = db.create_variant(exp_id, "Design A", "Current design", is_control=True)
        variant_b_id = db.create_variant(exp_id, "Design B", "New design", is_control=False)

        # Save designs if uploaded
        if design_a:
            db.save_design_file(
                variant_id=variant_a_id,
                filename=design_a.name,
                file_data=design_a.read(),
                file_type=design_a.type
            )

        if design_b:
            design_b.seek(0)  # Reset file pointer
            db.save_design_file(
                variant_id=variant_b_id,
                filename=design_b.name,
                file_data=design_b.read(),
                file_type=design_b.type
            )

        st.session_state['experiment_id'] = exp_id
        st.session_state['step'] = 2
        st.session_state['metric'] = selected_metric
        st.rerun()


# =============================================================================
# STEP 2: COLLECT DATA
# =============================================================================

def render_step2_collect():
    """Render the data collection step."""
    experiment = get_or_create_experiment()
    if not experiment:
        st.session_state['step'] = 1
        st.rerun()
        return

    st.markdown('<p class="step-header">Step 2: Enter Your Results</p>', unsafe_allow_html=True)

    variants = db.get_variants(experiment['id'])
    variant_map = {v['name']: v['id'] for v in variants}

    metric = st.session_state.get('metric', experiment.get('primary_metric', 'conversion'))

    # Show existing participants first
    render_participants_table(experiment, metric)

    st.markdown("---")

    # Data entry method
    entry_method = st.radio(
        "How do you want to add data?",
        ["Enter one at a time", "Upload CSV"],
        horizontal=True,
        key="entry_method_radio"
    )

    if entry_method == "Enter one at a time":
        render_manual_entry_simple(experiment, variant_map, metric)
    else:
        render_csv_upload_simple(experiment, variant_map, metric)

    st.markdown("---")

    # Navigation
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to Setup", key="back_to_setup_btn"):
            st.session_state['step'] = 1
            st.rerun()
    with col2:
        if st.button("See Results →", type="primary", key="see_results_btn"):
            st.session_state['step'] = 3
            st.rerun()


def render_participants_table(experiment, metric):
    """Show table of entered participants."""
    sessions = db.get_sessions(experiment['id'])

    if not sessions:
        st.info("No participants added yet. Add your first participant below.")
        return

    st.markdown(f"**Participants entered: {len(sessions)}**")

    # Build display data
    display_data = []
    for s in sessions:
        row = {
            'Variant': s['variant_name'],
        }
        if metric in ['conversion', 'completion']:
            row['Result'] = 'Yes' if s.get('converted') else 'No'
        elif metric == 'time':
            row['Time (s)'] = f"{s.get('time_on_task', 0):.1f}" if s.get('time_on_task') else '-'
        else:  # satisfaction
            row['Rating'] = f"{s.get('satisfaction_rating', 0):.0f}/7" if s.get('satisfaction_rating') else '-'
        display_data.append(row)

    df = pd.DataFrame(display_data)

    # Show summary counts
    col1, col2 = st.columns(2)
    with col1:
        count_a = len([s for s in sessions if s['variant_name'] == 'Design A'])
        st.metric("Design A", f"{count_a} participants")
    with col2:
        count_b = len([s for s in sessions if s['variant_name'] == 'Design B'])
        st.metric("Design B", f"{count_b} participants")

    # Show the table
    with st.expander(f"View all {len(sessions)} participants", expanded=False):
        st.dataframe(df, hide_index=True, use_container_width=True)


def render_manual_entry_simple(experiment, variant_map, metric):
    """Simple manual data entry using a form."""
    st.markdown("**Add a participant**")

    with st.form(key="add_participant_form", clear_on_submit=True):
        col1, col2 = st.columns(2)

        with col1:
            variant = st.selectbox(
                "Which design?",
                ["Design A", "Design B"],
                key="variant_select"
            )

        with col2:
            if metric == "conversion":
                result = st.selectbox(
                    "Did they convert?",
                    ["Yes", "No"],
                    key="result_select"
                )
                converted = result == "Yes"
                value = None
            elif metric == "completion":
                result = st.selectbox(
                    "Did they complete the task?",
                    ["Yes", "No"],
                    key="result_select"
                )
                converted = result == "Yes"
                value = None
            elif metric == "time":
                value = st.number_input(
                    "Time (seconds)",
                    min_value=0.0,
                    value=30.0,
                    step=1.0,
                    key="time_input"
                )
                converted = None
            else:  # satisfaction
                value = st.slider(
                    "Satisfaction (1-7)",
                    min_value=1,
                    max_value=7,
                    value=4,
                    key="satisfaction_slider"
                )
                converted = None

        submitted = st.form_submit_button("Add Participant", use_container_width=True, type="primary")

        if submitted:
            if variant not in variant_map:
                st.error(f"Invalid variant: {variant}")
            else:
                variant_id = variant_map[variant]

                db.create_session(
                    experiment_id=experiment['id'],
                    variant_id=variant_id,
                    converted=converted,
                    task_completed=converted,
                    time_on_task=value if metric == "time" else None,
                    satisfaction_rating=value if metric == "satisfaction" else None
                )
                st.success(f"Added participant to {variant}!")
                st.rerun()


def render_csv_upload_simple(experiment, variant_map, metric):
    """Simple CSV upload."""
    st.markdown("**Upload your data**")

    # Show expected format
    if metric in ["conversion", "completion"]:
        example = pd.DataFrame({
            'variant': ['Design A', 'Design A', 'Design B', 'Design B'],
            'success': [1, 0, 1, 1]
        })
        st.caption("Expected columns: `variant` (Design A or Design B), `success` (1 or 0)")
    elif metric == "time":
        example = pd.DataFrame({
            'variant': ['Design A', 'Design A', 'Design B', 'Design B'],
            'time': [45.2, 38.1, 32.5, 29.8]
        })
        st.caption("Expected columns: `variant`, `time` (in seconds)")
    else:
        example = pd.DataFrame({
            'variant': ['Design A', 'Design A', 'Design B', 'Design B'],
            'rating': [5, 4, 6, 6]
        })
        st.caption("Expected columns: `variant`, `rating` (1-7)")

    with st.expander("View example format"):
        st.dataframe(example, hide_index=True)

    uploaded = st.file_uploader("Upload CSV", type=['csv'], key="csv_uploader")

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            df.columns = df.columns.str.strip().str.lower()

            st.dataframe(df.head(), hide_index=True)

            if st.button("Import Data", type="primary", key="import_csv_btn"):
                count = 0
                skipped = 0
                for _, row in df.iterrows():
                    variant_name = row.get('variant', '')
                    if variant_name not in variant_map:
                        skipped += 1
                        continue

                    variant_id = variant_map[variant_name]

                    if metric in ["conversion", "completion"]:
                        success = row.get('success', row.get('converted', 0))
                        db.create_session(
                            experiment_id=experiment['id'],
                            variant_id=variant_id,
                            converted=bool(success),
                            task_completed=bool(success)
                        )
                    elif metric == "time":
                        time_val = row.get('time', row.get('time_on_task', 0))
                        db.create_session(
                            experiment_id=experiment['id'],
                            variant_id=variant_id,
                            time_on_task=float(time_val)
                        )
                    else:  # satisfaction
                        rating = row.get('rating', row.get('satisfaction', 4))
                        db.create_session(
                            experiment_id=experiment['id'],
                            variant_id=variant_id,
                            satisfaction_rating=float(rating)
                        )
                    count += 1

                if skipped > 0:
                    st.warning(f"Imported {count} participants. Skipped {skipped} rows with invalid variant names.")
                else:
                    st.success(f"Imported {count} participants!")
                st.rerun()

        except Exception as e:
            st.error(f"Error reading file: {e}")


# =============================================================================
# STEP 3: RESULTS
# =============================================================================

def render_step3_results():
    """Render the results step."""
    experiment = get_or_create_experiment()
    if not experiment:
        st.session_state['step'] = 1
        st.rerun()
        return

    st.markdown('<p class="step-header">Step 3: Your Results</p>', unsafe_allow_html=True)

    sessions_df = db.get_sessions_dataframe(experiment['id'])
    summary = db.get_variant_summary(experiment['id'])

    if sessions_df.empty:
        st.markdown('''
            <div class="big-verdict inconclusive">
                No data yet<br>
                <small style="font-size: 0.5em; font-weight: normal;">Add some participants to see results</small>
            </div>
        ''', unsafe_allow_html=True)
        if st.button("← Add Data", type="primary", use_container_width=True):
            st.session_state['step'] = 2
            st.rerun()
        return

    if len(summary) < 2:
        st.markdown('''
            <div class="big-verdict inconclusive">
                Need data for both designs<br>
                <small style="font-size: 0.5em; font-weight: normal;">Add participants for the missing design to compare results</small>
            </div>
        ''', unsafe_allow_html=True)
        if st.button("← Add Data", type="primary", use_container_width=True):
            st.session_state['step'] = 2
            st.rerun()
        return

    metric = st.session_state.get('metric', experiment.get('primary_metric', 'conversion'))

    # Get data for each variant
    design_a = summary[summary['variant_name'] == 'Design A'].iloc[0] if 'Design A' in summary['variant_name'].values else None
    design_b = summary[summary['variant_name'] == 'Design B'].iloc[0] if 'Design B' in summary['variant_name'].values else None

    if design_a is None or design_b is None:
        st.error("Missing variant data")
        return

    # Calculate results based on metric
    if metric in ["conversion", "completion"]:
        rate_a = design_a['conversion_rate']
        rate_b = design_b['conversion_rate']
        n_a = int(design_a['sample_size'])
        n_b = int(design_b['sample_size'])
        success_a = int(design_a['conversions'])
        success_b = int(design_b['conversions'])

        # Run chi-square test
        result = stats.chi_square_test(
            success_b, n_b,  # Treatment
            success_a, n_a,  # Control
            0.95,
            "conversion"
        )

        p_value = result.p_value
        effect_direction = "better" if rate_b > rate_a else "worse"
        diff_pct = ((rate_b - rate_a) / rate_a * 100) if rate_a > 0 else 0

        metric_label = "Conversion Rate" if metric == "conversion" else "Completion Rate"
        value_a = f"{rate_a:.1%}"
        value_b = f"{rate_b:.1%}"

    elif metric == "time":
        time_a = sessions_df[sessions_df['variant_name'] == 'Design A']['time_on_task'].dropna()
        time_b = sessions_df[sessions_df['variant_name'] == 'Design B']['time_on_task'].dropna()

        mean_a = time_a.mean() if len(time_a) > 0 else 0
        mean_b = time_b.mean() if len(time_b) > 0 else 0

        # Run t-test if we have enough data, otherwise use placeholder p-value
        if len(time_a) >= 2 and len(time_b) >= 2:
            result = stats.independent_t_test(time_b.values, time_a.values, 0.95, "time", higher_is_better=False)
            p_value = result.p_value
        else:
            p_value = 1.0  # Not enough data for statistical test

        effect_direction = "better" if mean_b < mean_a else "worse"  # Lower time is better
        diff_pct = ((mean_a - mean_b) / mean_a * 100) if mean_a > 0 else 0

        metric_label = "Time on Task"
        value_a = f"{mean_a:.1f}s" if mean_a > 0 else "N/A"
        value_b = f"{mean_b:.1f}s" if mean_b > 0 else "N/A"
        rate_a, rate_b = mean_a, mean_b

    else:  # satisfaction
        sat_a = sessions_df[sessions_df['variant_name'] == 'Design A']['satisfaction_rating'].dropna()
        sat_b = sessions_df[sessions_df['variant_name'] == 'Design B']['satisfaction_rating'].dropna()

        mean_a = sat_a.mean() if len(sat_a) > 0 else 0
        mean_b = sat_b.mean() if len(sat_b) > 0 else 0

        # Run t-test if we have enough data, otherwise use placeholder p-value
        if len(sat_a) >= 2 and len(sat_b) >= 2:
            result = stats.independent_t_test(sat_b.values, sat_a.values, 0.95, "satisfaction", higher_is_better=True)
            p_value = result.p_value
        else:
            p_value = 1.0  # Not enough data for statistical test

        effect_direction = "better" if mean_b > mean_a else "worse"
        diff_pct = ((mean_b - mean_a) / mean_a * 100) if mean_a > 0 else 0

        metric_label = "Satisfaction Score"
        value_a = f"{mean_a:.1f}/7" if mean_a > 0 else "N/A"
        value_b = f"{mean_b:.1f}/7" if mean_b > 0 else "N/A"
        rate_a, rate_b = mean_a, mean_b

    # Calculate total participants
    total_participants = int(design_a['sample_size']) + int(design_b['sample_size'])

    # Big verdict
    verdict = get_verdict(p_value, effect_direction, metric_label.lower(), total_participants)
    st.markdown(f'''
        <div class="big-verdict {verdict["class"]}">
            {verdict["text"]}<br>
            <small style="font-size: 0.5em; font-weight: normal;">{verdict["subtext"]}</small>
        </div>
    ''', unsafe_allow_html=True)

    # Key numbers
    st.markdown("### Key Numbers")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f'''
            <div class="metric-card">
                <div style="font-size: 2em; font-weight: bold;">{value_a}</div>
                <div>Design A</div>
            </div>
        ''', unsafe_allow_html=True)

    with col2:
        st.markdown(f'''
            <div class="metric-card">
                <div style="font-size: 2em; font-weight: bold;">{value_b}</div>
                <div>Design B</div>
            </div>
        ''', unsafe_allow_html=True)

    with col3:
        sign = "+" if diff_pct > 0 else ""
        conf_text = "95% confident" if p_value < 0.05 else f"p = {p_value:.2f}"
        st.markdown(f'''
            <div class="metric-card">
                <div style="font-size: 2em; font-weight: bold;">{sign}{diff_pct:.0f}%</div>
                <div>Difference ({conf_text})</div>
            </div>
        ''', unsafe_allow_html=True)

    st.markdown("---")

    # Simple bar chart
    st.markdown("### Comparison")

    import plotly.graph_objects as go

    fig = go.Figure()

    colors = ['#6366f1', '#8b5cf6']

    fig.add_trace(go.Bar(
        x=['Design A', 'Design B'],
        y=[rate_a * 100 if metric in ["conversion", "completion"] else rate_a,
           rate_b * 100 if metric in ["conversion", "completion"] else rate_b],
        marker_color=colors,
        text=[value_a, value_b],
        textposition='outside',
        textfont=dict(size=16)
    ))

    y_title = f"{metric_label} (%)" if metric in ["conversion", "completion"] else metric_label

    fig.update_layout(
        yaxis_title=y_title,
        showlegend=False,
        height=350,
        margin=dict(t=40, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(gridcolor='#e5e7eb')
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Actions
    col1, col2 = st.columns(2)

    with col1:
        if st.button("← Add More Data"):
            st.session_state['step'] = 2
            st.rerun()

    with col2:
        # Generate simple report
        report = f"""A/B Test Results: {experiment['name']}

Hypothesis: {experiment.get('hypothesis', 'Not specified')}

Results:
- Design A: {value_a}
- Design B: {value_b}
- Difference: {sign}{diff_pct:.0f}%
- Statistical confidence: {conf_text}

Verdict: {verdict['text']}
{verdict['subtext']}

Participants tested: {int(design_a['sample_size'])} (A) + {int(design_b['sample_size'])} (B) = {int(design_a['sample_size'] + design_b['sample_size'])} total
"""
        st.download_button(
            "Download Report",
            report,
            file_name=f"ab_test_{experiment['name'].replace(' ', '_')}.txt",
            use_container_width=True
        )

    st.markdown("---")

    # Start new test
    if st.button("Start New Test", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.session_state['step'] = 1
        st.rerun()


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    """Main application."""
    db.init_database()

    st.title("🧪 A/B Test")

    # Initialize step
    if 'step' not in st.session_state:
        st.session_state['step'] = 1

    # Show step indicator
    step = st.session_state['step']
    steps = ["1. Setup", "2. Collect", "3. Results"]

    cols = st.columns(3)
    for i, (col, label) in enumerate(zip(cols, steps)):
        with col:
            if i + 1 < step:
                st.markdown(f"✓ ~~{label}~~")
            elif i + 1 == step:
                st.markdown(f"**→ {label}**")
            else:
                st.markdown(f"○ {label}")

    st.markdown("---")

    # Render current step
    if step == 1:
        render_step1_setup()
    elif step == 2:
        render_step2_collect()
    else:
        render_step3_results()


if __name__ == "__main__":
    main()
