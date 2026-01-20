"""
Design Comparison Module for AB Testing Platform

Provides UI components for:
- Uploading and displaying design files
- Side-by-side comparison
- Click tracking and heatmaps
- Participant feedback collection
- Visual metrics analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict, List, Any, Optional, Tuple
import random
import time

import database as db
import visualizations as viz


# =============================================================================
# DESIGN FILE HANDLING
# =============================================================================

def get_image_base64(image_data: bytes) -> str:
    """Convert image bytes to base64 for HTML embedding."""
    return base64.b64encode(image_data).decode()


def display_design_image(
    design_file: Dict[str, Any],
    width: int = 400,
    caption: str = None
) -> None:
    """
    Display a design image from the database.

    Args:
        design_file: Design file dictionary from database
        width: Display width in pixels
        caption: Optional caption
    """
    if not design_file or not design_file.get('file_data'):
        st.info("No design uploaded")
        return

    file_type = design_file.get('file_type', '')

    if file_type.startswith('image/'):
        image = Image.open(io.BytesIO(design_file['file_data']))
        st.image(image, width=width, caption=caption)
    elif file_type == 'application/pdf':
        st.warning("PDF preview not available. Download to view.")
        st.download_button(
            "Download PDF",
            design_file['file_data'],
            file_name=design_file.get('filename', 'design.pdf'),
            mime='application/pdf'
        )
    else:
        st.error(f"Unsupported file type: {file_type}")


def render_design_upload(variant_id: int, variant_name: str) -> None:
    """
    Render the design upload interface for a variant.

    Args:
        variant_id: Database ID of the variant
        variant_name: Display name of the variant
    """
    st.subheader(f"Upload Design for {variant_name}")

    # Check for existing design
    existing = db.get_design_file(variant_id)

    if existing:
        st.success(f"Current design: {existing['filename']} (v{existing['version']})")
        display_design_image(existing, width=300)

        # Show version history
        versions = db.get_design_file_versions(variant_id)
        if len(versions) > 1:
            with st.expander("Version History"):
                for v in versions:
                    status = "✓ Active" if v['is_active'] else ""
                    st.text(f"v{v['version']}: {v['filename']} - {v['created_at'][:10]} {status}")

    # Upload new design
    uploaded_file = st.file_uploader(
        f"Upload new design for {variant_name}",
        type=['png', 'jpg', 'jpeg', 'pdf'],
        key=f"upload_{variant_id}"
    )

    if uploaded_file:
        col1, col2 = st.columns(2)

        with col1:
            label = st.text_input(
                "Design Label (optional)",
                key=f"label_{variant_id}",
                placeholder="e.g., Homepage v2, Checkout redesign"
            )

        with col2:
            if st.button(f"Save Design", key=f"save_{variant_id}", type="primary"):
                file_data = uploaded_file.read()
                file_type = uploaded_file.type

                db.save_design_file(
                    variant_id=variant_id,
                    filename=uploaded_file.name,
                    file_data=file_data,
                    file_type=file_type,
                    label=label
                )
                st.success("Design uploaded successfully!")
                st.rerun()


# =============================================================================
# SIDE-BY-SIDE COMPARISON
# =============================================================================

def render_side_by_side_comparison(experiment_id: int) -> None:
    """
    Render side-by-side design comparison view.

    Args:
        experiment_id: ID of the experiment
    """
    st.subheader("Side-by-Side Design Comparison")

    variants = db.get_variants(experiment_id)

    if len(variants) < 2:
        st.warning("Need at least 2 variants for comparison.")
        return

    # Get designs for all variants
    designs = {}
    for v in variants:
        design = db.get_design_file(v['id'])
        if design:
            designs[v['name']] = {
                'variant_id': v['id'],
                'design': design,
                'is_control': v['is_control']
            }

    if len(designs) < 2:
        st.info("Upload designs for at least 2 variants to compare them.")
        return

    # Create columns for comparison
    variant_names = list(designs.keys())
    cols = st.columns(len(variant_names))

    for i, (name, data) in enumerate(designs.items()):
        with cols[i]:
            badge = "🎯 Control" if data['is_control'] else "🔬 Variant"
            st.markdown(f"**{badge}: {name}**")

            design = data['design']
            if design.get('label'):
                st.caption(design['label'])

            display_design_image(design, width=350)

            # Show quick stats if available
            summary = db.get_variant_summary(experiment_id)
            if not summary.empty:
                variant_stats = summary[summary['variant_name'] == name]
                if not variant_stats.empty:
                    row = variant_stats.iloc[0]
                    st.metric("Sessions", int(row['sample_size']))
                    if row['conversion_rate'] > 0:
                        st.metric("Conversion", f"{row['conversion_rate']:.1%}")


def render_comparison_with_metrics(experiment_id: int) -> None:
    """
    Render design comparison with metrics overlay.

    Args:
        experiment_id: ID of the experiment
    """
    st.subheader("Design Comparison with Metrics")

    variants = db.get_variants(experiment_id)
    summary = db.get_variant_summary(experiment_id)

    if summary.empty:
        st.info("No data collected yet. Add sessions to see metrics.")
        return

    # Metric selector
    available_metrics = []
    if 'conversion_rate' in summary.columns and summary['conversion_rate'].notna().any():
        available_metrics.append(('Conversion Rate', 'conversion_rate', True))
    if 'completion_rate' in summary.columns and summary['completion_rate'].notna().any():
        available_metrics.append(('Completion Rate', 'completion_rate', True))
    if 'avg_time_on_task' in summary.columns and summary['avg_time_on_task'].notna().any():
        available_metrics.append(('Avg Time on Task', 'avg_time_on_task', False))
    if 'avg_sus_score' in summary.columns and summary['avg_sus_score'].notna().any():
        available_metrics.append(('Avg SUS Score', 'avg_sus_score', False))

    if not available_metrics:
        st.info("No metrics available yet.")
        return

    selected_metric = st.selectbox(
        "Select Metric to Display",
        options=[m[0] for m in available_metrics]
    )

    metric_info = next(m for m in available_metrics if m[0] == selected_metric)
    metric_col = metric_info[1]
    is_percentage = metric_info[2]

    # Display comparison
    cols = st.columns(len(variants))

    for i, variant in enumerate(variants):
        with cols[i]:
            v_name = variant['name']
            v_stats = summary[summary['variant_name'] == v_name]

            if v_stats.empty:
                st.markdown(f"**{v_name}**")
                st.info("No data")
                continue

            row = v_stats.iloc[0]
            value = row[metric_col]

            # Determine if winning/losing
            is_control = variant['is_control']
            badge = "🎯" if is_control else "🔬"

            st.markdown(f"**{badge} {v_name}**")

            # Display design thumbnail
            design = db.get_design_file(variant['id'])
            if design:
                display_design_image(design, width=250)

            # Display metric
            if pd.notna(value):
                if is_percentage:
                    st.metric(selected_metric, f"{value:.1%}")
                else:
                    st.metric(selected_metric, f"{value:.1f}")

                # Show relative difference from control
                if not is_control:
                    control_row = summary[summary['is_control'] == 1]
                    if not control_row.empty:
                        control_val = control_row.iloc[0][metric_col]
                        if control_val and control_val != 0:
                            diff_pct = (value - control_val) / control_val * 100
                            delta_color = "normal" if diff_pct >= 0 else "inverse"
                            st.caption(f"{diff_pct:+.1f}% vs control")


# =============================================================================
# PARTICIPANT VIEW
# =============================================================================

def render_participant_view(experiment_id: int) -> None:
    """
    Render the participant testing view for collecting feedback.

    Args:
        experiment_id: ID of the experiment
    """
    st.title("Design Evaluation")

    experiment = db.get_experiment(experiment_id)
    variants = db.get_variants(experiment_id)

    # Filter variants with designs
    variants_with_designs = []
    for v in variants:
        design = db.get_design_file(v['id'])
        if design:
            variants_with_designs.append({'variant': v, 'design': design})

    if len(variants_with_designs) < 1:
        st.error("No designs available for testing.")
        return

    # Initialize session state
    if 'participant_variant' not in st.session_state:
        # Randomly assign variant
        selected = random.choice(variants_with_designs)
        st.session_state['participant_variant'] = selected
        st.session_state['start_time'] = time.time()
        st.session_state['clicks'] = []
        st.session_state['feedback_submitted'] = False

    variant_data = st.session_state['participant_variant']
    variant = variant_data['variant']
    design = variant_data['design']

    if st.session_state.get('feedback_submitted'):
        st.success("Thank you for your feedback!")
        if st.button("Evaluate Another Design"):
            for key in ['participant_variant', 'start_time', 'clicks', 'feedback_submitted', 'current_session_id']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
        return

    st.markdown(f"### Please evaluate this design")
    st.caption("Click on the design to indicate areas of interest, then provide your feedback below.")

    # Display design with click tracking placeholder
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("**Design Preview:**")
        display_design_image(design, width=600)

        # Simulated click input (in real app, would use JS for actual click tracking)
        st.markdown("---")
        st.markdown("**Record your first click location:**")
        click_col1, click_col2 = st.columns(2)
        with click_col1:
            click_x = st.slider("X position (%)", 0, 100, 50, key="click_x")
        with click_col2:
            click_y = st.slider("Y position (%)", 0, 100, 50, key="click_y")

    with col2:
        st.markdown("**Quick Ratings:**")

        aesthetic = st.slider(
            "Visual Appeal",
            1, 7, 4,
            help="1 = Not appealing, 7 = Very appealing"
        )

        clarity = st.slider(
            "Clarity",
            1, 7, 4,
            help="1 = Confusing, 7 = Very clear"
        )

        ease = st.slider(
            "Ease of Use (expected)",
            1, 7, 4,
            help="1 = Difficult, 7 = Very easy"
        )

        preference = st.radio(
            "Would you prefer this design?",
            ["Yes", "No", "Neutral"]
        )

    # Task completion
    st.markdown("---")
    st.markdown("**Task Completion:**")

    col_a, col_b = st.columns(2)
    with col_a:
        task_completed = st.checkbox("I was able to find what I was looking for")
    with col_b:
        converted = st.checkbox("I would take the desired action (sign up, purchase, etc.)")

    # Comments
    comments = st.text_area(
        "Additional comments (optional)",
        placeholder="What did you like or dislike about this design?"
    )

    # Submit
    if st.button("Submit Feedback", type="primary"):
        elapsed_time = time.time() - st.session_state['start_time']

        # Create session
        session_id = db.create_session(
            experiment_id=experiment_id,
            variant_id=variant['id'],
            converted=converted,
            task_completed=task_completed,
            time_on_task=elapsed_time,
            satisfaction_rating=aesthetic,
            notes=comments
        )

        st.session_state['current_session_id'] = session_id

        # Record click event
        db.record_click_event(
            session_id=session_id,
            variant_id=variant['id'],
            x=click_x / 100,
            y=click_y / 100,
            click_order=1,
            time_from_start=elapsed_time / 2  # Approximate
        )

        # Record visual feedback
        db.record_visual_feedback(
            session_id=session_id,
            variant_id=variant['id'],
            feedback_type='aesthetic',
            rating=aesthetic
        )
        db.record_visual_feedback(
            session_id=session_id,
            variant_id=variant['id'],
            feedback_type='clarity',
            rating=clarity
        )
        db.record_visual_feedback(
            session_id=session_id,
            variant_id=variant['id'],
            feedback_type='ease_of_use',
            rating=ease
        )
        db.record_visual_feedback(
            session_id=session_id,
            variant_id=variant['id'],
            feedback_type='preference',
            rating=1 if preference == "Yes" else (0 if preference == "No" else 0.5),
            comment=preference
        )

        st.session_state['feedback_submitted'] = True
        st.rerun()


# =============================================================================
# HEATMAP ANALYSIS
# =============================================================================

def render_heatmap_analysis(experiment_id: int) -> None:
    """
    Render heatmap analysis for click tracking data.

    Args:
        experiment_id: ID of the experiment
    """
    st.subheader("Click Heatmap Analysis")

    variants = db.get_variants(experiment_id)

    if not variants:
        st.info("No variants found.")
        return

    # Variant selector
    variant_names = [v['name'] for v in variants]
    selected_variant = st.selectbox("Select Variant", variant_names)

    variant = next(v for v in variants if v['name'] == selected_variant)
    variant_id = variant['id']

    # Get click data
    heatmap_data = db.get_click_heatmap_data(variant_id)

    if heatmap_data.empty:
        st.info("No click data collected yet for this variant.")
        st.caption("Use the Participant View to collect click data from testers.")
        return

    # Display design with heatmap overlay info
    col1, col2 = st.columns([2, 1])

    with col1:
        design = db.get_design_file(variant_id)
        if design:
            st.markdown("**Design:**")
            display_design_image(design, width=400)

        # Heatmap visualization
        st.markdown("**Click Heatmap:**")
        fig = viz.create_click_heatmap(heatmap_data)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Click Statistics:**")

        total_clicks = len(db.get_click_events(variant_id))
        st.metric("Total Clicks Recorded", total_clicks)

        # First click analysis
        first_clicks = db.get_first_click_data(variant_id)
        if not first_clicks.empty:
            st.markdown("**First Click Analysis:**")
            avg_x = first_clicks['x'].mean() * 100
            avg_y = first_clicks['y'].mean() * 100
            st.caption(f"Average first click: ({avg_x:.0f}%, {avg_y:.0f}%)")

            if first_clicks['time'].notna().any():
                avg_time = first_clicks['time'].mean()
                st.caption(f"Avg time to first click: {avg_time:.1f}s")

    # Compare first clicks between variants
    st.markdown("---")
    st.markdown("**First Click Comparison (All Variants):**")

    comparison_data = {}
    for v in variants:
        fc_data = db.get_first_click_data(v['id'])
        if not fc_data.empty:
            comparison_data[v['name']] = fc_data

    if len(comparison_data) >= 2:
        names = list(comparison_data.keys())
        control_name = next((v['name'] for v in variants if v['is_control']), names[0])
        treatment_name = next((n for n in names if n != control_name), names[1])

        fig = viz.create_first_click_comparison(
            comparison_data.get(control_name, pd.DataFrame()),
            comparison_data.get(treatment_name, pd.DataFrame()),
            control_name,
            treatment_name
        )
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# VISUAL FEEDBACK ANALYSIS
# =============================================================================

def render_visual_feedback_analysis(experiment_id: int) -> None:
    """
    Render analysis of visual feedback ratings.

    Args:
        experiment_id: ID of the experiment
    """
    st.subheader("Visual Feedback Analysis")

    feedback_summary = db.get_visual_feedback_summary(experiment_id)

    if feedback_summary.empty or feedback_summary['feedback_type'].isna().all():
        st.info("No visual feedback collected yet.")
        st.caption("Use the Participant View to collect feedback from testers.")
        return

    # Filter out null feedback types
    feedback_summary = feedback_summary[feedback_summary['feedback_type'].notna()]

    # Feedback type selector
    feedback_types = feedback_summary['feedback_type'].unique().tolist()

    tabs = st.tabs([ft.replace('_', ' ').title() for ft in feedback_types])

    for i, ft in enumerate(feedback_types):
        with tabs[i]:
            ft_data = feedback_summary[feedback_summary['feedback_type'] == ft]

            if ft_data.empty:
                st.info(f"No {ft} feedback yet.")
                continue

            col1, col2 = st.columns([2, 1])

            with col1:
                # Bar chart comparison
                fig = viz.create_visual_feedback_comparison(
                    ft_data,
                    ft,
                    f"{ft.replace('_', ' ').title()} Rating Comparison"
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("**Summary Statistics:**")
                for _, row in ft_data.iterrows():
                    st.markdown(f"**{row['variant_name']}**")
                    if pd.notna(row['avg_rating']):
                        st.caption(f"Avg: {row['avg_rating']:.2f}")
                        st.caption(f"Responses: {int(row['response_count'])}")
                    st.markdown("---")

    # Preference analysis
    st.markdown("---")
    st.markdown("**Design Preference Distribution:**")

    pref_data = feedback_summary[feedback_summary['feedback_type'] == 'preference']
    if not pref_data.empty:
        preferences = {}
        for _, row in pref_data.iterrows():
            # Count "yes" preferences (rating = 1)
            count = int(row['response_count'] * row['avg_rating']) if pd.notna(row['avg_rating']) else 0
            preferences[row['variant_name']] = count

        if any(preferences.values()):
            fig = viz.create_preference_pie_chart(preferences)
            st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# MAIN DESIGN TAB RENDERER
# =============================================================================

def render_design_tab(experiment: Dict[str, Any]) -> None:
    """
    Render the main design comparison tab.

    Args:
        experiment: Experiment dictionary
    """
    exp_id = experiment['id']

    subtab = st.radio(
        "Design View",
        ["Upload Designs", "Compare Designs", "Heatmaps", "Feedback Analysis", "Participant View"],
        horizontal=True
    )

    st.divider()

    if subtab == "Upload Designs":
        variants = db.get_variants(exp_id)
        if not variants:
            st.warning("Please add variants first (in the Details tab).")
            return

        for variant in variants:
            render_design_upload(variant['id'], variant['name'])
            st.divider()

    elif subtab == "Compare Designs":
        view_type = st.radio(
            "Comparison Type",
            ["Side by Side", "With Metrics"],
            horizontal=True
        )

        if view_type == "Side by Side":
            render_side_by_side_comparison(exp_id)
        else:
            render_comparison_with_metrics(exp_id)

    elif subtab == "Heatmaps":
        render_heatmap_analysis(exp_id)

    elif subtab == "Feedback Analysis":
        render_visual_feedback_analysis(exp_id)

    elif subtab == "Participant View":
        st.warning("This view is for participants to evaluate designs. Share this link with testers.")
        if st.button("Start Participant Session"):
            render_participant_view(exp_id)
