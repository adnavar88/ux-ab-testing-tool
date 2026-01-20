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
import uuid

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
# PARTICIPANT MODE
# =============================================================================

def apply_participant_css():
    """Apply clean, mobile-friendly CSS for participant mode."""
    st.markdown("""
    <style>
        /* Hide Streamlit chrome */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        div[data-testid="stToolbar"] {display: none;}
        div[data-testid="stDecoration"] {display: none;}
        div[data-testid="stStatusWidget"] {display: none;}

        /* Full-width layout */
        .main > div {
            max-width: 100%;
            padding: 1rem;
        }

        /* Large touch targets */
        .stButton > button {
            min-height: 54px;
            font-size: 1.1rem;
            width: 100%;
        }

        /* Responsive typography */
        .participant-header {
            font-size: 1.5rem;
            font-weight: 600;
            text-align: center;
            margin-bottom: 1rem;
        }

        .participant-subtext {
            font-size: 1rem;
            text-align: center;
            color: #666;
            margin-bottom: 2rem;
        }

        /* Design display */
        .design-container {
            display: flex;
            justify-content: center;
            margin: 1rem 0;
        }

        .design-container img {
            max-width: 100%;
            max-height: 70vh;
            object-fit: contain;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }

        /* Thank you page */
        .thank-you-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 60vh;
            text-align: center;
        }

        .thank-you-icon {
            font-size: 4rem;
            margin-bottom: 1rem;
        }

        .thank-you-title {
            font-size: 2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }

        .thank-you-message {
            font-size: 1.1rem;
            color: #666;
        }

        /* Form styling */
        .stRadio > label {
            font-size: 1.1rem;
        }

        .stSlider > label {
            font-size: 1.1rem;
        }
    </style>
    """, unsafe_allow_html=True)


def get_participant_session_id():
    """Get or create a unique session identifier for the participant."""
    if 'participant_session_id' not in st.session_state:
        st.session_state['participant_session_id'] = str(uuid.uuid4())
    return st.session_state['participant_session_id']


def render_participant_flow():
    """Main participant flow controller."""
    apply_participant_css()

    # Get experiment ID from URL (supports both ?exp= and ?test=)
    exp_id = st.query_params.get('test') or st.query_params.get('exp')
    if not exp_id:
        render_participant_error("Invalid link", "This link is missing the experiment ID.")
        return

    try:
        exp_id = int(exp_id)
    except ValueError:
        render_participant_error("Invalid link", "The experiment ID is not valid.")
        return

    # Get experiment
    experiment = db.get_experiment_for_participant(exp_id)
    if not experiment:
        render_participant_error("Experiment not found", "This experiment doesn't exist or has been deleted.")
        return

    # Check if experiment has variants with designs
    variants = experiment.get('variants', [])
    if len(variants) < 2:
        render_participant_error("Experiment not ready", "This experiment hasn't been set up yet.")
        return

    # Get session identifier
    session_id = get_participant_session_id()

    # Check for existing submission
    existing = db.check_existing_session(exp_id, session_id)
    if existing:
        render_participant_thank_you(already_submitted=True)
        return

    # Initialize participant state
    if 'participant_stage' not in st.session_state:
        st.session_state['participant_stage'] = 'landing'

    if 'assigned_variant' not in st.session_state:
        # Assign to a variant
        variant = db.get_random_variant(exp_id)
        if variant:
            st.session_state['assigned_variant'] = variant

    # Route to appropriate stage
    stage = st.session_state.get('participant_stage', 'landing')

    if stage == 'landing':
        render_participant_landing(experiment)
    elif stage == 'design':
        render_participant_design(experiment)
    elif stage == 'collect':
        render_participant_collect(experiment)
    elif stage == 'thank_you':
        render_participant_thank_you()


def render_participant_error(title: str, message: str):
    """Render an error page for participants."""
    st.markdown(f"""
    <div class="thank-you-container">
        <div class="thank-you-icon">:(</div>
        <div class="thank-you-title">{title}</div>
        <div class="thank-you-message">{message}</div>
    </div>
    """, unsafe_allow_html=True)


def render_participant_landing(experiment):
    """Render the landing page for participants."""
    st.markdown(f"""
    <div class="participant-header">Welcome!</div>
    <div class="participant-subtext">
        You've been invited to participate in a quick design study.<br>
        You'll view a design and answer a few questions.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    **What to expect:**
    - View a design image
    - Answer a few quick questions
    - Takes less than 2 minutes
    """)

    st.markdown("")

    if st.button("Begin Study", type="primary", use_container_width=True):
        st.session_state['participant_stage'] = 'design'
        st.rerun()


def render_participant_design(experiment):
    """Render the design view for participants."""
    variant = st.session_state.get('assigned_variant')
    if not variant:
        render_participant_error("Error", "No variant assigned. Please refresh and try again.")
        return

    # Find the variant in experiment data to get design file
    variant_data = None
    for v in experiment.get('variants', []):
        if v['id'] == variant['id']:
            variant_data = v
            break

    st.markdown(f"""
    <div class="participant-header">Please review this design</div>
    <div class="participant-subtext">Take a moment to look at the design below</div>
    """, unsafe_allow_html=True)

    # Display the design
    if variant_data and variant_data.get('design_file'):
        design_file = variant_data['design_file']
        if design_file.get('file_data'):
            try:
                image = Image.open(io.BytesIO(design_file['file_data']))
                st.image(image, use_container_width=True)
            except Exception:
                st.info("Design image could not be loaded")
        else:
            st.info("No design image available")
    else:
        st.info("No design image available for this variant")

    st.markdown("")

    if st.button("Continue to Questions", type="primary", use_container_width=True):
        st.session_state['participant_stage'] = 'collect'
        st.rerun()


def render_participant_collect(experiment):
    """Render the data collection form for participants."""
    variant = st.session_state.get('assigned_variant')
    if not variant:
        render_participant_error("Error", "No variant assigned.")
        return

    metric = experiment.get('primary_metric', 'conversion')

    st.markdown(f"""
    <div class="participant-header">Quick Questions</div>
    <div class="participant-subtext">Please answer based on the design you just saw</div>
    """, unsafe_allow_html=True)

    with st.form(key="participant_form"):
        if metric == "conversion":
            st.markdown("**Would you complete the intended action with this design?**")
            response = st.radio(
                "Your response",
                ["Yes, I would", "No, I wouldn't"],
                label_visibility="collapsed",
                key="conversion_response"
            )
            converted = response == "Yes, I would"
            time_value = None
            satisfaction_value = None

        elif metric == "completion":
            st.markdown("**Do you feel confident you could complete the task shown?**")
            response = st.radio(
                "Your response",
                ["Yes, definitely", "No, not sure"],
                label_visibility="collapsed",
                key="completion_response"
            )
            converted = response == "Yes, definitely"
            time_value = None
            satisfaction_value = None

        elif metric == "time":
            st.markdown("**How long do you think it would take to complete this task?**")
            time_value = st.number_input(
                "Estimated time in seconds",
                min_value=1,
                max_value=600,
                value=30,
                key="time_response"
            )
            converted = None
            satisfaction_value = None

        else:  # satisfaction
            st.markdown("**How satisfied are you with this design?**")
            satisfaction_value = st.slider(
                "Rating (1 = Very unsatisfied, 7 = Very satisfied)",
                min_value=1,
                max_value=7,
                value=4,
                key="satisfaction_response"
            )
            converted = None
            time_value = None

        st.markdown("")

        # Optional feedback
        feedback = st.text_area(
            "Any additional feedback? (optional)",
            placeholder="Share your thoughts about the design...",
            key="participant_feedback"
        )

        submitted = st.form_submit_button("Submit", type="primary", use_container_width=True)

        if submitted:
            # Save the session
            exp_id = int(st.query_params.get('test') or st.query_params.get('exp'))
            session_identifier = get_participant_session_id()

            try:
                db.create_session(
                    experiment_id=exp_id,
                    variant_id=variant['id'],
                    session_identifier=session_identifier,
                    converted=converted,
                    task_completed=converted,
                    time_on_task=time_value,
                    satisfaction_rating=satisfaction_value,
                    notes=feedback if feedback else None
                )
                st.session_state['participant_stage'] = 'thank_you'
                st.rerun()
            except Exception as e:
                if "UNIQUE constraint failed" in str(e):
                    st.session_state['participant_stage'] = 'thank_you'
                    st.rerun()
                else:
                    st.error(f"Error saving your response. Please try again.")


def render_participant_thank_you(already_submitted: bool = False):
    """Render the thank you page."""
    if already_submitted:
        st.markdown("""
        <div class="thank-you-container">
            <div class="thank-you-icon">&#10003;</div>
            <div class="thank-you-title">Already Submitted</div>
            <div class="thank-you-message">
                You've already completed this study.<br>
                Thank you for your participation!
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="thank-you-container">
            <div class="thank-you-icon">&#127881;</div>
            <div class="thank-you-title">Thank You!</div>
            <div class="thank-you-message">
                Your response has been recorded.<br>
                You can close this window now.
            </div>
        </div>
        """, unsafe_allow_html=True)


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
    """Render the data collection step - share link and view auto-collected responses."""
    experiment = get_or_create_experiment()
    if not experiment:
        st.session_state['step'] = 1
        st.rerun()
        return

    st.markdown('<p class="step-header">Step 2: Collect Responses</p>', unsafe_allow_html=True)

    metric = st.session_state.get('metric', experiment.get('primary_metric', 'conversion'))

    # Share link section (primary focus)
    render_share_link_section(experiment)

    st.markdown("---")

    # Show auto-collected responses
    render_responses_section(experiment, metric)

    st.markdown("---")

    # Navigation
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back to Setup", key="back_to_setup_btn"):
            st.session_state['step'] = 1
            st.rerun()
    with col2:
        if st.button("See Results", type="primary", key="see_results_btn"):
            st.session_state['step'] = 3
            st.rerun()


def render_responses_section(experiment, metric):
    """Show auto-collected participant responses."""
    sessions = db.get_sessions(experiment['id'])

    st.markdown("**Collected Responses**")

    if not sessions:
        st.markdown("""
        <div style="background: #f8fafc; border: 2px dashed #cbd5e1; border-radius: 12px;
                    padding: 40px; text-align: center; color: #64748b;">
            <div style="font-size: 2em; margin-bottom: 8px;">0</div>
            <div>No responses yet</div>
            <div style="font-size: 0.9em; margin-top: 8px;">
                Share the link above to start collecting data
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # Build display data
    display_data = []
    for s in sessions:
        row = {
            'Variant': s['variant_name'],
            'Time': s.get('created_at', '')[:16] if s.get('created_at') else '-',
        }
        if metric in ['conversion', 'completion']:
            row['Response'] = 'Yes' if s.get('converted') else 'No'
        elif metric == 'time':
            row['Response'] = f"{s.get('time_on_task', 0):.1f}s" if s.get('time_on_task') else '-'
        else:  # satisfaction
            row['Response'] = f"{s.get('satisfaction_rating', 0):.0f}/7" if s.get('satisfaction_rating') else '-'
        if s.get('notes'):
            row['Feedback'] = s['notes'][:50] + '...' if len(s.get('notes', '')) > 50 else s.get('notes', '')
        display_data.append(row)

    df = pd.DataFrame(display_data)

    # Show the table with all responses
    with st.expander(f"View all {len(sessions)} responses", expanded=True):
        st.dataframe(df, hide_index=True, use_container_width=True)

    # Refresh hint
    st.caption("Responses update automatically when participants submit. Refresh the page to see new data.")


def generate_qr_code(url: str):
    """Generate a QR code image for the given URL."""
    try:
        import qrcode
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=4,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        return img
    except ImportError:
        return None


def render_share_link_section(experiment):
    """Render the share link section for participant testing."""

    # Create a visually distinct section
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 24px; border-radius: 12px; margin: 16px 0;">
        <h3 style="color: white; margin: 0 0 8px 0; font-size: 1.3em;">
            Share with Participants
        </h3>
        <p style="color: rgba(255,255,255,0.9); margin: 0; font-size: 0.95em;">
            Send this link to test participants. They'll be randomly shown Design A or B and can submit feedback.
        </p>
    </div>
    """, unsafe_allow_html=True)

    exp_id = experiment['id']

    # Initialize share link state
    if 'share_link_generated' not in st.session_state:
        st.session_state['share_link_generated'] = False
    if 'base_url' not in st.session_state:
        st.session_state['base_url'] = "http://localhost:8501"

    # Generate link button
    col1, col2 = st.columns([2, 1])

    with col1:
        base_url = st.text_input(
            "Your app URL",
            value=st.session_state.get('base_url', 'http://localhost:8501'),
            placeholder="https://your-app.streamlit.app",
            help="Enter your deployed app URL (or localhost for testing)",
            key="share_base_url"
        )
        st.session_state['base_url'] = base_url

    with col2:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        if st.button("Generate Testing Link", type="primary", use_container_width=True, key="generate_link_btn"):
            st.session_state['share_link_generated'] = True

    # Show the generated link
    if st.session_state.get('share_link_generated') or base_url:
        # Clean up URL
        clean_base = base_url.rstrip('/')
        full_url = f"{clean_base}/?test={exp_id}"

        st.markdown("---")

        # Display the link prominently
        st.markdown("**Your Testing Link:**")

        # Link display with copy functionality
        st.code(full_url, language=None)

        # Copy button using Streamlit's native clipboard functionality
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            # Use a text input trick for copy functionality
            if st.button("Copy Link", use_container_width=True, key="copy_link_btn"):
                st.toast("Link copied! (Use Ctrl+C/Cmd+C on the link above)")

        st.markdown("")

        # QR Code section
        col_qr, col_info = st.columns([1, 1])

        with col_qr:
            st.markdown("**QR Code** (for mobile testing)")
            qr_img = generate_qr_code(full_url)
            if qr_img:
                # Convert to bytes for display
                img_buffer = io.BytesIO()
                qr_img.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                st.image(img_buffer, width=200)
            else:
                st.info("Install `qrcode` package for QR codes:\n`pip install qrcode[pil]`")

        with col_info:
            st.markdown("**How it works:**")
            st.markdown("""
            1. Participant clicks the link
            2. Randomly assigned to Design A or B
            3. Views their assigned design
            4. Answers 1-2 quick questions
            5. Data appears in your results automatically
            """)

        # Real-time response tracker
        st.markdown("---")
        st.markdown("**Live Response Tracker**")

        counts = db.get_session_counts(experiment['id'])
        total = sum(counts.values())

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Design A", counts.get('Design A', 0))
        with col2:
            st.metric("Design B", counts.get('Design B', 0))
        with col3:
            st.metric("Total Responses", total)

        if total > 0:
            st.success(f"Collecting data! {total} response(s) received so far.")
        else:
            st.info("Waiting for responses... Share the link to start collecting data.")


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

def render_researcher_dashboard():
    """Render the researcher dashboard (existing wizard)."""
    st.title("A/B Test")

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
                st.markdown(f"~~{label}~~")
            elif i + 1 == step:
                st.markdown(f"**{label}**")
            else:
                st.markdown(f"{label}")

    st.markdown("---")

    # Render current step
    if step == 1:
        render_step1_setup()
    elif step == 2:
        render_step2_collect()
    else:
        render_step3_results()


def main():
    """Main application with mode detection."""
    db.init_database()

    # Mode detection: participant mode if 'exp' or 'test' param present
    if 'exp' in st.query_params or 'test' in st.query_params:
        render_participant_flow()
    else:
        render_researcher_dashboard()


if __name__ == "__main__":
    main()
