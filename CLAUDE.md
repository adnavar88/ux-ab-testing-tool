# CLAUDE.md - Claude Code Configuration

This file provides guidance for Claude Code when working with this codebase.

## Project Overview

**UX A/B Testing Platform** - A Streamlit-based web application for UX researchers to run A/B tests, analyze results, and make data-driven design decisions without requiring a statistics background.

## Tech Stack

- **Framework**: Streamlit 1.28+
- **Language**: Python 3.8+
- **Database**: SQLite (file: `ux_ab_testing.db`)
- **Statistical Analysis**: SciPy, Statsmodels
- **Visualization**: Plotly
- **Testing**: pytest

## Project Structure

```
/workspace/
├── app.py              # Main Streamlit application (wizard UI + participant mode)
├── database.py         # SQLite database operations and schema
├── statistics.py       # Statistical tests (chi-square, t-test, Bayesian)
├── sample_size.py      # Sample size and power calculations
├── visualizations.py   # Plotly chart generation
├── utils.py            # Helper utilities and export functions
├── requirements.txt    # Python dependencies
├── data/               # Sample CSV datasets
│   ├── sample_checkout_experiment.csv
│   └── sample_form_experiment.csv
└── tests/
    ├── __init__.py
    └── test_statistics.py
```

## Key Commands

### Running the Application

```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_statistics.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing
```

### Linting (if configured)

```bash
# Check code style
flake8 .

# Type checking (if mypy is installed)
mypy .
```

## Architecture Notes

### Database Schema (SQLite)

The database has these main tables:
- `experiments` - Experiment metadata (name, hypothesis, confidence level, primary metric)
- `variants` - A/B variants for each experiment (Design A, Design B)
- `sessions` - Individual participant data (conversions, time, satisfaction, etc.)
- `design_files` - Uploaded design images (stored as BLOB)
- `click_events` - Click tracking for heatmaps
- `visual_feedback` - Participant ratings on design elements

### Application Modes

1. **Researcher Dashboard** (`/?` - no query params): 3-step wizard for creating and analyzing experiments
2. **Participant Mode** (`/?test=<id>` or `/?exp=<id>`): Mobile-friendly flow where participants view designs and submit feedback

### Statistical Tests Available

- **Chi-square test**: For categorical outcomes (conversion rates, task completion)
- **Independent t-test**: For continuous metrics (time on task, satisfaction scores)
- **Bayesian analysis**: Beta-Binomial model for probability statements
- **Effect sizes**: Cohen's d (continuous), Cramér's V (categorical)
- **Multiple comparison corrections**: Bonferroni, Holm-Bonferroni

## Coding Conventions

### Python Style

- Use type hints for function parameters and return values
- Use docstrings with Args/Returns format
- Use dataclasses for structured return types (see `TestResult` in statistics.py)
- Database functions use context managers for connection handling
- Use `Optional[Type]` for nullable parameters

### Error Handling

- Database operations use try/except with rollback
- Statistical functions return safe defaults (p_value=1.0, status=INCONCLUSIVE) for edge cases
- UI displays user-friendly error messages, not technical exceptions

### Streamlit Patterns

- Session state used for wizard step tracking and experiment data
- Query params used for mode detection (participant vs researcher)
- Custom CSS injected via `st.markdown` with `unsafe_allow_html=True`
- Forms used for data submission to prevent accidental resubmits

## Common Tasks

### Adding a New Statistical Test

1. Add the test function to `statistics.py`
2. Return a `TestResult` dataclass with interpretation
3. Add corresponding test cases in `tests/test_statistics.py`
4. Integrate into `analyze_experiment()` if applicable

### Adding a New Metric

1. Add column to `sessions` table in `database.py` `init_database()`
2. Update `create_session()` to accept the new parameter
3. Update `get_variant_summary()` to aggregate the metric
4. Add UI input in `app.py` (Step 1 or Step 2)
5. Add statistical analysis in Step 3 results

### Modifying the UI

- Wizard steps are in `render_step1_setup()`, `render_step2_collect()`, `render_step3_results()`
- Participant flow is in `render_participant_*()` functions
- CSS styles are defined in the `st.markdown()` calls at the top of `app.py`

## Testing Approach

- Unit tests for statistical functions with known expected values
- Edge case tests for empty/small datasets
- Use `np.random.seed(42)` for reproducible random data in tests
- Test both significant and non-significant result scenarios

## Dependencies

Critical packages (do not remove):
- `streamlit` - Web framework
- `pandas`, `numpy` - Data processing
- `scipy`, `statsmodels` - Statistical tests
- `plotly` - Interactive charts
- `Pillow` - Image handling for design uploads
- `qrcode` - QR code generation for participant links

Optional packages:
- `reportlab`, `kaleido` - PDF export functionality
- `pytest` - Testing

## Notes

- Database file `ux_ab_testing.db` is created automatically on first run
- The app is designed to be deployed on Streamlit Cloud
- Participant sessions use UUID session identifiers to prevent duplicate submissions
- Variant assignment uses balanced random selection (assigns to variant with fewest participants)
