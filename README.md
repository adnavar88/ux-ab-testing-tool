# UX A/B Testing Platform

A comprehensive A/B testing tool designed specifically for UX researchers. Run experiments, analyze results, and make data-driven design decisions—no statistics background required.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

### Core Functionality
- **Experiment Management**: Create and manage A/B/C/D tests with multiple variants
- **Statistical Analysis**: Chi-square tests, t-tests, and Bayesian analysis
- **Sample Size Calculator**: Plan experiments with proper statistical power
- **Interactive Visualizations**: Charts and graphs powered by Plotly
- **Data Persistence**: SQLite database for storing all experiment data

### Statistical Tests
- Chi-square tests for categorical data (conversion rates, completion rates)
- Independent t-tests for continuous data (time, clicks, scores)
- Confidence intervals for all metrics
- Effect size calculations (Cohen's d, Cramér's V)
- Bayesian credible intervals as an alternative to frequentist methods
- Bonferroni correction for multiple comparisons

### Metrics Supported
- **Primary**: Conversion rate, task completion rate, success rate
- **Secondary**: Time on task, number of clicks, error rate
- **Qualitative**: SUS scores, satisfaction ratings (1-5, 1-7 scales)

### Export Options
- CSV data export
- PDF reports
- APA format results for research papers
- Analytics integration code (GA4, Mixpanel)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

1. **Clone or download the project**
   ```bash
   cd ux_ab_testing
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open in browser**
   The app will automatically open at `http://localhost:8501`

## Usage Guide

### Creating Your First Experiment

1. Click **"New Experiment"** in the sidebar
2. Choose a template or start from scratch
3. Fill in experiment details:
   - Name and description
   - Hypothesis (what you expect to happen)
   - Confidence level (95% is standard)
   - Primary metric
4. Add your variants (at least one control and one treatment)
5. Click **"Create Experiment"**

### Adding Data

#### Manual Entry
1. Go to the **Data** tab
2. Select **"Manual Entry"**
3. Choose the variant and enter session data
4. Click **"Add Session"**

#### CSV Import
1. Prepare your CSV with these columns:
   - `variant` (required): Name matching your experiment variants
   - `converted`: 1/0 or yes/no
   - `task_completed`: 1/0 or yes/no
   - `time_on_task`: Time in seconds
   - `clicks` or `number_of_clicks`: Click count
   - `errors` or `error_count`: Error count
   - `sus_score`: SUS score (0-100)
   - `satisfaction`: Rating (1-7)

2. Go to **Data** tab → **Import CSV**
3. Upload your file and map variants
4. Click **"Import Data"**

### Understanding Results

The platform provides results in plain language:

- **Green (Winning)**: The variant significantly outperforms the control
- **Red (Losing)**: The variant significantly underperforms
- **Yellow (Inconclusive)**: No significant difference detected

### Sample Size Calculator

Before running an experiment:

1. Go to **"Sample Size Calculator"**
2. Enter your current baseline rate
3. Set the minimum improvement you want to detect
4. Choose confidence level and power
5. Get your required sample size

## Sample Datasets

The `data/` folder includes sample datasets for learning:

- `sample_checkout_experiment.csv`: A/B test comparing checkout flows
- `sample_form_experiment.csv`: Form design comparison

Import these to see how the platform works with real data.

## Project Structure

```
ux_ab_testing/
├── app.py              # Main Streamlit application
├── database.py         # SQLite database operations
├── statistics.py       # Statistical analysis functions
├── sample_size.py      # Sample size calculations
├── visualizations.py   # Plotly chart generation
├── utils.py            # Helper utilities and exports
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── data/
    ├── sample_checkout_experiment.csv
    └── sample_form_experiment.csv
```

## Statistical Methods

### Frequentist Analysis

**Chi-square Test** (for proportions)
- Used for: Conversion rates, completion rates
- Compares observed vs expected frequencies
- Reports: χ² statistic, p-value, Cramér's V

**Independent t-test** (for means)
- Used for: Time on task, click counts, scores
- Uses Welch's t-test (doesn't assume equal variances)
- Reports: t-statistic, p-value, Cohen's d

### Bayesian Analysis

Provides probability statements like "There's a 92% chance the variant is better"

- Uses Beta-Binomial model for proportions
- Reports probability of each variant winning
- Includes risk analysis (expected loss if wrong)

### Effect Sizes

**Cohen's d** (for continuous data)
- Small: ~0.2
- Medium: ~0.5
- Large: ~0.8

**Cramér's V** (for categorical data)
- Small: ~0.1
- Medium: ~0.3
- Large: ~0.5

## Configuration

### Confidence Levels
- **90%**: Exploratory research, early-stage testing
- **95%**: Standard for most UX research (recommended)
- **99%**: High-stakes decisions, regulatory contexts

### Statistical Power
- **80%**: Standard recommendation
- Higher power = larger sample sizes needed

## Best Practices

1. **Define hypotheses before testing** - Know what you're looking for
2. **Calculate sample size upfront** - Don't peek at results early
3. **Run tests for at least one week** - Capture behavioral variations
4. **Use one primary metric** - Secondary metrics are informational
5. **Consider practical significance** - Statistical ≠ meaningful
6. **Document everything** - Future you will thank present you

## Troubleshooting

### "No experiments found"
Click "New Experiment" to create your first experiment.

### "Not enough data"
Add more sessions. Most statistical tests need at least 2 samples per group.

### PDF export not working
Install reportlab: `pip install reportlab kaleido`

### Charts not displaying
Ensure plotly is installed: `pip install plotly`

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

MIT License - feel free to use this in your own projects.

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Charts powered by [Plotly](https://plotly.com/)
- Statistical analysis using [SciPy](https://scipy.org/) and [Statsmodels](https://www.statsmodels.org/)
