"""
Database Module for AB Testing Platform

Handles all SQLite operations for storing experiments, variants, and session data.
Provides a clean interface for CRUD operations on experiment data.
"""

import sqlite3
import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
import pandas as pd

DATABASE_PATH = "ux_ab_testing.db"


@contextmanager
def get_connection():
    """Context manager for database connections with proper error handling."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


def init_database():
    """Initialize the database with all required tables."""
    with get_connection() as conn:
        cursor = conn.cursor()

        # Experiments table - stores experiment metadata
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT,
                hypothesis TEXT,
                status TEXT DEFAULT 'draft',
                confidence_level REAL DEFAULT 0.95,
                minimum_detectable_effect REAL DEFAULT 0.05,
                required_sample_size INTEGER,
                primary_metric TEXT,
                secondary_metrics TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                completed_at TIMESTAMP
            )
        """)

        # Variants table - stores A/B/C/D variants for each experiment
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS variants (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                is_control BOOLEAN DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
            )
        """)

        # Sessions table - stores individual user session data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                variant_id INTEGER NOT NULL,
                session_identifier TEXT,
                converted BOOLEAN,
                task_completed BOOLEAN,
                time_on_task REAL,
                number_of_clicks INTEGER,
                error_count INTEGER,
                drop_off_point TEXT,
                sus_score REAL,
                satisfaction_rating REAL,
                custom_metrics TEXT,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE,
                FOREIGN KEY (variant_id) REFERENCES variants(id) ON DELETE CASCADE
            )
        """)

        # Design files table - stores uploaded design images/PDFs
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS design_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                variant_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT,
                file_data BLOB,
                file_path TEXT,
                version INTEGER DEFAULT 1,
                label TEXT,
                annotations TEXT,
                is_active BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (variant_id) REFERENCES variants(id) ON DELETE CASCADE
            )
        """)

        # Click tracking table - stores click coordinates for heatmaps
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS click_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                variant_id INTEGER NOT NULL,
                x_coordinate REAL NOT NULL,
                y_coordinate REAL NOT NULL,
                element_id TEXT,
                element_label TEXT,
                click_order INTEGER,
                time_from_start REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                FOREIGN KEY (variant_id) REFERENCES variants(id) ON DELETE CASCADE
            )
        """)

        # Visual feedback table - stores participant ratings on specific design elements
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visual_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                variant_id INTEGER NOT NULL,
                feedback_type TEXT,
                element_id TEXT,
                rating REAL,
                comment TEXT,
                x_coordinate REAL,
                y_coordinate REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                FOREIGN KEY (variant_id) REFERENCES variants(id) ON DELETE CASCADE
            )
        """)

        # Create indexes for better query performance
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_experiment
            ON sessions(experiment_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_variant
            ON sessions(variant_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_variants_experiment
            ON variants(experiment_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_design_files_variant
            ON design_files(variant_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_click_events_session
            ON click_events(session_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_visual_feedback_session
            ON visual_feedback(session_id)
        """)

        # Unique constraint for duplicate prevention in participant mode
        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_unique_participant
            ON sessions(experiment_id, session_identifier)
            WHERE session_identifier IS NOT NULL
        """)


# =============================================================================
# EXPERIMENT OPERATIONS
# =============================================================================

def create_experiment(
    name: str,
    description: str = "",
    hypothesis: str = "",
    confidence_level: float = 0.95,
    minimum_detectable_effect: float = 0.05,
    primary_metric: str = "conversion_rate",
    secondary_metrics: List[str] = None
) -> int:
    """
    Create a new experiment.

    Args:
        name: Experiment name
        description: Detailed description
        hypothesis: The hypothesis being tested
        confidence_level: Statistical confidence level (0.90, 0.95, 0.99)
        minimum_detectable_effect: Smallest effect size to detect
        primary_metric: Main metric for analysis
        secondary_metrics: Additional metrics to track

    Returns:
        The ID of the newly created experiment
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO experiments
            (name, description, hypothesis, confidence_level,
             minimum_detectable_effect, primary_metric, secondary_metrics)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            name, description, hypothesis, confidence_level,
            minimum_detectable_effect, primary_metric,
            json.dumps(secondary_metrics or [])
        ))
        return cursor.lastrowid


def get_experiment(experiment_id: int) -> Optional[Dict[str, Any]]:
    """Get a single experiment by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
        row = cursor.fetchone()
        if row:
            result = dict(row)
            result['secondary_metrics'] = json.loads(result['secondary_metrics'] or '[]')
            return result
        return None


def get_all_experiments() -> List[Dict[str, Any]]:
    """Get all experiments ordered by creation date (newest first)."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM experiments ORDER BY created_at DESC")
        rows = cursor.fetchall()
        experiments = []
        for row in rows:
            exp = dict(row)
            exp['secondary_metrics'] = json.loads(exp['secondary_metrics'] or '[]')
            experiments.append(exp)
        return experiments


def update_experiment(experiment_id: int, **kwargs) -> bool:
    """
    Update an experiment's fields.

    Args:
        experiment_id: ID of experiment to update
        **kwargs: Fields to update (name, description, hypothesis, status, etc.)

    Returns:
        True if update was successful
    """
    allowed_fields = {
        'name', 'description', 'hypothesis', 'status', 'confidence_level',
        'minimum_detectable_effect', 'required_sample_size', 'primary_metric',
        'secondary_metrics', 'completed_at'
    }

    # Filter to allowed fields only
    updates = {k: v for k, v in kwargs.items() if k in allowed_fields}

    if not updates:
        return False

    # Handle JSON serialization for secondary_metrics
    if 'secondary_metrics' in updates and isinstance(updates['secondary_metrics'], list):
        updates['secondary_metrics'] = json.dumps(updates['secondary_metrics'])

    # Build the UPDATE query dynamically
    set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
    values = list(updates.values())
    values.append(experiment_id)

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE experiments
            SET {set_clause}, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, values)
        return cursor.rowcount > 0


def delete_experiment(experiment_id: int) -> bool:
    """Delete an experiment and all related data."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        return cursor.rowcount > 0


# =============================================================================
# VARIANT OPERATIONS
# =============================================================================

def create_variant(
    experiment_id: int,
    name: str,
    description: str = "",
    is_control: bool = False
) -> int:
    """
    Create a new variant for an experiment.

    Args:
        experiment_id: Parent experiment ID
        name: Variant name (e.g., "Control", "Variant A")
        description: Description of what's different in this variant
        is_control: Whether this is the control/baseline variant

    Returns:
        The ID of the newly created variant
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO variants (experiment_id, name, description, is_control)
            VALUES (?, ?, ?, ?)
        """, (experiment_id, name, description, is_control))
        return cursor.lastrowid


def get_variants(experiment_id: int) -> List[Dict[str, Any]]:
    """Get all variants for an experiment."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM variants WHERE experiment_id = ? ORDER BY is_control DESC, id
        """, (experiment_id,))
        return [dict(row) for row in cursor.fetchall()]


def update_variant(variant_id: int, **kwargs) -> bool:
    """Update a variant's fields."""
    allowed_fields = {'name', 'description', 'is_control'}
    updates = {k: v for k, v in kwargs.items() if k in allowed_fields}

    if not updates:
        return False

    set_clause = ", ".join([f"{k} = ?" for k in updates.keys()])
    values = list(updates.values())
    values.append(variant_id)

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"UPDATE variants SET {set_clause} WHERE id = ?", values)
        return cursor.rowcount > 0


def delete_variant(variant_id: int) -> bool:
    """Delete a variant and all related sessions."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM variants WHERE id = ?", (variant_id,))
        return cursor.rowcount > 0


# =============================================================================
# SESSION OPERATIONS
# =============================================================================

def create_session(
    experiment_id: int,
    variant_id: int,
    converted: Optional[bool] = None,
    task_completed: Optional[bool] = None,
    time_on_task: Optional[float] = None,
    number_of_clicks: Optional[int] = None,
    error_count: Optional[int] = None,
    drop_off_point: Optional[str] = None,
    sus_score: Optional[float] = None,
    satisfaction_rating: Optional[float] = None,
    custom_metrics: Optional[Dict] = None,
    notes: Optional[str] = None,
    session_identifier: Optional[str] = None
) -> int:
    """
    Record a new session (user test) for a variant.

    Args:
        experiment_id: Parent experiment ID
        variant_id: The variant this session belongs to
        converted: Whether the user converted (for conversion metrics)
        task_completed: Whether the user completed the task
        time_on_task: Time spent on the task in seconds
        number_of_clicks: Total clicks during the session
        error_count: Number of errors encountered
        drop_off_point: Where the user dropped off (if applicable)
        sus_score: System Usability Scale score (0-100)
        satisfaction_rating: User satisfaction rating
        custom_metrics: Dictionary of additional custom metrics
        notes: Free-form notes about this session
        session_identifier: Optional identifier for the session

    Returns:
        The ID of the newly created session
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sessions
            (experiment_id, variant_id, session_identifier, converted, task_completed,
             time_on_task, number_of_clicks, error_count, drop_off_point,
             sus_score, satisfaction_rating, custom_metrics, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            experiment_id, variant_id, session_identifier, converted, task_completed,
            time_on_task, number_of_clicks, error_count, drop_off_point,
            sus_score, satisfaction_rating, json.dumps(custom_metrics or {}), notes
        ))
        return cursor.lastrowid


def get_sessions(
    experiment_id: int,
    variant_id: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Get all sessions for an experiment, optionally filtered by variant."""
    with get_connection() as conn:
        cursor = conn.cursor()

        if variant_id:
            cursor.execute("""
                SELECT s.*, v.name as variant_name
                FROM sessions s
                JOIN variants v ON s.variant_id = v.id
                WHERE s.experiment_id = ? AND s.variant_id = ?
                ORDER BY s.created_at
            """, (experiment_id, variant_id))
        else:
            cursor.execute("""
                SELECT s.*, v.name as variant_name
                FROM sessions s
                JOIN variants v ON s.variant_id = v.id
                WHERE s.experiment_id = ?
                ORDER BY s.created_at
            """, (experiment_id,))

        sessions = []
        for row in cursor.fetchall():
            session = dict(row)
            session['custom_metrics'] = json.loads(session['custom_metrics'] or '{}')
            sessions.append(session)
        return sessions


def get_sessions_dataframe(experiment_id: int) -> pd.DataFrame:
    """
    Get all sessions for an experiment as a pandas DataFrame.
    Useful for statistical analysis and visualization.
    """
    sessions = get_sessions(experiment_id)
    if not sessions:
        return pd.DataFrame()

    df = pd.DataFrame(sessions)
    return df


def bulk_import_sessions(
    experiment_id: int,
    df: pd.DataFrame,
    variant_column: str = 'variant'
) -> int:
    """
    Bulk import sessions from a DataFrame.

    Args:
        experiment_id: Target experiment ID
        df: DataFrame with session data
        variant_column: Column name containing variant names

    Returns:
        Number of sessions imported
    """
    # Get variant mapping
    variants = get_variants(experiment_id)
    variant_map = {v['name']: v['id'] for v in variants}

    count = 0
    for _, row in df.iterrows():
        variant_name = row.get(variant_column)
        if variant_name not in variant_map:
            continue

        variant_id = variant_map[variant_name]

        # Map DataFrame columns to session fields
        session_data = {
            'experiment_id': experiment_id,
            'variant_id': variant_id,
            'converted': row.get('converted'),
            'task_completed': row.get('task_completed'),
            'time_on_task': row.get('time_on_task'),
            'number_of_clicks': row.get('number_of_clicks', row.get('clicks')),
            'error_count': row.get('error_count', row.get('errors')),
            'drop_off_point': row.get('drop_off_point'),
            'sus_score': row.get('sus_score'),
            'satisfaction_rating': row.get('satisfaction_rating', row.get('satisfaction')),
            'notes': row.get('notes')
        }

        # Handle custom metrics
        custom_cols = [c for c in df.columns if c.startswith('custom_')]
        if custom_cols:
            session_data['custom_metrics'] = {
                c.replace('custom_', ''): row[c] for c in custom_cols
            }

        create_session(**session_data)
        count += 1

    return count


def delete_session(session_id: int) -> bool:
    """Delete a single session."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cursor.rowcount > 0


def get_session_counts(experiment_id: int) -> Dict[str, int]:
    """Get session counts per variant for an experiment."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT v.name, COUNT(s.id) as count
            FROM variants v
            LEFT JOIN sessions s ON v.id = s.variant_id
            WHERE v.experiment_id = ?
            GROUP BY v.id, v.name
            ORDER BY v.is_control DESC, v.id
        """, (experiment_id,))
        return {row['name']: row['count'] for row in cursor.fetchall()}


# =============================================================================
# PARTICIPANT MODE OPERATIONS
# =============================================================================

def check_existing_session(experiment_id: int, session_identifier: str) -> Optional[Dict[str, Any]]:
    """
    Check if a session already exists for this participant.

    Args:
        experiment_id: The experiment ID
        session_identifier: Unique identifier for the participant's session

    Returns:
        Session dict if exists, None otherwise
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT s.*, v.name as variant_name
            FROM sessions s
            JOIN variants v ON s.variant_id = v.id
            WHERE s.experiment_id = ? AND s.session_identifier = ?
        """, (experiment_id, session_identifier))
        row = cursor.fetchone()
        if row:
            result = dict(row)
            result['custom_metrics'] = json.loads(result['custom_metrics'] or '{}')
            return result
        return None


def get_random_variant(experiment_id: int) -> Optional[Dict[str, Any]]:
    """
    Get a random variant for balanced assignment.

    Uses weighted random selection favoring variants with fewer participants
    to maintain balance across variants.

    Args:
        experiment_id: The experiment ID

    Returns:
        Variant dict with id, name, description, is_control
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        # Get variants with their session counts
        cursor.execute("""
            SELECT v.id, v.name, v.description, v.is_control,
                   COUNT(s.id) as session_count
            FROM variants v
            LEFT JOIN sessions s ON v.id = s.variant_id
            WHERE v.experiment_id = ?
            GROUP BY v.id, v.name, v.description, v.is_control
            ORDER BY v.id
        """, (experiment_id,))

        rows = cursor.fetchall()
        if not rows:
            return None

        variants = [dict(row) for row in rows]

        # Find the minimum session count and assign to that variant
        # This creates balanced assignment
        min_count = min(v['session_count'] for v in variants)
        eligible = [v for v in variants if v['session_count'] == min_count]

        # Random choice among variants with minimum sessions
        import random
        selected = random.choice(eligible)

        # Remove session_count from returned dict
        del selected['session_count']
        return selected


def get_experiment_for_participant(experiment_id: int) -> Optional[Dict[str, Any]]:
    """
    Get experiment data for participant view.

    Returns experiment with its variants and their design files.

    Args:
        experiment_id: The experiment ID

    Returns:
        Experiment dict with nested variants and design_files, or None if not found
    """
    experiment = get_experiment(experiment_id)
    if not experiment:
        return None

    # Get variants
    variants = get_variants(experiment_id)

    # Get design files for each variant
    for variant in variants:
        design_file = get_design_file(variant['id'])
        variant['design_file'] = design_file

    experiment['variants'] = variants
    return experiment


# =============================================================================
# STATISTICS HELPERS
# =============================================================================

def get_variant_summary(experiment_id: int) -> pd.DataFrame:
    """
    Get summary statistics for each variant in an experiment.
    Returns a DataFrame with aggregated metrics per variant.
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                v.id as variant_id,
                v.name as variant_name,
                v.is_control,
                COUNT(s.id) as sample_size,
                SUM(CASE WHEN s.converted = 1 THEN 1 ELSE 0 END) as conversions,
                SUM(CASE WHEN s.task_completed = 1 THEN 1 ELSE 0 END) as completions,
                AVG(s.time_on_task) as avg_time_on_task,
                AVG(s.number_of_clicks) as avg_clicks,
                AVG(s.error_count) as avg_errors,
                AVG(s.sus_score) as avg_sus_score,
                AVG(s.satisfaction_rating) as avg_satisfaction,
                MIN(s.time_on_task) as min_time,
                MAX(s.time_on_task) as max_time
            FROM variants v
            LEFT JOIN sessions s ON v.id = s.variant_id
            WHERE v.experiment_id = ?
            GROUP BY v.id, v.name, v.is_control
            ORDER BY v.is_control DESC, v.id
        """, (experiment_id,))

        rows = cursor.fetchall()
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame([dict(row) for row in rows])

        # Calculate rates
        df['conversion_rate'] = df['conversions'] / df['sample_size'].replace(0, 1)
        df['completion_rate'] = df['completions'] / df['sample_size'].replace(0, 1)

        return df


# =============================================================================
# DESIGN FILE OPERATIONS
# =============================================================================

def save_design_file(
    variant_id: int,
    filename: str,
    file_data: bytes,
    file_type: str,
    label: str = "",
    annotations: str = ""
) -> int:
    """
    Save an uploaded design file for a variant.

    Args:
        variant_id: The variant this design belongs to
        filename: Original filename
        file_data: Binary file content
        file_type: MIME type (image/png, image/jpeg, application/pdf)
        label: Optional label for the design
        annotations: JSON string of annotations

    Returns:
        The ID of the saved design file
    """
    # Get current max version for this variant
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT MAX(version) FROM design_files WHERE variant_id = ?",
            (variant_id,)
        )
        max_version = cursor.fetchone()[0] or 0

        # Deactivate previous versions
        cursor.execute(
            "UPDATE design_files SET is_active = 0 WHERE variant_id = ?",
            (variant_id,)
        )

        # Insert new version
        cursor.execute("""
            INSERT INTO design_files
            (variant_id, filename, file_type, file_data, version, label, annotations, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
        """, (variant_id, filename, file_type, file_data, max_version + 1, label, annotations))

        return cursor.lastrowid


def get_design_file(variant_id: int, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Get the design file for a variant.

    Args:
        variant_id: The variant ID
        version: Specific version to retrieve (None for active/latest)

    Returns:
        Dictionary with file info and data, or None if not found
    """
    with get_connection() as conn:
        cursor = conn.cursor()

        if version:
            cursor.execute(
                "SELECT * FROM design_files WHERE variant_id = ? AND version = ?",
                (variant_id, version)
            )
        else:
            cursor.execute(
                "SELECT * FROM design_files WHERE variant_id = ? AND is_active = 1",
                (variant_id,)
            )

        row = cursor.fetchone()
        if row:
            result = dict(row)
            result['annotations'] = json.loads(result['annotations'] or '[]')
            return result
        return None


def get_design_file_versions(variant_id: int) -> List[Dict[str, Any]]:
    """Get all versions of design files for a variant."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, filename, file_type, version, label, is_active, created_at
            FROM design_files
            WHERE variant_id = ?
            ORDER BY version DESC
        """, (variant_id,))

        return [dict(row) for row in cursor.fetchall()]


def delete_design_file(design_file_id: int) -> bool:
    """Delete a design file by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM design_files WHERE id = ?", (design_file_id,))
        return cursor.rowcount > 0


def update_design_annotations(design_file_id: int, annotations: List[Dict]) -> bool:
    """Update annotations for a design file."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE design_files SET annotations = ? WHERE id = ?",
            (json.dumps(annotations), design_file_id)
        )
        return cursor.rowcount > 0


# =============================================================================
# CLICK TRACKING OPERATIONS
# =============================================================================

def record_click_event(
    session_id: int,
    variant_id: int,
    x: float,
    y: float,
    element_id: Optional[str] = None,
    element_label: Optional[str] = None,
    click_order: Optional[int] = None,
    time_from_start: Optional[float] = None
) -> int:
    """
    Record a click event for heatmap tracking.

    Args:
        session_id: The session this click belongs to
        variant_id: The variant being clicked on
        x: X coordinate (0-1 normalized)
        y: Y coordinate (0-1 normalized)
        element_id: Optional ID of clicked element
        element_label: Optional label for the clicked area
        click_order: Order of this click in the session
        time_from_start: Time in seconds since session start

    Returns:
        The ID of the recorded click event
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO click_events
            (session_id, variant_id, x_coordinate, y_coordinate,
             element_id, element_label, click_order, time_from_start)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (session_id, variant_id, x, y, element_id, element_label, click_order, time_from_start))
        return cursor.lastrowid


def get_click_events(
    variant_id: int,
    experiment_id: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Get all click events for a variant."""
    with get_connection() as conn:
        cursor = conn.cursor()

        if experiment_id:
            cursor.execute("""
                SELECT ce.*, s.session_identifier
                FROM click_events ce
                JOIN sessions s ON ce.session_id = s.id
                WHERE ce.variant_id = ? AND s.experiment_id = ?
                ORDER BY ce.created_at
            """, (variant_id, experiment_id))
        else:
            cursor.execute("""
                SELECT * FROM click_events WHERE variant_id = ? ORDER BY created_at
            """, (variant_id,))

        return [dict(row) for row in cursor.fetchall()]


def get_click_heatmap_data(variant_id: int) -> pd.DataFrame:
    """
    Get click data formatted for heatmap visualization.

    Returns DataFrame with x, y coordinates and click counts.
    """
    clicks = get_click_events(variant_id)
    if not clicks:
        return pd.DataFrame(columns=['x', 'y', 'count'])

    df = pd.DataFrame(clicks)
    # Round coordinates to grid for aggregation
    df['x_grid'] = (df['x_coordinate'] * 100).round() / 100
    df['y_grid'] = (df['y_coordinate'] * 100).round() / 100

    # Aggregate clicks by grid position
    heatmap_df = df.groupby(['x_grid', 'y_grid']).size().reset_index(name='count')
    heatmap_df.columns = ['x', 'y', 'count']

    return heatmap_df


def get_first_click_data(variant_id: int) -> pd.DataFrame:
    """Get first click locations for each session."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT ce.x_coordinate, ce.y_coordinate, ce.time_from_start, ce.element_label
            FROM click_events ce
            WHERE ce.variant_id = ? AND ce.click_order = 1
        """, (variant_id,))

        rows = cursor.fetchall()
        if not rows:
            return pd.DataFrame(columns=['x', 'y', 'time', 'element'])

        return pd.DataFrame([
            {'x': r['x_coordinate'], 'y': r['y_coordinate'],
             'time': r['time_from_start'], 'element': r['element_label']}
            for r in rows
        ])


# =============================================================================
# VISUAL FEEDBACK OPERATIONS
# =============================================================================

def record_visual_feedback(
    session_id: int,
    variant_id: int,
    feedback_type: str,
    rating: Optional[float] = None,
    comment: Optional[str] = None,
    element_id: Optional[str] = None,
    x: Optional[float] = None,
    y: Optional[float] = None
) -> int:
    """
    Record visual feedback from a participant.

    Args:
        session_id: The session this feedback belongs to
        variant_id: The variant being rated
        feedback_type: Type of feedback (aesthetic, clarity, preference, etc.)
        rating: Numeric rating
        comment: Text comment
        element_id: Optional element being rated
        x, y: Optional coordinates for location-specific feedback

    Returns:
        The ID of the recorded feedback
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO visual_feedback
            (session_id, variant_id, feedback_type, rating, comment,
             element_id, x_coordinate, y_coordinate)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (session_id, variant_id, feedback_type, rating, comment, element_id, x, y))
        return cursor.lastrowid


def get_visual_feedback(variant_id: int, feedback_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """Get visual feedback for a variant."""
    with get_connection() as conn:
        cursor = conn.cursor()

        if feedback_type:
            cursor.execute("""
                SELECT * FROM visual_feedback
                WHERE variant_id = ? AND feedback_type = ?
                ORDER BY created_at
            """, (variant_id, feedback_type))
        else:
            cursor.execute("""
                SELECT * FROM visual_feedback WHERE variant_id = ? ORDER BY created_at
            """, (variant_id,))

        return [dict(row) for row in cursor.fetchall()]


def get_visual_feedback_summary(experiment_id: int) -> pd.DataFrame:
    """Get aggregated visual feedback summary per variant."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                v.id as variant_id,
                v.name as variant_name,
                vf.feedback_type,
                COUNT(vf.id) as response_count,
                AVG(vf.rating) as avg_rating,
                MIN(vf.rating) as min_rating,
                MAX(vf.rating) as max_rating
            FROM variants v
            LEFT JOIN visual_feedback vf ON v.id = vf.variant_id
            WHERE v.experiment_id = ?
            GROUP BY v.id, v.name, vf.feedback_type
            ORDER BY v.is_control DESC, v.id
        """, (experiment_id,))

        rows = cursor.fetchall()
        if not rows:
            return pd.DataFrame()

        return pd.DataFrame([dict(row) for row in rows])


# Initialize database on module import
init_database()
