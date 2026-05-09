import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "datasets.db")


def create_database():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            name      TEXT    NOT NULL UNIQUE,
            downloads INTEGER DEFAULT 0,
            tags      TEXT,
            added_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_path   TEXT,
            target_column  TEXT,
            problem_type   TEXT,
            model_name     TEXT,
            score          REAL,
            score_type     TEXT,
            llm_model      TEXT,
            llm_reason     TEXT,
            run_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS model_comparisons (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_path  TEXT,
            target_column TEXT,
            problem_type  TEXT,
            model_name    TEXT,
            cv_mean       REAL,
            cv_std        REAL,
            rank          INTEGER,
            run_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def insert_dataset(name, downloads=0, tags=""):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO datasets (name, downloads, tags)
        VALUES (?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
            downloads = excluded.downloads,
            tags      = excluded.tags
    """, (name, downloads, tags))
    conn.commit()
    conn.close()


def save_experiment(dataset_path, target_column, problem_type,
                    model_name, score, score_type,
                    llm_model=None, llm_reason=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO experiments
            (dataset_path, target_column, problem_type,
             model_name, score, score_type, llm_model, llm_reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (dataset_path, target_column, problem_type,
          model_name, score, score_type, llm_model, llm_reason))
    conn.commit()
    conn.close()
    print("\n  Result saved to database.")


def save_model_comparison(dataset_path, target_column, problem_type, leaderboard):
    """Save full model comparison leaderboard to DB."""
    conn = sqlite3.connect(DB_PATH)
    for rank, (model_name, cv_mean, cv_std) in enumerate(leaderboard, start=1):
        conn.execute("""
            INSERT INTO model_comparisons
                (dataset_path, target_column, problem_type, model_name, cv_mean, cv_std, rank)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (dataset_path, target_column, problem_type, model_name, cv_mean, cv_std, rank))
    conn.commit()
    conn.close()


def show_experiments():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT id, dataset_path, target_column, model_name, score, score_type, run_at
        FROM experiments
        ORDER BY run_at DESC
    """).fetchall()
    conn.close()

    if not rows:
        print("  No experiments saved yet.")
        return

    print(f"\n  {'ID':<4} {'Dataset':<28} {'Target':<18} {'Model':<25} {'Score':<8} {'Type':<12} Run At")
    print(f"  {'-'*106}")
    for row in rows:
        dataset = os.path.basename(row[1])[:26]
        print(f"  {row[0]:<4} {dataset:<28} {str(row[2]):<18} {str(row[3]):<25} "
              f"{row[4]:<8.4f} {str(row[5]):<12} {row[6]}")


def show_model_comparisons(limit=1):
    """Show the leaderboard from the most recent comparison runs."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT model_name, cv_mean, cv_std, rank, dataset_path, run_at
        FROM model_comparisons
        ORDER BY run_at DESC, rank ASC
        LIMIT ?
    """, (limit * 10,)).fetchall()
    conn.close()

    if not rows:
        print("  No model comparisons saved yet.")
        return

    print(f"\n  {'Rank':<6} {'Model':<28} {'CV Mean':>10}  {'CV Std':>8}  {'Dataset'}")
    print(f"  {'-'*75}")
    for row in rows:
        dataset = os.path.basename(row[4])[:24]
        print(f"  {row[3]:<6} {row[0]:<28} {row[1]:>10.4f}  +/-{row[2]:.4f}  {dataset}")
