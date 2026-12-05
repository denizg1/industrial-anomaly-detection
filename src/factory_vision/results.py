"""SQLite log for inspections produced by the local camera station."""

import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from .domain import Category, CategoryThreshold


FIELDS = (
    "product_id", "category", "source", "inspected_at", "image_path", "model_id",
    "score", "tau", "delta", "decision", "baseline_decision", "reason", "error",
    "error_detail", "acquisition_ms", "inference_ms", "decision_ms", "remaining_ms",
    "required_ms", "deadline_met", "rejected_on_time",
)


class InspectionLog:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    sequence INTEGER PRIMARY KEY,
                    product_id TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL,
                    inspected_at TEXT NOT NULL,
                    image_path TEXT,
                    model_id TEXT,
                    score REAL,
                    tau REAL,
                    delta REAL,
                    decision TEXT NOT NULL,
                    baseline_decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    error TEXT,
                    error_detail TEXT,
                    acquisition_ms REAL NOT NULL,
                    inference_ms REAL,
                    decision_ms REAL NOT NULL,
                    remaining_ms REAL NOT NULL,
                    required_ms REAL NOT NULL,
                    deadline_met INTEGER NOT NULL,
                    rejected_on_time INTEGER NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS threshold_overrides (
                    model_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tau TEXT NOT NULL,
                    delta TEXT NOT NULL,
                    PRIMARY KEY (model_id, category)
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def add(self, row: dict, *, idempotent=False) -> None:
        names = ", ".join(FIELDS)
        values = ", ".join(f":{name}" for name in FIELDS)
        conflict = " ON CONFLICT(product_id) DO NOTHING" if idempotent else ""
        with closing(self._connect()) as connection, connection:
            connection.execute(f"INSERT INTO inspections ({names}) VALUES ({values}){conflict}", row)

    def recent(self) -> dict:
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN")
            summary = {"PASS": 0, "REJECT": 0, "REVIEW": 0}
            summary.update(dict(connection.execute(
                "SELECT decision, count(*) FROM inspections GROUP BY decision"
            )))
            rows = connection.execute(
                f"SELECT {', '.join(FIELDS)} FROM inspections ORDER BY sequence DESC LIMIT 50"
            )
            return {"counts": summary, "records": [dict(row) for row in rows]}

    def export_rows(self) -> list[dict]:
        with closing(self._connect()) as connection:
            rows = connection.execute(f"SELECT {', '.join(FIELDS)} FROM inspections ORDER BY sequence")
            return [dict(row) for row in rows]

    def threshold_overrides(self, model_id: str) -> dict[Category, CategoryThreshold]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT category, tau, delta FROM threshold_overrides WHERE model_id = ?", (model_id,)
            )
            return {
                Category(row["category"]): CategoryThreshold(Decimal(row["tau"]), Decimal(row["delta"]))
                for row in rows
            }

    def set_threshold(self, model_id: str, category: Category, threshold: CategoryThreshold) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                INSERT INTO threshold_overrides (model_id, category, tau, delta)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (model_id, category) DO UPDATE SET tau = excluded.tau, delta = excluded.delta
            """, (model_id, category.value, str(threshold.tau), str(threshold.delta)))

    def reset_threshold(self, model_id: str, category: Category) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM threshold_overrides WHERE model_id = ? AND category = ?", (model_id, category.value)
            )
