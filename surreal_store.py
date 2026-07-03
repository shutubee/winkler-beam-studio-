"""
surreal_store.py

SurrealDB data store adapter for WinklerBeam Studio.

Usage idea:
- Python/NumPy solves the beam.
- SurrealDB stores the engineering workflow memory:
  projects, beam models, foundation models, load cases, solver runs,
  result summaries, validation cases, and report metadata.

Install:
    pip install surrealdb numpy

Start local SurrealDB separately, for example:
    surreal start --user root --pass root memory
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import math


@dataclass
class SurrealSettings:
    url: str = "ws://localhost:8000"
    namespace: str = "winklerbeam"
    database: str = "studio"
    username: str = "root"
    password: str = "root"


def to_jsonable(value: Any) -> Any:
    """Convert NumPy/scientific values to ordinary JSON-like values."""
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None

    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value

    return value


def downsample_series(values: Iterable[float], max_points: int = 1000) -> list[float]:
    """Keep result records small enough for a prototype database."""
    vals = list(values)
    if len(vals) <= max_points:
        return [float(v) for v in vals]

    step = max(1, len(vals) // max_points)
    sampled = vals[::step]

    # Preserve final endpoint if slicing skipped it.
    if sampled[-1] != vals[-1]:
        sampled.append(vals[-1])

    return [float(v) for v in sampled]


class WinklerSurrealStore:
    """Synchronous SurrealDB adapter for the WinklerBeam Studio prototype."""

    def __init__(self, settings: SurrealSettings | None = None) -> None:
        self.settings = settings or SurrealSettings()
        self.db = None
        self.RecordID = None

    def connect(self) -> "WinklerSurrealStore":
        try:
            from surrealdb import RecordID, Surreal
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Missing SurrealDB Python SDK. Install it with: pip install surrealdb"
            ) from exc

        self.RecordID = RecordID
        self.db = Surreal(self.settings.url)
        self.db.connect()
        self.db.use(self.settings.namespace, self.settings.database)
        self.db.signin(
            {"username": self.settings.username, "password": self.settings.password}
        )
        return self

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None

    def __enter__(self) -> "WinklerSurrealStore":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def setup_schema(self, schema_path: str | Path | None = None) -> Any:
        """Execute the SurrealQL schema file."""
        self._require_db()
        if schema_path is None:
            schema_path = Path(__file__).with_name("surreal_schema.surql")
        schema_text = Path(schema_path).read_text(encoding="utf-8")
        return self.db.query(schema_text)

    def create_project(
        self,
        name: str,
        site: str | None = None,
        client: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._create(
            "project",
            {
                "name": name,
                "site": site,
                "client": client,
                "description": description,
                "tags": tags or [],
            },
        )

    def create_beam_model(
        self,
        project_id: Any,
        name: str,
        length_m: float,
        EI_Nm2: float,
        n_nodes: int = 201,
        left_support: str = "pinned",
        right_support: str = "pinned",
        notes: str | None = None,
    ) -> dict[str, Any]:
        return self._create(
            "beam_model",
            {
                "project_id": self.as_record_id(project_id),
                "name": name,
                "length_m": float(length_m),
                "EI_Nm2": float(EI_Nm2),
                "n_nodes": int(n_nodes),
                "left_support": left_support,
                "right_support": right_support,
                "notes": notes,
            },
        )

    def create_foundation_model(
        self,
        beam_id: Any,
        winkler_k_N_per_m2: float,
        model_type: str = "winkler",
        pasternak_G_N: float | None = None,
        nonlinear_cutoff: bool = False,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._create(
            "foundation_model",
            {
                "beam_id": self.as_record_id(beam_id),
                "model_type": model_type,
                "winkler_k_N_per_m2": float(winkler_k_N_per_m2),
                "pasternak_G_N": None if pasternak_G_N is None else float(pasternak_G_N),
                "nonlinear_cutoff": bool(nonlinear_cutoff),
                "settings": settings or {},
            },
        )

    def create_load_case(
        self,
        beam_id: Any,
        name: str,
        load_type: str = "static",
        point_loads: list[dict[str, float]] | None = None,
        uniform_loads: list[dict[str, float]] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        return self._create(
            "load_case",
            {
                "beam_id": self.as_record_id(beam_id),
                "name": name,
                "load_type": load_type,
                "point_loads": point_loads or [],
                "uniform_loads": uniform_loads or [],
                "notes": notes,
            },
        )

    def create_solver_run(
        self,
        beam_id: Any,
        foundation_id: Any | None = None,
        load_case_id: Any | None = None,
        method: str = "finite_difference_winkler_v0",
        status: str = "completed",
        input_snapshot: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "beam_id": self.as_record_id(beam_id),
            "foundation_id": None if foundation_id is None else self.as_record_id(foundation_id),
            "load_case_id": None if load_case_id is None else self.as_record_id(load_case_id),
            "method": method,
            "status": status,
            "input_snapshot": to_jsonable(input_snapshot or {}),
            "completed_at": "time::now()",
            "notes": notes,
        }

        # Use query for completed_at so SurrealDB evaluates time::now().
        self._require_db()
        result = self.db.query(
            """
            CREATE solver_run CONTENT {
                beam_id: $beam_id,
                foundation_id: $foundation_id,
                load_case_id: $load_case_id,
                method: $method,
                status: $status,
                input_snapshot: $input_snapshot,
                completed_at: time::now(),
                notes: $notes
            };
            """,
            payload,
        )
        return self._first_record(result)

    def save_result_set(
        self,
        run_id: Any,
        solver_result: dict[str, Any],
        report_uri: str | None = None,
        max_points: int = 1000,
    ) -> dict[str, Any]:
        x = downsample_series(to_jsonable(solver_result.get("x", [])), max_points)
        w = downsample_series(to_jsonable(solver_result.get("w", [])), max_points)
        theta = downsample_series(to_jsonable(solver_result.get("theta", [])), max_points)
        M = downsample_series(to_jsonable(solver_result.get("M", [])), max_points)
        V = downsample_series(to_jsonable(solver_result.get("V", [])), max_points)
        reaction = downsample_series(to_jsonable(solver_result.get("reaction", [])), max_points)

        metrics = {
            "max_deflection_m": max(w) if w else None,
            "min_deflection_m": min(w) if w else None,
            "max_abs_deflection_m": max((abs(v) for v in w), default=None),
            "max_abs_moment_Nm": max((abs(v) for v in M), default=None),
            "max_abs_shear_N": max((abs(v) for v in V), default=None),
            "num_points_stored": len(x),
            "EI_Nm2": to_jsonable(solver_result.get("EI")),
            "dx_m": to_jsonable(solver_result.get("dx")),
        }

        return self._create(
            "result_set",
            {
                "run_id": self.as_record_id(run_id),
                "metrics": to_jsonable(metrics),
                "x": x,
                "w": w,
                "theta": theta,
                "M": M,
                "V": V,
                "reaction": reaction,
                "report_uri": report_uri,
            },
        )

    def create_report(
        self,
        project_id: Any,
        title: str,
        uri: str,
        run_id: Any | None = None,
        format: str = "pdf",
    ) -> dict[str, Any]:
        return self._create(
            "report",
            {
                "project_id": self.as_record_id(project_id),
                "run_id": None if run_id is None else self.as_record_id(run_id),
                "title": title,
                "format": format,
                "uri": uri,
            },
        )

    def list_projects(self) -> Any:
        self._require_db()
        return self.db.query("SELECT * FROM project ORDER BY created_at DESC;")

    def list_runs_for_beam(self, beam_id: Any) -> Any:
        self._require_db()
        return self.db.query(
            """
            SELECT *, ->result_set AS results
            FROM solver_run
            WHERE beam_id = $beam_id
            ORDER BY started_at DESC;
            """,
            {"beam_id": self.as_record_id(beam_id)},
        )

    def as_record_id(self, value: Any) -> Any:
        """Accept RecordID, 'table:id' strings, or records containing an id field."""
        self._require_record_id()

        if isinstance(value, self.RecordID):
            return value

        if isinstance(value, dict) and "id" in value:
            value = value["id"]

        text = str(value)
        if ":" not in text:
            raise ValueError(
                f"Expected a SurrealDB record id like 'project:abc123', got {text!r}"
            )
        return self.RecordID.parse(text)

    def _create(self, table: str, data: dict[str, Any]) -> dict[str, Any]:
        self._require_db()
        result = self.db.create(table, to_jsonable(data))
        return self._first_record(result)

    def _first_record(self, result: Any) -> dict[str, Any]:
        """Handle SDK return shape differences defensively."""
        if isinstance(result, list):
            if not result:
                raise RuntimeError("SurrealDB returned an empty result.")
            item = result[0]
            if isinstance(item, dict) and "result" in item and isinstance(item["result"], list):
                if not item["result"]:
                    raise RuntimeError("SurrealDB returned an empty nested result.")
                return item["result"][0]
            return item

        if isinstance(result, dict) and "result" in result and isinstance(result["result"], list):
            if not result["result"]:
                raise RuntimeError("SurrealDB returned an empty nested result.")
            return result["result"][0]

        if isinstance(result, dict):
            return result

        raise RuntimeError(f"Unexpected SurrealDB result shape: {type(result)!r}: {result!r}")

    def _require_db(self) -> None:
        if self.db is None:
            raise RuntimeError("Call connect() first, or use 'with WinklerSurrealStore(...) as store:'.")

    def _require_record_id(self) -> None:
        if self.RecordID is None:
            raise RuntimeError("Call connect() first before parsing RecordID values.")
