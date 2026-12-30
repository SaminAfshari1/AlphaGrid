"""Optional localhost-only experiment results API; no trade endpoints."""
from __future__ import annotations

from pathlib import Path
import json

from .registry import list_runs


def create_app(db_path: Path = Path("reports") / "alphagrid_runs.sqlite"):
    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise ImportError("Install the web extras: pip install -e '.[web]'") from exc
    app = FastAPI(title="AlphaGrid local research API", version="0.5.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "paper_research_only": True}

    @app.get("/runs")
    def runs():
        return list_runs(db_path)

    @app.get("/runs/{run_id}/summary")
    def summary(run_id: int):
        item = next((r for r in list_runs(db_path) if r["id"] == run_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Run not found")
        path = Path(item["report_path"]) / "portfolio_summary.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Report unavailable")
        return json.loads(path.read_text(encoding="utf-8"))

    return app


app = None  # Run via create_app; see CLI `serve` for explicit bind to localhost.
