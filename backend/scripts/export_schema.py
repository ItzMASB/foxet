"""Export schemas/timeline.schema.json from the authoritative Pydantic Timeline model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.timeline import export_timeline_json_schema  # noqa: E402


def main() -> Path:
    schema = export_timeline_json_schema()
    output_path = REPO_ROOT / "schemas" / "timeline.schema.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    written = main()
    print(f"Exported schema to {written}")
