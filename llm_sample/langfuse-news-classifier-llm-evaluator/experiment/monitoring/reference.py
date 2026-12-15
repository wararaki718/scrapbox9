import json
from pathlib import Path
from typing import Any

# experiment/main.py が書き、serving/monitor_drift.py が読むため、アプリ共通のルートに置く
REFERENCE_PATH = Path(__file__).resolve().parents[2] / "reference.json"


def save_reference(reference: dict[str, Any], path: Path = REFERENCE_PATH) -> None:
    path.write_text(json.dumps(reference, indent=2, ensure_ascii=False))


def load_reference(path: Path = REFERENCE_PATH) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"reference not found: {path}. run `python main.py` first.")
    return json.loads(path.read_text())
