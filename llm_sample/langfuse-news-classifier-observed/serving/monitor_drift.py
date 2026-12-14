import argparse
import json
from typing import Any

from dotenv import load_dotenv
from langfuse import get_client

from dataset import CATEGORIES
from monitoring import js_divergence, load_reference, psi, to_distribution
from main import TRACE_NAME

PSI_WARN, PSI_ALERT = 0.1, 0.2


def _parse_category(output: Any) -> str | None:
    # v2 observations endpoint returns input/output as raw JSON strings
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError:
            return None
    return output.get("category") if isinstance(output, dict) else None


def fetch_predictions(langfuse: Any, session_id: str) -> list[str | None]:
    preds: list[str | None] = []
    cursor = None
    while True:
        res = langfuse.api.observations.get_many(
            session_id=session_id,
            name=TRACE_NAME,
            is_root_observation=True,
            fields="core,basic,io",
            limit=100,
            cursor=cursor,
        )
        preds += [_parse_category(o.output) for o in res.data]
        cursor = res.meta.cursor
        if not cursor:
            return preds


def drift_level(value: float) -> str:
    if value > PSI_ALERT:
        return "ALERT"
    if value > PSI_WARN:
        return "WARN"
    return "OK"


def main() -> None:
    parser = argparse.ArgumentParser(description="detect prediction distribution drift of a production session")
    parser.add_argument("session_id")
    args = parser.parse_args()

    load_dotenv()
    langfuse = get_client()

    reference = load_reference()
    ref = reference["distribution"]
    preds = fetch_predictions(langfuse, args.session_id)
    if not preds:
        raise SystemExit(f"no traces found for session '{args.session_id}'")
    cur = to_distribution(preds, CATEGORIES)

    scores = {"prediction_psi": psi(ref, cur), "prediction_js": js_divergence(ref, cur)}
    # 件数不足による判定かどうかを後から見分けられるよう n も残す
    metadata = {"reference_run": reference["run_name"], "n": len(preds), "n_failed": sum(p is None for p in preds)}
    for name, value in scores.items():
        langfuse.create_score(name=name, value=value, session_id=args.session_id, metadata=metadata)
    langfuse.flush()

    print(f"[{drift_level(scores['prediction_psi'])}] session={args.session_id} {metadata}")
    print(f"  psi={scores['prediction_psi']:.4f} js={scores['prediction_js']:.4f}")
    for label in CATEGORIES:
        print(f"  {label:<20} ref={ref[label]:.3f} cur={cur[label]:.3f}")


if __name__ == "__main__":
    main()
