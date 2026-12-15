import argparse
import random
from datetime import datetime
from types import SimpleNamespace

from dotenv import load_dotenv
from langfuse import get_client, propagate_attributes
from tqdm import tqdm

from dataset import CATEGORIES
from fetch import fetch_news
from task import NewsClassificationTask
from workflows import NewsClassificationWorkflow

TRACE_NAME = "news-classification"


def _non_empty(texts: list[str]) -> list[str]:
    return [t.strip() for t in texts if t.strip()]


def load_texts(n: int, drift_categories: list[str], drift_ratio: float, seed: int = 42) -> list[str]:
    # 本番を模擬するため train subset を使い、正解ラベルは捨てる
    n_drift = int(n * drift_ratio) if drift_categories else 0
    texts = _non_empty(fetch_news(CATEGORIES, subset="train").data)[: n - n_drift]
    if n_drift:
        # 分類器の対象外カテゴリを混ぜて入力分布のドリフトを再現する
        texts += _non_empty(fetch_news(drift_categories, subset="train").data)[:n_drift]
    random.Random(seed).shuffle(texts)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="simulate production inference (no ground truth)")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--drift-categories", nargs="*", default=[], help="e.g. sci.med rec.sport.hockey")
    parser.add_argument("--drift-ratio", type=float, default=0.5)
    args = parser.parse_args()

    load_dotenv()
    langfuse = get_client()

    model_name = "qwen3:8b"
    task = NewsClassificationTask(NewsClassificationWorkflow(CATEGORIES, model_name=model_name))
    texts = load_texts(args.n, args.drift_categories, args.drift_ratio)

    session_id = f"prod-{datetime.now():%Y%m%d-%H%M%S}"
    metadata = {"model_name": model_name, "drift_categories": ",".join(args.drift_categories)}
    for text in tqdm(texts):
        with propagate_attributes(session_id=session_id, tags=["production"], metadata=metadata), \
             langfuse.start_as_current_observation(name=TRACE_NAME, input={"text": text}) as span:
            try:
                span.update(output=task(item=SimpleNamespace(input={"text": text})))
            except Exception as e:
                # 構造化出力の失敗なども本番では起こりうるので、止めずに記録する
                span.update(level="ERROR", status_message=str(e))

    langfuse.flush()
    print(f"classified {len(texts)} items")
    print(f"session_id={session_id}")


if __name__ == "__main__":
    main()
