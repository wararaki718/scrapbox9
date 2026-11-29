from sklearn.metrics import classification_report
from tqdm import tqdm

from classify import classify
from fetch import fetch_news
from postprocess import postprocess
from preprocess import preprocess


def main() -> None:
    categories = [
        "sci.space",          # 宇宙科学
        "rec.autos",          # 自動車
        "comp.graphics",      # コンピュータグラフィックス
        "talk.politics.misc", # 政治
    ]

    # 1. データ取得と前処理（例: 10件を5件×2バッチに分割）
    test_data = fetch_news(categories)
    X_batches, y_true = preprocess(test_data, n_samples=20, batch_size=5)

    # 2. バッチごとに推論を実行
    y_preds: list[str] = []
    for batch_texts in tqdm(X_batches):
        batch_preds = classify(batch_texts, categories, model_name="qwen3:8b")
        y_preds.extend(postprocess(batch_preds))

    # 3. 評価レポート出力
    print(classification_report(y_true, y_preds, labels=categories, zero_division=0))
    print("DONE")


if __name__ == "__main__":
    main()