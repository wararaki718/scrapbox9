from sklearn.metrics import classification_report

from fetch import fetch_news
from postprocess import Postprocessor
from preprocess import Preprocessor
from schema import CATEGORY_LABEL_MAP
from workflows import NewsClassificationWorkflow


def main() -> None:
    # define categories
    categories = list(CATEGORY_LABEL_MAP.values())

    # 1. Fetch and preprocess news data
    test_data = fetch_news(categories)
    preprocessor = Preprocessor()
    X_batches, y_trues = preprocessor.transform(test_data, n_samples=20, batch_size=5)

    # 2. inference (classify -> validate -> retry missing items)
    short_categories = list(CATEGORY_LABEL_MAP.keys())
    workflow = NewsClassificationWorkflow(short_categories, model_name="qwen3:8b", max_attempts=3)
    batch_preds = workflow.run(X_batches)

    # 3. postprocessing
    postprocessor = Postprocessor()
    y_preds = postprocessor.transform(X_batches, batch_preds)

    # 4. evaluation
    print(classification_report(y_trues, y_preds, labels=categories, zero_division=0))
    print("DONE")


if __name__ == "__main__":
    main()