from sklearn.metrics import classification_report
from tqdm import tqdm

from fetch import fetch_news
from postprocessor import Postprocessor
from preprocessors import Preprocessor
from workflows import HierarchicalClassifierWorkflow


def main() -> None:
    # 1. Fetch and preprocess news data
    test_data = fetch_news()
    preprocessor = Preprocessor()
    X, y_true_minors, y_true_majors, hierarchy = preprocessor.transform(test_data, n_samples=20)
    print("構築されたカテゴリ階層:", hierarchy, "\n")
   
    # 2. inference (classify_major -> classify_minor)
    workflow = HierarchicalClassifierWorkflow(hierarchy=hierarchy, model_name="qwen3:8b")
    major_preds: list[str | None] = []
    minor_preds: list[str | None] = []
    for news in tqdm(X):
        pred_major, pred_minor = workflow.run(news)
        major_preds.append(pred_major)
        minor_preds.append(pred_minor)

    # 3. postprocessing
    postprocessor = Postprocessor()
    y_pred_majors = postprocessor.transform(major_preds)
    y_pred_minors = postprocessor.transform(minor_preds)

    # 4. evaluation
    print("=== major ===")
    print(classification_report(y_true_majors, y_pred_majors, labels=list(hierarchy.keys()), zero_division=0))
    print("=== minor ===")
    print(classification_report(y_true_minors, y_pred_minors, labels=test_data.target_names, zero_division=0))
    print("DONE")


if __name__ == "__main__":
    main()
