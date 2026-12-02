from sklearn.metrics import classification_report

from classifier import QwenMultiLabelClassifier
from fetch import fetch_news
from postprocess import Postprocessor
from preprocess import Preprocessor
from prompts import UserPromptBuilder


def main() -> None:
    # define categories
    categories = [
        "sci.space",          # 宇宙科学
        "rec.autos",          # 自動車
        "comp.graphics",      # コンピュータグラフィックス
        "talk.politics.misc", # 政治
    ]

    # 1. Fetch and preprocess news data
    test_data = fetch_news(categories)
    preprocessor = Preprocessor()
    X_batches, y_true = preprocessor.transform(test_data, n_samples=20, batch_size=5)

    # 2. Prepare batch inputs
    user_prompt_builder = UserPromptBuilder()
    batch_inputs = user_prompt_builder.build(X_batches)

    # 3. inference
    classifier = QwenMultiLabelClassifier(categories, model_name="qwen3:8b")
    batch_preds = classifier.predict(batch_inputs)

    # 4. postprocessing
    postprocessor = Postprocessor()
    y_preds = postprocessor.transform(batch_preds)

    # 5. evaluation
    print(classification_report(y_true, y_preds, labels=categories, zero_division=0))
    print("DONE")


if __name__ == "__main__":
    main()