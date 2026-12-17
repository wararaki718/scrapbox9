from sklearn.metrics import classification_report

from fetch import fetch_emotion_dataset
from postprocess import Postprocessor
from preprocess import Preprocessor
from workflows import EmotionClassificationWorkflow


def main() -> None:
    emotion_columns = [
        "anger", "anticipation", "disgust", "fear", "joy",
        "love", "optimism", "pessimism", "sadness", "surprise", "trust"
    ]

    # fetch and preprocess the validation dataset
    dataset = fetch_emotion_dataset()
    preprocessor = Preprocessor()
    X_validations, Y = preprocessor.transform(
        dataset["validation"],
        emotion_columns,
        language="En",
        n_samples=30,
    )

    # inference (classify -> validate -> retry missing tweets)
    workflow = EmotionClassificationWorkflow(
        categories=emotion_columns,
        model_name="laya",
        threshold=0.5,
        max_attempts=3,
    )
    batch_predictions = workflow.run(X_validations)

    # postprocess
    postprocessor = Postprocessor(categories=emotion_columns)
    postprocessor.fit(emotion_columns)

    Y_preds = postprocessor.transform(
        X_validations,
        batch_predictions,
    )

    # evaluate
    print(classification_report(Y, Y_preds, target_names=emotion_columns, zero_division=0))

    print("DONE")


if __name__ == "__main__":
    main()
