from sklearn.metrics import classification_report
from sklearn.preprocessing import MultiLabelBinarizer

from classify import MultiLabelClassifier
from fetch import fetch_emotion_dataset
from postprocess import Postprocessor
from preprocess import Preprocessor


def main() -> None:
    emotion_columns = [
        "anger", "anticipation", "disgust", "fear", "joy",
        "love", "optimism", "pessimism", "sadness", "surprise", "trust"
    ]

    # fetch and preprocess the validation dataset
    dataset = fetch_emotion_dataset()
    preprocessor = Preprocessor()
    X_validations, Y = preprocessor.transform(
        dataset["validation"].select(range(30)),
        emotion_columns,
    )

    # classify the validation set in batches
    classifier = MultiLabelClassifier(categories=emotion_columns)
    predictions = classifier.classify(X_validations)

    # postprocess
    postprocessor = Postprocessor(categories=emotion_columns)
    postprocessor.fit([emotion_columns])

    Y_preds = postprocessor.transform(
        X_validations,
        predictions
    )

    # evaluate
    print(classification_report(Y, Y_preds, target_names=emotion_columns, zero_division=0))

    print("DONE")


if __name__ == "__main__":
    main()
