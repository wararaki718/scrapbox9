from sklearn.metrics import classification_report
from sklearn.preprocessing import MultiLabelBinarizer

from classify import MultiLabelClassifier
from fetch import fetch_emotion_dataset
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
        dataset["validation"].select(range(10)),
        emotion_columns,
    )

    # classify the validation set in batches
    classifier = MultiLabelClassifier(categories=emotion_columns, batch_size=5)
    predictions = classifier.classify(X_validations)

    # postprocess
    mlb = MultiLabelBinarizer(classes=emotion_columns)
    Y_preds = mlb.fit_transform(predictions) 

    # evaluate
    print(classification_report(Y, Y_preds, target_names=emotion_columns, zero_division=0))

    print("DONE")


if __name__ == "__main__":
    main()
