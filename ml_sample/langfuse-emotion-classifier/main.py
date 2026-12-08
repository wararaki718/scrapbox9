from dotenv import load_dotenv
from langfuse import get_client
from sklearn.metrics import classification_report

from evaluate import Evaluator
from fetch import fetch_emotion_dataset
from pipeline import EmotionClassificationPipeline
from postprocess import Postprocessor
from preprocess import Preprocessor
from workflows import EmotionClassificationWorkflow


def main() -> None:
    load_dotenv()
    langfuse = get_client()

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

    # postprocessor
    postprocessor = Postprocessor(categories=emotion_columns)
    postprocessor.fit(emotion_columns)

    # inference (classify -> validate -> retry missing tweets), postprocessing and evaluation (traced by Langfuse)
    model_name = "qwen3:8b"
    max_attempts = 3
    workflow = EmotionClassificationWorkflow(
        categories=emotion_columns,
        model_name=model_name,
        max_attempts=max_attempts,
    )
    pipeline = EmotionClassificationPipeline(
        workflow,
        postprocessor,
        Evaluator(),
        metadata={
            "model_name": model_name,
            "categories": emotion_columns,
            "max_attempts": max_attempts,
        },
    )
    Y_preds = pipeline.run(X_validations, Y)

    # evaluate
    print(classification_report(Y, Y_preds, target_names=emotion_columns, zero_division=0))

    # send buffered traces before exit
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
