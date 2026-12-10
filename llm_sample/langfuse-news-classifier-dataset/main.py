from dotenv import load_dotenv
from langfuse import get_client

from fetch import fetch_news
from evaluate import Evaluator
from pipeline import NewsClassificationPipeline
from preprocess import Preprocessor
from prompts import UserPromptBuilder
from workflows import NewsClassificationWorkflow


def main() -> None:
    load_dotenv()
    langfuse = get_client()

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

    # 3. inference, postprocessing and evaluation (traced by Langfuse)
    model_name = "qwen3:8b"
    workflow = NewsClassificationWorkflow(categories, model_name=model_name)
    pipeline = NewsClassificationPipeline(
        workflow,
        Evaluator(categories),
        metadata={"model_name": model_name, "categories": categories},
    )
    pipeline.run(batch_inputs, y_true)

    # send buffered traces before exit
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
