import os

from dotenv import load_dotenv
from langfuse import get_client

from dataset import DATASET_NAME
from llm_judge import LangfuseAdminClient, LlmJudgeConfigBuilder


def main() -> None:
    load_dotenv()
    langfuse = get_client()

    try:
        dataset = langfuse.get_dataset(DATASET_NAME)
    except Exception as e:
        raise SystemExit(
            f"dataset '{DATASET_NAME}' not found. run `python register_dataset.py` first. ({e})"
        )

    # judge は Langfuse worker（コンテナ）から呼ばれるため、ホストの Ollama を host.docker.internal で参照する
    builder = LlmJudgeConfigBuilder(
        model_name=os.environ.get("JUDGE_MODEL_NAME", "qwen3:8b"),
        ollama_base_url=os.environ.get("JUDGE_OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1"),
    )
    client = LangfuseAdminClient()

    connection = client.upsert_llm_connection(builder.llm_connection())
    print(f"llm connection: provider={connection['provider']}, baseURL={connection.get('baseURL')}")

    evaluator = client.upsert_evaluator(builder.evaluator())
    print(f"evaluator: name={evaluator['name']}, id={evaluator['id']}, status={evaluator.get('status')}")

    rule = client.upsert_evaluation_rule(builder.evaluation_rule(evaluator["id"], dataset.id))
    print(f"evaluation rule: name={rule['name']}, id={rule['id']}, enabled={rule['enabled']}")

    print("DONE")


if __name__ == "__main__":
    main()
