from dotenv import load_dotenv
from langfuse import get_client

from pipeline import run_pipeline


def main() -> None:
    load_dotenv()
    langfuse = get_client()

    sample_text = "  The new local inference pipeline is super fast and reliable!  "
    result = run_pipeline(raw_text=sample_text, expected_label="positive")

    print(f"Result: {result.model_dump()}")

    # スクリプト終了前にバッファ内のトレースを確実に送信
    langfuse.flush()
    print("DONE")


if __name__ == "__main__":
    main()
