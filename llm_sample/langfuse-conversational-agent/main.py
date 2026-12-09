import uuid

from dotenv import load_dotenv
from langfuse import get_client
from workflows import SimpleChatWorkflow


def main() -> None:
    load_dotenv()
    langfuse = get_client()
    app = SimpleChatWorkflow(model_name="qwen3:8b")

    # 1回の起動＝1セッションとしてIDを発行
    session_id = f"session-{uuid.uuid4().hex[:8]}"
    print(f"対話を開始します（終了するには 'exit' と入力 / Session ID: {session_id}）\n")

    try:
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            reply = app.send_message(user_input=user_input, session_id=session_id)
            print(f"AI : {reply}\n")
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
