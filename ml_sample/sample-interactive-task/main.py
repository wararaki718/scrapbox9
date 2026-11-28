import argparse
import json
from collections.abc import Callable
from uuid import uuid4

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from ollama import ResponseError
from pydantic import ValidationError

from llm import create_extractor
from workflow import create_workflow


def run_interactive(graph, thread_id=None, input_fn: Callable = input, output: Callable = print) -> int:
    config = {"configurable": {"thread_id": thread_id or str(uuid4())}}
    output("企業検索の条件を入力してください。終了するには exit と入力してください。")
    while True:
        try:
            text = input_fn("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            output("\n終了します。")
            return 0
        if text.lower() in {"exit", "quit"}:
            return 0
        if not text:
            continue
        try:
            result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
        except (httpx.HTTPError, ResponseError, OutputParserException, ValidationError, ValueError, TimeoutError) as error:
            output(f"処理に失敗しました: {error}")
            continue
        output(f"Assistant> {result['messages'][-1].content}")
        if result["dialogue_status"] == "completed":
            output(json.dumps(result["search_conditions"].model_dump(), ensure_ascii=False, indent=2))
            return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="企業検索条件の対話型抽出")
    parser.add_argument("--thread-id", help="プロセス内の会話識別子")
    args = parser.parse_args()
    return run_interactive(create_workflow(create_extractor()), thread_id=args.thread_id)


if __name__ == "__main__":
    raise SystemExit(main())
