from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

from builders import build_user_prompt, build_system_prompt
from schema import BatchClassificationResult, News


def classify(
    news_items: list[list[News]],
    categories: list[str],
    model_name: str="qwen3:8b",
    max_concurrency: int = 2,
) -> list[BatchClassificationResult]:
    # model
    llm = ChatOllama(
        model=model_name,
        temperature=0.0,
        num_ctx=4096,
        reasoning=False,
    )
    structured_llm = llm.with_structured_output(BatchClassificationResult)

    # prompt
    system_prompt = build_system_prompt(categories)
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{formatted_news_items}"),
    ])

    # define the chain
    chain: RunnableSequence = prompt | structured_llm

    # prepare batch inputs
    batch_inputs = [
        {
            "formatted_news_items": build_user_prompt(items)
        }
        for items in news_items
    ]

    # run the chain in batch mode
    batch_outputs: list[BatchClassificationResult] = chain.batch(
        batch_inputs,
        config = {"max_concurrency": max_concurrency}
    )
    return batch_outputs