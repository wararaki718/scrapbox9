from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langfuse import observe
from langfuse.langchain import CallbackHandler

from schema import SentimentResult


# 3. 確率論的な LLM 推論ステップ（LangChain CallbackHandler で Generation を詳細記録）
@observe(name="classify-sentiment")
def classify_sentiment(cleaned_text: str, model_name: str = "qwen3:8b") -> SentimentResult:
    langfuse_handler = CallbackHandler()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Classify the sentiment of the user's text into positive, negative, or neutral."),
        ("human", "{text}"),
    ])
    llm = ChatOllama(model=model_name, temperature=0.0, reasoning=False)
    chain = prompt | llm.with_structured_output(SentimentResult)

    # config に callbacks を渡すことで、現在の @observe トレース配下に LLM 呼び出しがネストされる
    return chain.invoke(
        {"text": cleaned_text},
        config={"callbacks": [langfuse_handler]},
    )
