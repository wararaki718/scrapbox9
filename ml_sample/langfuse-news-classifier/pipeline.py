from langfuse import get_client, observe
from langfuse.langchain import CallbackHandler

from evaluate import Evaluator
from postprocess import Postprocessor
from workflows import NewsClassificationWorkflow


class NewsClassificationPipeline:
    def __init__(
        self,
        workflow: NewsClassificationWorkflow,
        evaluator: Evaluator,
        metadata: dict | None = None,
    ) -> None:
        self._workflow = workflow
        self._evaluator = evaluator
        self._postprocessor = Postprocessor()
        self._metadata = metadata or {}

    # ルート Trace: LangGraph / LLM 呼び出しをこの配下にネストし、評価スコアを付与する
    # 入力のニュース本文は generation 側で記録されるため、ここでは capture しない
    @observe(name="news-classification-pipeline", capture_input=False)
    def run(self, batch_inputs: list[dict[str, str]], y_true: list[str]) -> list[str]:
        langfuse = get_client()
        langfuse.update_current_span(
            metadata={
                **self._metadata,
                "n_samples": len(y_true),
                "n_batches": len(batch_inputs),
            },
        )

        # LLM 推論（CallbackHandler により graph / node / generation が記録される）
        batch_preds = self._workflow.run(batch_inputs, callbacks=[CallbackHandler()])
        y_preds = self._postprocessor.transform(batch_preds)

        for name, value in self._evaluator.evaluate(y_true, y_preds).items():
            langfuse.score_current_trace(name=name, value=value)

        return y_preds
