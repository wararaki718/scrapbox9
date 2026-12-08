from langfuse import get_client, observe
from langfuse.langchain import CallbackHandler

from evaluate import Evaluator
from postprocess import Postprocessor
from schema import Tweet
from workflows import EmotionClassificationWorkflow


class EmotionClassificationPipeline:
    def __init__(
        self,
        workflow: EmotionClassificationWorkflow,
        postprocessor: Postprocessor,
        evaluator: Evaluator,
        metadata: dict | None = None,
    ) -> None:
        self._workflow = workflow
        self._postprocessor = postprocessor
        self._evaluator = evaluator
        self._metadata = metadata or {}

    # ルート Trace: LangGraph / LLM 呼び出しをこの配下にネストし、評価スコアを付与する
    # 入力のツイート本文は generation 側で記録されるため、ここでは capture しない
    @observe(name="emotion-classification-pipeline", capture_input=False)
    def run(self, batches: list[list[Tweet]], Y: list[list[int]]) -> list[list[int]]:
        langfuse = get_client()
        langfuse.update_current_span(
            metadata={
                **self._metadata,
                "n_samples": len(Y),
                "n_batches": len(batches),
            },
        )

        # LLM 推論（CallbackHandler により graph / node / generation が記録される）
        batch_predictions = self._workflow.run(batches, callbacks=[CallbackHandler()])
        Y_preds = self._postprocessor.transform(batches, batch_predictions)

        for name, value in self._evaluator.evaluate(Y, Y_preds).items():
            langfuse.score_current_trace(name=name, value=value)

        return Y_preds
