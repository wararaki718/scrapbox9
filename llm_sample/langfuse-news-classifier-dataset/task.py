from typing import Any

from langfuse.langchain import CallbackHandler

from postprocess import Postprocessor
from prompts import UserPromptBuilder
from schema import News
from workflows import NewsClassificationWorkflow


class NewsClassificationTask:
    def __init__(self, workflow: NewsClassificationWorkflow) -> None:
        self._workflow = workflow
        self._user_prompt_builder = UserPromptBuilder()
        self._postprocessor = Postprocessor()

    def __call__(self, *, item: Any, **kwargs: Any) -> dict[str, str]:
        batch_inputs = self._user_prompt_builder.build([[News(item_id=0, text=item.input["text"])]])
        # CallbackHandler により graph / node / generation が実験 trace 配下に記録される
        batch_preds = self._workflow.run(batch_inputs, callbacks=[CallbackHandler()])
        return {"category": self._postprocessor.transform(batch_preds)[0]}
