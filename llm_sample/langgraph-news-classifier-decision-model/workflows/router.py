from typing import Literal

from .state import ClassifierState


class RetryRouter:
    def __init__(self, max_attempts: int = 3) -> None:
        self._max_attempts = max_attempts

    def __call__(self, state: ClassifierState) -> Literal["retry", "done"]:
        if state["pending_items"] and state["attempt"] < self._max_attempts:
            return "retry"
        return "done"
