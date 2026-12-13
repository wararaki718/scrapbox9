from sklearn.utils import Bunch

from schema import News
from .hierarchy import HierarchyBuilder
from .text import TextCleaner


class Preprocessor:
    def __init__(self, max_chars: int = 1200) -> None:
        self._text_cleaner = TextCleaner(max_chars=max_chars)
        self._hierarchy_builder = HierarchyBuilder()

    def transform(
        self,
        data: Bunch,
        n_samples: int = 20,
    ) -> tuple[list[News], list[str], list[str], dict[str, list[str]]]:
        # data preprocessing: filter out empty texts and limit to n_samples
        valid_samples = [
            (self._text_cleaner.clean(t), y) for t, y in zip(data.data, data.target) if t.strip()
        ][:n_samples]
        items = [News(item_id=i, text=t) for i, (t, _) in enumerate(valid_samples)]

        # extract true labels for minor and major categories
        y_true_minors: list[str] = [data.target_names[y] for _, y in valid_samples]
        hierarchy = self._hierarchy_builder.build(data.target_names)
        minor_to_major = {minor: major for major, minors in hierarchy.items() for minor in minors}
        y_true_majors: list[str] = [minor_to_major[label] for label in y_true_minors]

        return items, y_true_minors, y_true_majors, hierarchy
