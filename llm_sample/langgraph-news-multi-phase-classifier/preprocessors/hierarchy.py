from collections import defaultdict


class HierarchyBuilder:
    def build(self, labels: list[str]) -> dict[str, list[str]]:
        """'sci.space' のようなドット区切りラベルから 大カテゴリ -> [小カテゴリ一覧] の辞書を作る"""
        hierarchy: dict[str, list[str]] = defaultdict(list)
        for label in sorted(labels):
            major = label.split(".")[0]
            hierarchy[major].append(label)
        return dict(hierarchy)
