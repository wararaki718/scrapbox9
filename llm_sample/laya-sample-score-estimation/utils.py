from schema import Result


def get_labels() -> list[str]:
    return [
        "非常にネガティブ",
        "ネガティブ",
        "ニュートラル",
        "ポジティブ",
        "非常にポジティブ",
    ]


def get_texts() -> list[str]:
    return [
        "この商品は非常に素晴らしい。購入して本当に良かった。",
        "特に良くも悪くもない普通の商品だった。",
        "品質が悪く、二度と購入したくない。"
    ]


def show_results(results: list[Result]) -> None:
    for result in results:
        print(f"Score: {result.score}")
        label = max(result.probabilities, key=result.probabilities.get) 
        print(f"Predicted label: {result.legend[label]}")
        print(f"Probabilities: {result.probabilities}")
        print()
