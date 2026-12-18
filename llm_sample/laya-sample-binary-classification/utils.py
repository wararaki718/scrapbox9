from schema import Result


def get_text() -> str:
    sample_text = (
        "NASA's James Webb Space Telescope captured infrared images of an exoplanet, "
        "helping software engineers optimize the telescope's onboard compression algorithms."
    )
    return sample_text


def get_labels() -> dict[str, str]:
    # 1つのテキストに対して複数の二値判定（マルチラベル分類）を1回で実行
    target_labels = {
        "space": "Is this text about space, astronomy, or astrophysics?",
        "software": "Is this text about software, algorithms, or programming?",
        "sports": "Is this text about sports or athletic competitions?",
    }
    return target_labels


def show_results(results: dict[str, Result]) -> None:
    for label, result in results.items():
        print(f"Label: {label}")
        print(f"  Type: {result.type}")
        print(f"  Confidence: {result.noul}")
        print()
