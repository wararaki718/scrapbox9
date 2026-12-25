def get_data_criteria() -> tuple[list[str], dict[str, str]]:
    criteria = {
        "shipping": "配送、配達、荷物の追跡",
        "billing": "請求、支払い、返金",
        "returns": "返品、交換、キャンセル",
        "technical": "ログイン、システム障害、技術的な問題",
    }

    data = [
        "My package has not arrived yet.",
        "I was charged twice for my order.",
        "I want to return the product.",
        "I cannot log in to my account.",
        "My package is missing and I want a refund.",
    ]
    return data, criteria
