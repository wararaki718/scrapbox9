def get_data_criteria() -> tuple[list[str], dict[str, str]]:
    criteria = {
        "true": "The inquiry is related to billing or payment.",
        "false": "The inquiry is not related to billing or payment.",
    }

    data = [
        "My package has not arrived yet.",
        "I was charged twice for my order.",
        "I want to return the product.",
        "I cannot log in to my account.",
        "My package is missing and I want a refund.",
    ]
    return data, criteria
