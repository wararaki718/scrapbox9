def get_data_criteria() -> tuple[list[str], list[str]]:
    criteria = [
        "No urgency",
        "Low urgency",
        "Moderate urgency",
        "High urgency",
        "Extremely urgent",
    ]

    data = [
        "My package has not arrived for two weeks. I need it urgently."
    ]
    return data, criteria
