def get_data_criteria() -> tuple[list[str], dict[str, str]]:
    criteria = {
        "shipping": "Delivery, shipping and package tracking",
        "billing": "Billing, payment and refunds",
        "returns": "Returns, exchanges and cancellations",
        "technical": "Login issues and technical problems",
    }

    data = [
        "My package has not arrived. I want to cancel the order and get a refund."
    ]
    return data, criteria
