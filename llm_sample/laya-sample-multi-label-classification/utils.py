from schema import TextData, Result


def get_data_labels() -> tuple[list[TextData], dict[str, str]]:
    labels = {
        "technology": "Technology, IT, AI, software, semiconductor and digital technologies",
        "finance": "Finance, investment, stocks, banking and economic markets",
        "politics": "Government, elections, political parties, legislation and public policy",
        "sports": "Sports competitions, athletes, teams and sporting events",
        "environment": "Environment, climate change, renewable energy and environmental policy",
    }

    data = [
        TextData(text="A new AI model was announced by a major technology company.", labels=["technology"]),
        TextData(text="The government announced a new economic stimulus package.", labels=["politics", "finance"]),
        TextData(text="The national football team won the international championship.", labels=["sports"]),
        TextData(text="Investors are concerned about rising interest rates and stock prices.", labels=["finance"]),
        TextData(text="The government plans to subsidize solar power and reduce carbon emissions.", labels=["politics", "environment"]),
        TextData(text="A semiconductor company developed a next-generation AI chip.", labels=["technology"]),
        TextData(text="The central bank announced a change in monetary policy.", labels=["finance", "politics"]),
        TextData(text="Researchers developed a new battery technology for electric vehicles.", labels=["technology", "environment"]),
        TextData(text="The Olympic swimming competition attracted a large audience.", labels=["sports"]),
        TextData(text="The government introduced a new policy to support renewable energy companies.", labels=["politics", "finance", "environment"]),
    ]

    return data, labels


def show_results(results: list[Result]) -> None:
    for i, result in enumerate(results):
        print(f"\n--- Sample {i + 1} ---")
        print("Text:", result.text)
        print("True:", sorted(result.true_labels))
        print("Predicted:", sorted(result.predicted_labels))

        for label, probability in result.probabilities.items():
            print(f"  {label}: {probability:.4f}")
    print()
