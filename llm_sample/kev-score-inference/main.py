from builders import PayloadBuilder, QuestionBuilder
from client import KevClient
from utils import get_data_criteria


def main():
    host = "http://localhost:11434"
    path = "/v1/systemone"
    client = KevClient(host, path)

    payload_builder = PayloadBuilder()
    question_builder = QuestionBuilder()

    data, criteria = get_data_criteria()
    question = question_builder.build(criteria)
    for text in data:
        payload = payload_builder.build(text, question)
        result = client.predict(payload)
        answers = result["answers"]["urgency"]

        print(f"score: {answers['score']}")
        print("confidence:", answers["confidence"])
        print("legend:")
        legend = answers["legend"]
        for key, value in answers["probabilities"].items():
            print(f"- {legend[key]}: {value}")
    print("DONE")


if __name__ == "__main__":
    main()
