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
    questions = question_builder.build(criteria)
    for text in data:
        payload = payload_builder.build(text, questions)
        result = client.predict(payload)
        for label, answer in result["answers"].items():
            print(f"{label.capitalize()} probability:", answer["noul"])
    print("DONE")


if __name__ == "__main__":
    main()
