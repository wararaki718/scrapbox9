from builders import PayloadBuilder, QuestionsBuilder
from client import LayaClient
from postprocess import Postprocessor
from schema import TextData, Result
from utils import get_data_labels, show_results



def main() -> None:
    texts, labels = get_data_labels()

    host = "http://localhost:11434"
    path = "/v1/systemone"

    
    questions_builder = QuestionsBuilder()
    questions = questions_builder.build(labels)

    payload_builder = PayloadBuilder()
    client = LayaClient(host, path)
    postprocessor = Postprocessor()

    results = []
    for text in texts:
        payload = payload_builder.build(text.text, questions)
        output = client.predict(payload)
        predictions, probabilities = postprocessor.transform(output, labels)

        result = Result(
            text=text.text,
            true_labels=text.labels,
            predicted_labels=predictions,
            probabilities=probabilities,
        )
        results.append(result)

    show_results(results)
    print("DONE")


if __name__ == "__main__":
    main()
