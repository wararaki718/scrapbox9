from builder import PayloadBuilder
from client import LayaClient
from postprocess import Postprocessor
from utils import get_labels, get_texts, show_results


def main() -> None:
    # load dataset
    texts = get_texts()
    labels = get_labels()

    host = "http://localhost:11434"
    path = "/v1/systemone"

    # estimation
    payload_builder = PayloadBuilder()
    client = LayaClient(host, path)
    postprocessor = Postprocessor()

    results = []
    for text in texts:
        payload = payload_builder.build(text, labels)
        response = client.predict(payload)

        result = postprocessor.transform(response)
        results.append(result)

    show_results(results)
    print("DONE")

if __name__ == "__main__":
    main()
