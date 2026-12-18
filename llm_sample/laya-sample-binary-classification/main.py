from builder import PayloadBuilder
from client import LayaClient
from utils import get_text, get_labels, show_results
from postprocess import Postprocess


def main() -> None:
    # get results
    text = get_text()
    labels = get_labels()

    # build payload
    builder = PayloadBuilder()
    payload = builder.build(text, labels)

    # set up client
    host = "http://localhost:11434"
    path = "/v1/systemone"
    client = LayaClient(host, path)
    data = client.predict(payload)

    # postprocess results
    postprocessor = Postprocess()
    results = postprocessor.transform(data)
    show_results(results)
    print("DONE")


if __name__ == "__main__":
    main()
