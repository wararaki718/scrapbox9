# LangGraph News Classifier (laya decision model)

Classifies 20 Newsgroups posts with the Ollama decision model [`laya`](https://ollama.com/library/laya).
A decision model never generates text: it reads a state and returns a typed answer with probabilities.

## setup

```shell
pip install ollama httpx tqdm scikit-learn pydantic langgraph
ollama pull laya
```

## run

```shell
python main.py
```

## workflow

Fetching, preprocessing (batching), postprocessing and evaluation run outside the graph.
The graph only covers the laya call and the retry loop that depends on its output.

```
START → classify → validate ─┬─ missing items & attempt < max_attempts → classify (missing items only)
                             └─ otherwise → END
```

- `classify` sends each pending post through `LayaClient` (`workflows/client.py`)
  to `POST /v1/systemone` as a `choice` question (laya does not support `/api/chat` or `/api/generate`).
- A post stays unclassified when the request fails or laya returns an unexpected label,
  so `validate` → `classify` retries it.
- Items that remain unclassified after `max_attempts` are labeled `unknown` in postprocessing.

## notes

- laya has a 512-token context. Longer posts are silently truncated by the model.
