# LangGraph Emotion Classifier (laya decision model)

Classifies SemEval 2018 Task 1 (E-c) English tweets into 11 emotions (multi-label) with the Ollama decision model [`laya`](https://ollama.com/library/laya).
A decision model never generates text: it reads a state and returns a typed answer with probabilities.

## setup

```shell
pip install httpx datasets scikit-learn pydantic langgraph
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
START → classify → validate ─┬─ missing tweets & attempt < max_attempts → classify (missing tweets only)
                             └─ otherwise → END
```

- `classify` sends each pending tweet through `LayaClient` (`workflows/client.py`)
  to `POST /v1/systemone` (laya does not support `/api/chat` or `/api/generate`).
- Emotion classification is multi-label, so each emotion is asked as its own `noul` (true/false) question.
  All 11 questions are answered in a single request, and every emotion whose probability is `>= threshold` (default `0.5`) becomes a label.
  An empty label list is a valid answer.
- A tweet stays unclassified when the request fails or the response is malformed,
  so `validate` → `classify` retries it.
- Tweets that remain unclassified after `max_attempts` are treated as having no labels in postprocessing.

## notes

- laya is English only and gives each question a 512-token budget (instructions + state).
