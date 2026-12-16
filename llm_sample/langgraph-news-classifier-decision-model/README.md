# LangGraph News Classifier

## setup

```shell
pip install ollama tqdm scikit-learn pydantic langchain-ollama langchain-core langgraph
```

## run

```shell
python main.py
```

## workflow

Fetching, preprocessing (batching), postprocessing and evaluation run outside the graph.
The graph only covers the LLM call and the retry loop that depends on its output.

```
START → classify → validate ─┬─ missing items & attempt < max_attempts → classify (missing items only)
                             └─ otherwise → END
```

Items that remain unclassified after `max_attempts` are labeled `unknown` in postprocessing.
