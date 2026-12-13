# LangGraph News Multi-Phase Classifier

## setup

```bash
pip install ollama tqdm scikit-learn pydantic langchain-ollama langchain-core langgraph
```

## run

```shell
python main.py
```

## workflow

Fetching, preprocessing, postprocessing and evaluation run outside the graph.
Articles are classified one by one (one article per LLM call).

```
START → classify_major → classify_minor → END
```

- `classify_major`: predicts the major category of the article.
- `classify_minor`: predicts the minor category from the candidates under the predicted major category (skipped when the major category has only one minor category).

Items that are not classified (parse failure, out-of-range index) are labeled `unknown` in postprocessing.
