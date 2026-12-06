# Langfuse

## setup

```shell
pip install langfuse langchain-core langchain-ollama
```

## run

launch langfuse containers

```shell
docker compose up -d
```

after launching the containers, open http://localhost:3000 on your browser.
the default login credentials are:

```text
email: admin@local.dev
password: password123
```

connection test

```shell
python check.py
```

run

```shell
python app/main.py
```
