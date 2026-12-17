from datasets import Dataset

from schema import Tweet


class Preprocessor:
    def transform(
        self,
        dataset: Dataset,
        columns: list[str],
        language: str = "En",
        n_samples: int | None = None,
        batch_size: int = 5,
    ) -> tuple[list[list[Tweet]], list[list[int]]]:
        # the dataset mixes English/Spanish/Arabic tweets, and the language is encoded in the ID (e.g. 2018-En-00001)
        dataset = dataset.filter(lambda row: row["ID"].split("-")[1] == language)
        if n_samples is not None:
            dataset = dataset.select(range(min(n_samples, len(dataset))))

        tweets = [Tweet(tweet_id=i, text=text) for i, text in enumerate(dataset["Tweet"])]
        batches = [
            tweets[i:i+batch_size]
            for i in range(0, len(tweets), batch_size)
        ]
        Y = [[int(row[column]) for column in columns] for row in dataset]
        return batches, Y
