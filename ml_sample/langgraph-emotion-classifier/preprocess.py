from datasets import Dataset

from schema import Tweet


class Preprocessor:
    def transform(
        self,
        dataset: Dataset,
        columns: list[str],
        batch_size: int = 5,
    ) -> tuple[list[list[Tweet]], list[list[int]]]:
        tweets = [Tweet(tweet_id=i, text=text) for i, text in enumerate(dataset["Tweet"])]
        batches = [
            tweets[i:i+batch_size]
            for i in range(0, len(tweets), batch_size)
        ]
        Y = [[int(row[column]) for column in columns] for row in dataset]
        return batches, Y
