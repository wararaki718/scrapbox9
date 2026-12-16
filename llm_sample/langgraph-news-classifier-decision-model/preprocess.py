from sklearn.utils import Bunch

from schema import News


class Preprocessor:
    def transform(self, data: Bunch, n_samples: int=20, batch_size: int=5) -> tuple[list[list[News]], list[int]]:
        # data preprocessing: filter out empty texts and limit to n_samples
        valid_samples = [
            (t.strip(), y) for t, y in zip(data.data, data.target) if t.strip()
        ][:n_samples]
        y_true = [data.target_names[y] for _, y in valid_samples]
        items = [News(item_id=i, text=t) for i, (t, _) in enumerate(valid_samples)]

        # make batches
        X_batch = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
        return X_batch, y_true
