from schema import Result

class Postprocess:
    def transform(self, data: dict) -> dict:
        results = dict()
        for label, answer in data["answers"].items():
            result = Result(type=answer.get("type"), noul=answer.get("noul"))
            results[label] = result
        return results
