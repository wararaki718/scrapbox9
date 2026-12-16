INSTRUCTIONS = "Which newsgroup does this English newsgroup post belong to?"

CATEGORY_CRITERIA: dict[str, str] = {
    "space": "Space exploration, NASA, satellites, rockets, astronomy and planetary missions",
    "autos": "Cars, engines, driving, vehicle reviews and other automotive topics",
    "graphics": "Computer graphics, image processing, 3D rendering, GPU and display technology, image file formats",
    "politics": "Government, elections, law, political ideology and social policy, only when politics is clearly the main topic",
}


class DecisionQuestionBuilder:
    def build(self, categories: list[str]) -> dict:
        return {
            "category": {
                "type": "choice",
                "instructions": INSTRUCTIONS,
                "criteria": {c: CATEGORY_CRITERIA[c] for c in categories},
            }
        }
