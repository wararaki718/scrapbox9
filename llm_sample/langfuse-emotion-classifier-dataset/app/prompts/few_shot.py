# examples are taken from the train split (not the validation split used for evaluation) and target common mistakes
FEW_SHOT_EXAMPLES: list[tuple[str, list[str]]] = [
    ("@bt_uk broadband is shocking regretting signing up now #angry #shouldofgonewithvirgin", ["anger", "disgust"]),
    ("Since the 'update' my @iPhone loses power nearly 40% faster. ", ["anger", "disgust", "sadness"]),
    ("When will the weeks full of Mondays end?? #disheartened", ["pessimism", "sadness"]),
    ("@morgannbroom yes ❤️❤️ &amp; cheering homecoming game!", ["joy", "love", "optimism"]),
    ("#smile every morning to a positive head start with your #clients relations", ["joy", "optimism"]),
    ("Solid starts by #Bozzelli and #BenEvans. Hoping for a good #start !", ["anticipation", "joy", "optimism"]),
    ("@andreasarahco do you actually heely on campus bc this should scare you", ["fear"]),
]
