"""Read the original JSON records without preprocessing."""

import json


def read_json(path):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)
