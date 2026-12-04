"""Read precomputed caption exports from the image captioning jobs."""

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
CAPTION_DIR = ROOT / "data/img_to_txt"
CORPUS_CAPTIONS = CAPTION_DIR / "corpus_image_captioning_transformers/image_captions.jsonl"
TRAIN_CAPTIONS = CAPTION_DIR / "query_image_captioning_train/image_captions.jsonl"
PUBLIC_TEST_CAPTIONS = CAPTION_DIR / "query_image_captioning_public_test/image_captions.jsonl"
CAPTION_INDEX_DIR = ROOT / "runs/img_to_txt/caption_index"


def read_caption_rows(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            description = row.get("description")
            if isinstance(description, str):
                cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", description)
                try:
                    description = json.loads(cleaned)
                except json.JSONDecodeError:
                    continue
            if isinstance(description, dict) and isinstance(description.get("items"), list):
                yield row, description
