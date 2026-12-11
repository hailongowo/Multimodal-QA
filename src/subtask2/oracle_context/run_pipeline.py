"""Answer public-test questions with their gold legal references."""

import argparse
import json

from src.subtask1.img_to_txt.captions import CORPUS_CAPTIONS, read_caption_rows
from src.subtask2.baselines.official import run_pipeline as baseline


CORPUS = baseline.ROOT / "data/structured_corpus/structured_corpus.jsonl"
REFERENCE_ALIASES = {
    ("36/2024/QH15", "11.0"): ("36/2024/QH15", "11"),
    ("QCVN 41:2024/BGTVT", "F5"): ("QCVN 41:2024/BGTVT", "F.5"),
}


def article_text(blocks, captions):
    for block in blocks:
        if block["type"] == "paragraph":
            yield block["text"]
        elif block["type"] == "table":
            for cell in block["cells"]:
                yield from article_text(cell["blocks"], captions)
        elif block["type"] == "figure":
            caption = captions.get(block["filename"])
            if caption:
                yield caption


def load_articles():
    articles = {}
    with CORPUS.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            article = json.loads(line)
            key = (str(article["document_id"]), str(article["id"]))
            articles.setdefault(key, []).append(article)
    return articles


def load_captions():
    captions = {}
    if not CORPUS_CAPTIONS.is_file():
        print(f"Corpus captions unavailable: {CORPUS_CAPTIONS}", flush=True)
        return captions
    for row, description in read_caption_rows(CORPUS_CAPTIONS):
        parts = [description.get("summary")]
        for item in description["items"]:
            if isinstance(item, dict):
                parts.extend(item.get(field) for field in (
                    "identifier", "visual_or_geometric_features", "meaning_or_specification",
                ))
        captions[row["filename"]] = "\n".join(
            part.strip() for part in parts if isinstance(part, str) and part.strip()
        )
    return captions


def prepare_context(rows, tokenizer, args):
    if args.context_tokens < 1:
        raise ValueError("--context-tokens must be positive")
    articles = load_articles()
    captions = load_captions()
    contexts = {}
    missing_count = 0
    for row in rows:
        sections = {}
        for reference in row["relevant_articles"]:
            key = (str(reference["law_id"]).strip(), str(reference["article_id"]).strip())
            if key not in articles:
                key = REFERENCE_ALIASES.get(key, key)
            matches = articles.get(key)
            if matches is None:
                print(f"Unresolved gold reference for {row['id']}: {key[0]} / {key[1]}", flush=True)
                missing_count += 1
                continue
            if key not in sections:
                parts = [f"[{key[0]} · {key[1]}]"]
                for article in matches:
                    if article.get("title"):
                        parts.append(article["title"])
                    parts.extend(article_text(article["blocks"], captions))
                sections[key] = "\n".join(parts)

        remaining = args.context_tokens
        excerpts = []
        for index, section in enumerate(sections.values()):
            quota = remaining // (len(sections) - index)
            tokens = tokenizer.encode("\n\n" + section, add_special_tokens=False)[:quota]
            remaining -= len(tokens)
            excerpts.append(tokenizer.decode(tokens, clean_up_tokenization_spaces=False))
        context = "".join(excerpts).strip()
        if context:
            contexts[row["id"]] = context

    print(
        f"Gold context: {len(contexts)}/{len(rows)} questions, "
        f"{missing_count} unresolved references",
        flush=True,
    )
    return contexts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-tokens", type=int, default=2048, help="Legal context token budget per question")
    baseline.main(
        parser=parser,
        prepare_context=prepare_context,
        output_name="subtask2_oracle_context",
    )


if __name__ == "__main__":
    main()
