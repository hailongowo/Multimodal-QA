"""Retrieve legal citations from caption-enriched articles and train examples."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from subtask1.evaluation.results import save_results
from subtask1.img_to_txt.documents import _load_articles
from subtask1.img_to_txt.encoder import BGEM3TextEncoder
from subtask1.preprocess import preprocess


def load_captions(path, key_field):
    captions = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            description = row.get("description")
            if isinstance(description, str):
                cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", description.strip())
                try:
                    description = json.loads(cleaned)
                except json.JSONDecodeError:
                    continue
            if isinstance(description, dict) and isinstance(description.get("items"), list):
                captions[row[key_field]] = (row, description)
    return captions


def caption_parts(description, query=False):
    fields = ("identifier", "visual_or_geometric_features", "meaning_or_specification")
    if not query and isinstance(description.get("summary"), str):
        yield description["summary"]
    for item in description["items"]:
        if isinstance(item, dict) and (not query or item.get("is_relevant") is True):
            yield " ".join(item[field].strip() for field in fields
                           if isinstance(item.get(field), str) and item[field].strip())


def block_parts(blocks, captions, matched):
    for block in blocks:
        if block["type"] == "paragraph":
            yield block["text"]
        elif block["type"] == "table":
            for cell in block["cells"]:
                yield from block_parts(cell["blocks"], captions, matched)
        elif block["type"] == "figure":
            name = block["filename"]
            if name in captions:
                matched.add(name)
                yield from caption_parts(captions[name][1])


def corpus_chunks(articles, captions, tokenizer, max_tokens, overlap):
    texts, citations, matched = [], [], set()
    budget = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    for article in articles:
        citation = (str(article["document_id"]), str(article["id"]))
        heading = "\n".join(filter(None, (*citation, article.get("document_title"), article.get("title"))))
        prefix = tokenizer.encode(heading, add_special_tokens=False, truncation=False)
        prefix = prefix[:budget - overlap - 1]
        body = "\n".join(block_parts(article["blocks"], captions, matched))
        tokens = tokenizer.encode(body, add_special_tokens=False, truncation=False)
        window = budget - len(prefix)
        for start in range(0, max(1, len(tokens)), window - overlap):
            end = start + window
            texts.append(tokenizer.decode(prefix + tokens[start:end]))
            citations.append(citation)
            if end >= len(tokens):
                break
    print(f"Corpus: {len(texts)} chunks, {len(set(citations))} citations, {len(matched)} matched image captions")
    return texts, citations


def query_texts(questions, captions):
    texts = []
    matched = 0
    for question in questions:
        text = question["question"].strip()
        entry = captions.get(question["id"])
        if entry:
            row, description = entry
            filename = row.get("filename", "")
            image_id = str(question["image_id"])
            if Path(filename).stem in {image_id, Path(image_id).stem} and row.get("question_text", "").strip() == text:
                parts = list(filter(None, caption_parts(description, query=True)))
                if parts:
                    text = "\n".join([text, *parts])
                    matched += 1
        texts.append(text)
    print(f"Queries: {matched}/{len(texts)} with relevant caption items")
    return texts


def rank_articles(chunk_scores, chunk_citations, train_scores, train_labels, train_ids, middle_weight):
    corpus = {}
    for citation, score in zip(chunk_citations, chunk_scores):
        corpus[citation] = max(corpus.get(citation, -np.inf), float(score))
    corpus_top = sorted(corpus, key=lambda citation: (-corpus[citation], citation))[:5]
    neighbors = sorted(range(len(train_ids)), key=lambda i: (-train_scores[i], train_ids[i]))[:5]
    nearest = train_scores[neighbors[0]]
    gate, weight = ("high", 0.9) if nearest >= 0.82 else (
        ("low", 0.3) if nearest < 0.70 else ("middle", middle_weight)
    )
    examples = {}
    for i in neighbors:
        for citation in train_labels[i]:
            examples.setdefault(citation, float(train_scores[i]))
    if gate == "high":
        candidates = set().union(*(train_labels[i] for i in neighbors[:3]))
        if not candidates:
            candidates = set(corpus_top) | examples.keys()
            gate, weight = "high_fallback", middle_weight
    else:
        candidates = set(corpus_top) | examples.keys()
    scores = {
        citation: (1 - weight) * (corpus[citation] + 1) / 2
        + weight * ((examples[citation] + 1) / 2 if citation in examples else 0)
        for citation in candidates
    }
    return sorted(scores, key=lambda citation: (-scores[citation], citation)), gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--overlap-tokens", type=int, default=128)
    parser.add_argument("--example-weight", type=float, default=0.6)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.overlap_tokens < args.max_tokens - 2 or args.max_tokens > 8192:
        parser.error("Require batch-size >= 1 and 0 <= overlap-tokens < max-tokens - 2, with max-tokens <= 8192")
    if not 0 < args.example_weight < 1:
        parser.error("example-weight must be between 0 and 1")

    data = ROOT / "data"
    caption_root = data / "img_to_txt"
    train = json.loads((data / "train data/vlsp_2025_train.json").read_text(encoding="utf-8-sig"))
    public = json.loads((data / "public_test data/vlsp_2025_public_test.json").read_text(encoding="utf-8-sig"))
    train_ids = [row["id"] for row in train]
    if len(train) < 5 or len(set(train_ids)) != len(train) or set(train_ids) & {row["id"] for row in public}:
        raise ValueError("Expected at least five unique train queries with IDs disjoint from public test")
    corpus_captions = load_captions(caption_root / "corpus_image_captioning_transformers/image_captions.jsonl", "filename")
    train_texts = query_texts(train, load_captions(
        caption_root / "query_image_captioning_train/image_captions.jsonl", "query_id"
    ))
    public_texts = query_texts(public, load_captions(
        caption_root / "query_image_captioning_public_test/image_captions.jsonl", "query_id"
    ))
    if not preprocess.OUTPUT.is_file():
        preprocess.main()
    print(f"Loading {args.model} on {args.device}")
    encoder = BGEM3TextEncoder.load(args.model, args.device, args.batch_size, args.max_tokens)
    chunks, chunk_citations = corpus_chunks(
        _load_articles(preprocess.OUTPUT), corpus_captions, encoder.tokenizer, args.max_tokens, args.overlap_tokens
    )
    registry = set(chunk_citations)
    train_labels = [
        {(str(ref["law_id"]), str(ref["article_id"])) for ref in row["relevant_articles"]}
        for row in train
    ]
    excluded = set().union(*train_labels) - registry
    print(f"Train citations outside structured corpus: {len(excluded)}")
    train_labels = [labels & registry for labels in train_labels]

    vectors = {}
    for name, texts in (("corpus", chunks), ("train", train_texts), ("public_test", public_texts)):
        print(f"Embedding {name}: {len(texts)} texts")
        batches = []
        for start in range(0, len(texts), 32):
            batches.append(encoder.encode_texts(texts[start:start + 32]))
            print(f"Embedding {name}: {min(start + 32, len(texts))}/{len(texts)}")
        vectors[name] = encoder.torch.from_numpy(np.concatenate(batches)).to(encoder.device)

    predictions, rankings, gates = [], [], Counter()
    for question, query in zip(public, vectors["public_test"]):
        ranking, gate = rank_articles(
            (vectors["corpus"] @ query).cpu().numpy(), chunk_citations,
            (vectors["train"] @ query).cpu().numpy(), train_labels, train_ids, args.example_weight,
        )
        gates[gate] += 1
        row = {key: question[key] for key in ("id", "question", "image_id")}
        refs = [{"law_id": law, "article_id": article} for law, article in ranking]
        rankings.append({**row, "relevant_articles": refs})
        predictions.append({**row, "relevant_articles": refs if gate == "high" else refs[:5]})
    metrics = save_results(
        predictions, public, rankings, ROOT / "outputs", "train_data_assisted_img_to_txt",
        top_k=max(5, max(len(row["relevant_articles"]) for row in predictions)),
    )
    print(f"Gates: {dict(gates)}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
