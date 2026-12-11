"""Retrieve legal citations using article text and train question text."""

import argparse
import json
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
from subtask1.train_data_assisted_img_to_txt.run_pipeline import corpus_chunks, rank_articles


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
    train = json.loads((data / "train data/vlsp_2025_train.json").read_text(encoding="utf-8-sig"))
    public = json.loads((data / "public_test data/vlsp_2025_public_test.json").read_text(encoding="utf-8-sig"))
    train_ids = [row["id"] for row in train]
    if len(train) < 5 or len(set(train_ids)) != len(train) or set(train_ids) & {row["id"] for row in public}:
        raise ValueError("Expected at least five unique train queries with IDs disjoint from public test")
    if not public:
        raise ValueError("Expected a non-empty public test split")
    train_texts = [row["question"].strip() for row in train]
    public_texts = [row["question"].strip() for row in public]
    if not preprocess.OUTPUT.is_file():
        preprocess.main()
    print(f"Loading {args.model} on {args.device}")
    encoder = BGEM3TextEncoder.load(args.model, args.device, args.batch_size, args.max_tokens)
    chunks, chunk_citations = corpus_chunks(
        _load_articles(preprocess.OUTPUT),
        captions={},
        tokenizer=encoder.tokenizer,
        max_tokens=args.max_tokens,
        overlap=args.overlap_tokens,
    )
    if not chunks:
        raise ValueError("Expected a non-empty structured corpus")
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
        predictions, public, rankings, ROOT / "outputs", "train_data_assisted_txt",
        top_k=max(5, max(len(row["relevant_articles"]) for row in predictions)),
    )
    print(f"Gates: {dict(gates)}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
