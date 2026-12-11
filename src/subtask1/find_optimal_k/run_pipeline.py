"""Reuse one approach's artifacts to select K=1..10 on validation only."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from subtask1.img_to_txt.captions import CAPTION_INDEX_DIR, CORPUS_CAPTIONS, TRAIN_CAPTIONS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_data(manifest):
    ids = manifest["splits"]["validation"]
    train = set(manifest["splits"]["train"])
    by_id = {q["id"]: q for q in manifest["questions"]}
    if (not ids or len(set(ids)) != len(ids) or train.intersection(ids)
            or len(by_id) != len(manifest["questions"]) or not (set(ids) | train) <= by_id.keys()):
        raise ValueError("Manifest must contain nonempty, unique, disjoint validation IDs")
    questions, truth = [], []
    for query_id in ids:
        q = by_id[query_id]
        questions.append({key: q[key] for key in ("id", "image_id", "question")})
        references = [{"law_id": p["law_id"], "article_id": p["label_id"]}
                      for p in q["positives"]]
        if not references:
            raise ValueError(f"Empty validation labels: {query_id}")
        truth.append({"id": query_id, "relevant_articles": references})
    if {by_id[i]["image_id"] for i in train} & {q["image_id"] for q in questions}:
        raise ValueError("Training and validation share images")
    return questions, truth


def sweep(rankings, truth):
    from subtask1.evaluation.metrics import eval_retrieval
    if [q["id"] for q in rankings] != [q["id"] for q in truth]:
        raise ValueError("Ranking IDs/order differ from validation")
    unique = []
    for row in rankings:
        refs = list(dict.fromkeys((p["law_id"], p["article_id"])
                                 for p in row["relevant_articles"]))
        if len(refs) < 10:
            raise ValueError(f"Need at least 10 unique ranked articles: {row['id']}")
        unique.append({**row, "relevant_articles": [
            {"law_id": law, "article_id": article} for law, article in refs[:10]]})
    curve = []
    for k in range(1, 11):
        predictions = [{**row, "relevant_articles": row["relevant_articles"][:k]}
                       for row in unique]
        curve.append({"k": k, "f2": float(eval_retrieval(predictions, truth)["f2"])})
    best = max(curve, key=lambda row: (row["f2"], -row["k"]))
    return {"best_k": best["k"], "best_f2": best["f2"], "f2_by_k": curve}


def release():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate(args, manifest, questions, *, query_captions=None):
    import numpy as np
    import torch
    from subtask1.structured_reranker.pipeline import (
        CrossEncoderReranker, VisualizedBGERetriever, build_predictions,
        load_index, rerank_articles, select_article_evidence,
    )
    weights = ROOT / "artifacts/models/Visualized_m3.pth"
    images = args.images_dir
    if args.approach != "img_to_txt":
        for q in questions:
            if not (images / f"{q['image_id']}.jpg").is_file():
                raise FileNotFoundError(images / f"{q['image_id']}.jpg")
    if args.approach == "finetune_visual_bge":
        from subtask1.finetune_visual_bge.model import load_visualized_bge
        from subtask1.finetune_visual_bge.evaluation import build_predictions as predict
        adapter = load_visualized_bge("BAAI/bge-m3", weights, args.device)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        adapter.load_state_dict(state["model"])
        del state
        print("Encoding fine-tuned corpus once", flush=True)
        embeddings = adapter.encode_documents([c["text"] for c in manifest["candidates"]])
        rows = []
        for i, q in enumerate(questions, 1):
            print(f"Query {i}/{len(questions)}: {q['id']}", flush=True)
            vector = adapter.encode_queries([images / f"{q['image_id']}.jpg"], [q["question"]])
            rows.extend(predict([q], vector @ embeddings.T, manifest["candidates"], 10))
        return {"final": rows}
    if args.approach == "official_baseline":
        from subtask1.baselines.official.model import load_model
        from subtask1.baselines.official.retrieval import retrieve_articles
        directory = ROOT / "artifacts/official_baseline"
        embeddings = np.load(directory / "law_embedding.npy", allow_pickle=False)
        ids = np.load(directory / "law_id.npy", allow_pickle=False)
        if len(ids) != len(embeddings):
            raise ValueError("Baseline IDs and embeddings differ in length")
        model = load_model(weights).to(args.device).eval()
        model.device = torch.device(args.device)
        rows = []
        for i, q in enumerate(questions, 1):
            print(f"Query {i}/{len(questions)}: {q['id']}", flush=True)
            _, refs = retrieve_articles(model, embeddings, ids, images, q, 10, True)
            rows.append({**q, "relevant_articles": refs})
        return {"final": rows}
    if args.approach == "img_to_txt":
        from subtask1.img_to_txt.pipeline import build_index_fingerprint, load_description_index
        from subtask1.img_to_txt.evaluation import build_dense_query, load_query_captions
        from subtask1.img_to_txt.encoder import BGEM3TextEncoder
        fingerprint = build_index_fingerprint("BAAI/bge-m3", 512, 1, [
            args.corpus, CORPUS_CAPTIONS])
        expected_fingerprint = getattr(args, "caption_index_fingerprint", None)
        if expected_fingerprint is not None and expected_fingerprint != fingerprint:
            raise ValueError("Image-to-text corpus/captions changed since K selection; select K again")
        cached = load_description_index(CAPTION_INDEX_DIR, fingerprint)
        if cached is None:
            raise ValueError(f"Missing/incompatible index in {CAPTION_INDEX_DIR}; run img_to_txt/run_pipeline.py first")
        args.caption_index_fingerprint = fingerprint
        if query_captions is None:
            query_captions = load_query_captions(args.validation_descriptions, questions)
        candidates, embeddings = cached
        encoder = BGEM3TextEncoder.load(device=args.device)
        queries = [build_dense_query(q, query_captions, description_key="id") for q in questions]
        scores = []
        for i, query in enumerate(queries, 1):
            print(f"Dense query {i}/{len(questions)}", flush=True)
            scores.append(encoder.score_query(query, embeddings))
    else:
        candidates, embeddings = load_index(ROOT / "runs/structured_reranker")
        encoder = VisualizedBGERetriever.load(weights)
        encoder.model.to(args.device).eval()
        encoder.model.device = torch.device(args.device)
        queries = [q["question"] for q in questions]
        scores = []
        with torch.no_grad():
            for i, q in enumerate(questions, 1):
                print(f"Dense query {i}/{len(questions)}", flush=True)
                scores.append(encoder.score_query(images / f"{q['image_id']}.jpg", q["question"], embeddings))
    del encoder
    release()
    reranker = CrossEncoderReranker.load(device=args.device)
    dense, reranked = [], []
    for i, (query, values) in enumerate(zip(queries, scores), 1):
        print(f"Rerank query {i}/{len(questions)}", flush=True)
        evidence = select_article_evidence(values, candidates, 200, 50, 3)
        dense.append(np.asarray([e["indices"][0] for e in evidence], dtype=int))
        reranked.append(rerank_articles(query, candidates, evidence, reranker))
    return {"dense": build_predictions(questions, dense, candidates, 10),
            "reranker": build_predictions(questions, reranked, candidates, 10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", required=True, choices=(
        "official_baseline", "img_to_txt", "structured_reranker", "finetune_visual_bge"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/finetune_visual_bge/manifest.json")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/structured_corpus/structured_corpus.jsonl")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/train data/train_images")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/finetune_visual_bge/best.pt")
    parser.add_argument("--validation-descriptions", type=Path, default=TRAIN_CAPTIONS,
                        help="Image-to-text JSONL captions for train/validation questions")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    if args.approach != "official_baseline" and sha256(args.corpus) != manifest["sources"]["corpus_sha256"]:
        raise ValueError("Structured corpus differs from the validation manifest")
    questions, truth = validation_data(manifest)
    print(f"Validation: {len(questions)} questions; approach={args.approach}", flush=True)
    stages = generate(args, manifest, questions)
    result = {"approach": args.approach, "split": "validation", "question_count": len(questions),
              "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
              "validation_ids": [q["id"] for q in questions],
              "label_policy": "manifest canonical positives.label_id",
              "tie_break": "smallest K", "config": {k: str(v) if isinstance(v, Path) else v
                                                        for k, v in vars(args).items()},
              "stages": {stage: sweep(rows, truth) for stage, rows in stages.items()}}
    directory = ROOT / "runs/find_optimal_k"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{args.approach}_validation_k.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(result["stages"], indent=2), flush=True)
    print(f"Saved: {path}", flush=True)


if __name__ == "__main__":
    main()
