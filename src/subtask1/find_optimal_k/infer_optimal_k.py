"""Infer public test with validation-selected K and evaluate without retuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from subtask1.find_optimal_k.run_pipeline import generate, read_json, sha256
from subtask1.evaluation.results import save_results
from subtask1.img_to_txt.captions import PUBLIC_TEST_CAPTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", required=True, choices=(
        "official_baseline", "img_to_txt", "structured_reranker", "finetune_visual_bge"))
    parser.add_argument("--k-report", type=Path,
                        help="Default: runs/find_optimal_k/{approach}_validation_k.json")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--questions", type=Path,
                        default=ROOT / "data/public_test data/vlsp_2025_public_test.json")
    parser.add_argument("--images-dir", type=Path,
                        default=ROOT / "data/public_test data/public_test_images")
    parser.add_argument("--test-descriptions", type=Path,
                        default=PUBLIC_TEST_CAPTIONS, help="Image-to-text public-test caption JSONL")
    args = parser.parse_args()
    report_path = args.k_report or ROOT / "runs/find_optimal_k" / f"{args.approach}_validation_k.json"
    report = read_json(report_path)
    if report.get("approach") != args.approach or report.get("split") != "validation":
        raise ValueError("K report must be from validation and match --approach")
    expected = {"dense", "reranker"} if args.approach in (
        "img_to_txt", "structured_reranker") else {"final"}
    if set(report["stages"]) != expected:
        raise ValueError(f"K report must contain exactly these stages: {sorted(expected)}")
    cutoffs = {}
    for stage, result in report["stages"].items():
        k = result["best_k"]
        if type(k) is not int or not 1 <= k <= 10:
            raise ValueError(f"Invalid best_k for {stage}: {k!r}")
        cutoffs[stage] = k

    # Keep the manifest, corpus and fine-tuned checkpoint selected during tuning.
    config = report["config"]
    fingerprint = config.get("caption_index_fingerprint")
    if args.approach == "img_to_txt" and not fingerprint:
        raise ValueError("K report predates the caption index; run K selection for img_to_txt again")
    manifest_path = Path(report["manifest"])
    if sha256(manifest_path) != report["manifest_sha256"]:
        raise ValueError("Manifest changed since K selection")
    manifest = read_json(manifest_path)
    corpus = Path(config["corpus"])
    if args.approach != "official_baseline" and sha256(corpus) != manifest["sources"]["corpus_sha256"]:
        raise ValueError("Structured corpus differs from the tuning manifest")
    truth = read_json(args.questions)
    if not isinstance(truth, list) or not truth:
        raise ValueError("Questions must be a nonempty labeled JSON list")
    ids = [q["id"] for q in truth]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate evaluation question IDs")
    for q in truth:
        if not isinstance(q.get("relevant_articles"), list) or not q["relevant_articles"]:
            raise ValueError(f"Missing/empty evaluation labels: {q['id']}")
        for reference in q["relevant_articles"]:
            if not all(isinstance(reference.get(key), str) and reference[key]
                       for key in ("law_id", "article_id")):
                raise ValueError(f"Invalid evaluation reference: {q['id']}")
    held_out = set(report["validation_ids"])
    used_images = {q["image_id"] for q in manifest["questions"]}
    if held_out.intersection(ids) or used_images.intersection(q["image_id"] for q in truth):
        raise ValueError("Evaluation questions/images overlap training or validation")
    if set(ids).intersection(q["id"] for q in manifest["questions"]):
        raise ValueError("Evaluation IDs overlap training manifest")
    input_question_count = len(truth)
    fallback_questions = []
    query_captions = None
    if args.approach == "img_to_txt":
        from subtask1.img_to_txt.evaluation import load_query_captions
        query_captions = load_query_captions(args.test_descriptions, truth)
        fallback_questions = [{"id": q["id"], "image_id": q["image_id"],
                               "reason": "missing_image_description"}
                              for q in truth if q["id"] not in query_captions]
        for row in fallback_questions:
            print(f"QUESTION-ONLY {row['id']} ({row['image_id']}): missing image description", flush=True)
    questions = [{key: q[key] for key in ("id", "image_id", "question")} for q in truth]
    inference_args = argparse.Namespace(
        approach=args.approach, device=args.device, images_dir=args.images_dir,
        corpus=corpus, checkpoint=Path(config["checkpoint"]),
        caption_index_fingerprint=fingerprint,
    )
    print(f"Fixed K from {report_path}: {cutoffs}", flush=True)
    print(f"Public test: evaluating {len(questions)}/{input_question_count} questions; "
          f"question_only_fallback={len(fallback_questions)}", flush=True)
    rankings = generate(inference_args, manifest, questions, query_captions=query_captions)
    if set(rankings) != expected:
        raise ValueError("Inference stages differ from K report")
    # Validate all stages before writing any result files.
    for stage, rows in rankings.items():
        if [row["id"] for row in rows] != ids:
            raise ValueError(f"Ranking IDs/order mismatch: {stage}")
        for row in rows:
            references = list(dict.fromkeys((r["law_id"], r["article_id"])
                                            for r in row["relevant_articles"]))
            if len(references) < 10:
                raise ValueError(f"Need 10 unique ranked articles: {stage}/{row['id']}")
            row["relevant_articles"] = [{"law_id": law, "article_id": article}
                                        for law, article in references[:10]]
    results = {}
    for stage, rows in rankings.items():
        name = f"{args.approach}_optimal_k"
        if stage != "final":
            name += f"_{stage}"
        metrics = save_results(rows, truth, rows, ROOT / "outputs", name, cutoffs[stage])
        if args.approach == "img_to_txt":
            metrics.update(input_question_count=input_question_count,
                           evaluated_question_count=len(truth),
                           skipped_question_count=0, skipped_questions=[],
                           question_only_fallback_count=len(fallback_questions),
                           question_only_fallback_questions=fallback_questions,
                           missing_description_policy="question_only",
                           evaluation_scope="all_input_questions",
                           optimal_k=cutoffs[stage])
            metrics_path = ROOT / "outputs/metrics" / f"{name}_metrics.json"
            temporary = metrics_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
            temporary.replace(metrics_path)
        results[stage] = {"k": cutoffs[stage], **metrics}
        print(f"Saved outputs/predictions/{name}_predictions.json and "
              f"outputs/metrics/{name}_metrics.json", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
