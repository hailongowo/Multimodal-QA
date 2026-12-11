"""Crop traffic signs and fuse independent image and text retrieval."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from subtask1.evaluation.results import save_results
from subtask1.find_optimal_k.run_pipeline import validation_data
from subtask1.finetune_visual_bge.corpus import build_candidate_units, read_structured_corpus
from subtask1.img_to_txt.encoder import BGEM3TextEncoder


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def figure_names(blocks):
    for block in blocks:
        if block["type"] == "figure":
            yield block["filename"]
        for cell in block.get("cells", []):
            yield from figure_names(cell.get("blocks", []))


class Vision:
    def __init__(self, args):
        from huggingface_hub import hf_hub_download
        from transformers import AutoImageProcessor, AutoModel
        from ultralytics import YOLO

        model_id = "facebook/dinov2-base"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.encoder = AutoModel.from_pretrained(model_id).to(args.device).eval()
        weights = args.weights or hf_hub_download(
            "star092304/traffic-sign-detection-vietnam-yolo", "best.pt"
        )
        self.detector = YOLO(str(weights))
        self.args = args
        self.use_torch_nms = False

    def crops(self, image, *, sign_names=None):
        import numpy as np

        source = np.asarray(image)[:, :, ::-1].copy()
        options = dict(imgsz=640, conf=self.args.conf, device=self.args.device,
                       verbose=False, save=False)
        if self.args.device == "cuda":
            import torchvision
            from ultralytics.utils.nms import TorchNMS

            native_nms = torchvision.ops.nms

            def nms_with_fallback(boxes, scores, iou_threshold):
                if boxes.is_cuda and self.use_torch_nms:
                    return TorchNMS.nms(boxes, scores, iou_threshold)
                try:
                    return native_nms(boxes, scores, iou_threshold)
                except NotImplementedError as error:
                    if not boxes.is_cuda or "torchvision::nms" not in str(error):
                        raise
                    tqdm.write("YOLO: torchvision CUDA NMS unavailable, using Ultralytics TorchNMS on CUDA.")
                    self.use_torch_nms = True
                    return TorchNMS.nms(boxes, scores, iou_threshold)

            with patch.object(torchvision.ops, "nms", nms_with_fallback):
                result = self.detector.predict(source, **options)[0]
        else:
            result = self.detector.predict(source, **options)[0]
        crops = []
        for index, (x1, y1, x2, y2) in enumerate(result.boxes.xyxy.cpu().tolist()):
            dx, dy = (x2 - x1) * self.args.padding, (y2 - y1) * self.args.padding
            box = (max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy)),
                   min(image.width, math.ceil(x2 + dx)), min(image.height, math.ceil(y2 + dy)))
            if box[0] < box[2] and box[1] < box[3]:
                crops.append(image.crop(box))
                if sign_names is not None:
                    label = result.names[int(result.boxes.cls[index].item())]
                    name = self.args.translations.get(label)
                    if name:
                        confidence = result.boxes.conf[index].item()
                        sign_names[name] = max(confidence, sign_names.get(name, 0))
        return crops

    @torch.inference_mode()
    def encode(self, images):
        batches = []
        for start in range(0, len(images), self.args.batch_size):
            inputs = self.processor(
                images=images[start:start + self.args.batch_size], return_tensors="pt"
            ).to(self.args.device)
            pooled = self.encoder(**inputs).last_hidden_state[:, 0].float()
            batches.append(torch.nn.functional.normalize(pooled, dim=1))
        return torch.cat(batches)


def build_text_index(records, encoder, device):
    chunks, keys = [], []
    units = build_candidate_units(records, include_image_descriptions=False,
                                  include_clause_candidates=False)
    for unit in tqdm(units, desc="Chunking corpus text"):
        lines = unit.text.splitlines()
        header = " ".join(lines[:2])
        tokenizer = encoder.tokenizer
        header_ids = tokenizer.encode(header, add_special_tokens=False, verbose=False)[:96]
        body = tokenizer.encode("\n".join(lines[2:]), add_special_tokens=False, verbose=False)
        size = encoder.max_length - len(header_ids) - tokenizer.num_special_tokens_to_add()
        step = size - 32
        for start in range(0, max(1, len(body) - 32), step):
            chunks.append(tokenizer.decode(header_ids + body[start:start + size]))
            keys.append(unit.key)
    vectors = []
    batch_size = encoder.batch_size
    for start in tqdm(range(0, len(chunks), batch_size), desc="Embedding corpus text"):
        vectors.append(torch.from_numpy(encoder.encode_texts(chunks[start:start + batch_size])))
    return torch.cat(vectors).to(device), keys


def build_image_index(records, directory, vision):
    owners = defaultdict(set)
    for record in records:
        key = (str(record["document_id"]).strip(), str(record["id"]).strip())
        for filename in figure_names(record["blocks"]):
            owners[filename].add(key)
    vectors, keys = [], []
    for filename, articles in tqdm(sorted(owners.items()), desc="Embedding corpus figures"):
        with Image.open(directory / filename) as source:
            image = source.convert("RGB")
        crops = vision.crops(image)
        embedded = vision.encode([image, *crops] if len(crops) > 1 else [image])
        for key in sorted(articles):
            vectors.append(embedded)
            keys.extend([key] * len(embedded))
    if not vectors:
        raise ValueError("Structured corpus has no figures")
    return torch.cat(vectors), keys


def rank_articles(scores, keys, depth):
    best = {}
    for key, score in zip(keys, scores.cpu().tolist()):
        best[key] = max(score, best.get(key, -math.inf))
    return sorted(best, key=lambda key: (-best[key], key))[:depth]


def retrieve(rows, image_dir, text_encoder, vision, text_index, image_index, split,
             original_ranks=None):
    text_matrix, text_keys = text_index
    image_matrix, image_keys = image_index
    results = []
    for row in tqdm(rows, desc=split):
        device = text_matrix.device
        question = row["question"]
        sign_names = {}
        with Image.open(image_dir / f"{row['image_id']}.jpg") as source:
            crops = vision.crops(source.convert("RGB"), sign_names=sign_names)
        queries = [question, *(f"{question}\nBiển báo: {name}." for name in sign_names)]
        vectors = torch.from_numpy(text_encoder.encode_texts(queries)).to(device)
        text_rank, *sign_ranks = [
            rank_articles(scores, text_keys, vision.args.depth)
            for scores in vectors @ text_matrix.T
        ]
        original_text_rank = text_rank
        if sign_ranks:
            bonus = {}
            for confidence, ranking in zip(sign_names.values(), sign_ranks):
                for rank, key in enumerate(ranking, 1):
                    score = vision.args.sign_text_weight * confidence / (60 + rank)
                    bonus[key] = max(score, bonus.get(key, 0))
            scores = {key: 1 / (60 + rank) for rank, key in enumerate(text_rank, 1)}
            for key, score in bonus.items():
                scores[key] = scores.get(key, 0) + score
            text_rank = sorted(scores, key=lambda key: (-scores[key], key))[:vision.args.depth]
        image_rank = []
        if crops:
            scores = (vision.encode(crops) @ image_matrix.T).amax(dim=0)
            image_rank = rank_articles(scores, image_keys, vision.args.depth)
        results.append((text_rank, image_rank))
        if original_ranks is not None:
            original_ranks.append((original_text_rank, image_rank))
    return results


def fuse(text_rank, image_rank, weight):
    scores = {key: 1 / (60 + rank) for rank, key in enumerate(text_rank, 1)}
    if weight:
        for rank, key in enumerate(image_rank, 1):
            scores[key] = scores.get(key, 0) + weight / (60 + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def select_config(ranks, truth):
    labels = [{(p["law_id"], p["article_id"]) for p in row["relevant_articles"]}
              for row in truth]
    trials = []
    for weight in (0.0, 0.25, 0.5, 1.0, 2.0):
        fused = [fuse(*pair, weight)[:10] for pair in ranks]
        for k in range(1, 11):
            f2 = sum(5 * len(set(row[:k]) & gold) / (4 * len(gold) + len(row[:k]))
                     for row, gold in zip(fused, labels)) / len(labels)
            trials.append((f2, -k, -weight))
    best, neg_k, neg_weight = max(trials)
    _, baseline_k, _ = max(trial for trial in trials if trial[2] == 0)
    text_only = max(f2 for f2, _, weight in trials if weight == 0)
    print(f"Validation F2={best:.6f}, K={-neg_k}, image weight={-neg_weight:g}, "
          f"text-only best F2={text_only:.6f}, "
          f"with detections={sum(bool(image) for _, image in ranks)}/{len(ranks)}", flush=True)
    detected = [(pair, gold) for pair, gold in zip(ranks, labels) if pair[1]]
    if detected:
        for k, weight in ((-baseline_k, 0.0), (-neg_k, -neg_weight)):
            scores = []
            for pair, gold in detected:
                selected = fuse(*pair, weight)[:k]
                scores.append(5 * len(set(selected) & gold) / (4 * len(gold) + len(selected)))
            print(f"Detected subset F2={sum(scores) / len(scores):.6f}, "
                  f"K={k}, image weight={weight:g}", flush=True)
    return -neg_k, -neg_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--padding", type=float, default=0.08)
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--sign-text-weight", type=float, default=0.25)
    parser.add_argument("--class-names-vi", type=Path,
                        default=Path(__file__).with_name("class_names_vi.json"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/finetune_visual_bge/manifest.json")
    args = parser.parse_args()
    if args.batch_size < 1 or args.depth < 10 or not 0 < args.conf <= 1 or not 0 <= args.padding <= 1:
        parser.error("Require batch-size >= 1, depth >= 10, 0 < conf <= 1 and 0 <= padding <= 1")
    if not 0 <= args.sign_text_weight <= 1:
        parser.error("Require 0 <= sign-text-weight <= 1")
    args.translations = read_json(args.class_names_vi) if args.sign_text_weight else {}

    data = ROOT / "data"
    manifest = read_json(args.manifest)
    validation, truth = validation_data(manifest)
    records = read_structured_corpus(data / "structured_corpus/structured_corpus.jsonl")
    encoder = BGEM3TextEncoder.load(device=args.device, batch_size=args.batch_size)
    text_index = build_text_index(records, encoder, args.device)
    vision = Vision(args)
    image_index = build_image_index(records, data / "law_db/images.fld", vision)
    original_ranks = []
    ranks = retrieve(validation, data / "train data/train_images", encoder, vision,
                     text_index, image_index, "Validation", original_ranks)
    k, weight = select_config(ranks, truth)
    labels = [{(p["law_id"], p["article_id"]) for p in row["relevant_articles"]}
              for row in truth]
    for label, pairs in (("question only", original_ranks), ("question + sign names", ranks)):
        for setting, image_weight in (("text", 0), ("full", weight)):
            ranked = [fuse(*pair, image_weight) for pair in pairs]
            f2 = sum(
                5 * len(set(row[:k]) & gold) / (4 * len(gold) + len(row[:k]))
                for row, gold in zip(ranked, labels)
            ) / len(labels)
            recalls = [
                sum(len(set(row[:cutoff]) & gold) / len(gold) if gold else 0
                    for row, gold in zip(ranked, labels)) / len(labels)
                for cutoff in (1, 5, 10)
            ]
            print(f"Validation {setting}, {label}, K={k}, image weight={image_weight:g}, "
                  f"F2={f2:.6f}, Recall@1/5/10={recalls}", flush=True)
    public = data / "public_test data"
    questions = read_json(public / "vlsp_2025_public_test.json")
    for field in ("id", "image_id"):
        if {row[field] for row in manifest["questions"]} & {row[field] for row in questions}:
            raise ValueError(f"Public test overlaps manifest on {field}")
    ranks = retrieve(questions, public / "public_test_images", encoder, vision,
                     text_index, image_index, "Public test")
    rankings = []
    for question, pair in zip(questions, ranks):
        row = {field: question[field] for field in ("id", "question", "image_id")}
        row["relevant_articles"] = [
            {"law_id": law, "article_id": article}
            for law, article in fuse(*pair, weight)[:10]
        ]
        rankings.append(row)
    metrics = save_results(rankings, questions, rankings, ROOT / "outputs",
                           "yolo_dual_retrieval", top_k=k)
    print("PIPELINE SUCCEEDED", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
