"""Run the VLSP multimodal QA baseline and score it on public test."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoConfig, AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[4]
PUBLIC_TEST = ROOT / "data" / "public_test data"
MODEL_ID = "5CD-AI/Vintern-3B-beta"
IMAGE_SIZE = 448
CHOICE_LABELS = ("A", "B", "C", "D")
NORMALIZE_IMAGE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def load_image(path: Path, max_tiles: int) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB")

    width, height = image.size
    aspect_ratio = width / height
    grids = {
        (columns, rows)
        for columns in range(1, max_tiles + 1)
        for rows in range(1, max_tiles // columns + 1)
    }
    best_grid = (1, 1)
    best_difference = float("inf")
    for columns, rows in sorted(grids, key=lambda grid: grid[0] * grid[1]):
        difference = abs(aspect_ratio - columns / rows)
        half_grid_area = IMAGE_SIZE**2 * columns * rows / 2
        if difference < best_difference or (difference == best_difference and width * height > half_grid_area):
            best_grid = (columns, rows)
            best_difference = difference

    columns, rows = best_grid
    resized = image.resize((columns * IMAGE_SIZE, rows * IMAGE_SIZE), Image.Resampling.BICUBIC)
    tiles = []
    for y in range(0, resized.height, IMAGE_SIZE):
        for x in range(0, resized.width, IMAGE_SIZE):
            tiles.append(resized.crop((x, y, x + IMAGE_SIZE, y + IMAGE_SIZE)))
    if len(tiles) > 1:
        tiles.append(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
    return torch.stack([NORMALIZE_IMAGE(tile) for tile in tiles])


def build_prompt(row: dict) -> str:
    question = row["question"]
    if row["question_type"] == "Multiple choice":
        choices = "\n".join(f"{label}. {row['choices'][label]}" for label in CHOICE_LABELS)
        question = f"{question} \n {choices}"
        instruction = "Trả lời bằng một trong bốn đáp án: A, B, C hoặc D."
    elif row["question_type"] == "Yes/No":
        instruction = "Trả lời bằng một trong hai đáp án: Đúng hoặc Sai."
    else:
        raise ValueError(f"Unsupported question_type for {row['id']}: {row['question_type']}")
    return f"<image>\n {question} \n {instruction} Không giải thích thêm.\n            "


def read_public_test() -> list[dict]:
    source = PUBLIC_TEST / "vlsp_2025_public_test.json"
    rows = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty list of labeled questions in {source}")
    return rows


def load_public_test(rows: list[dict] | None = None) -> tuple[list[tuple[str, Path, str]], dict[str, str]]:
    if rows is None:
        rows = read_public_test()
    examples = []
    answers = {}
    for row in rows:
        question_id = row["id"]
        if question_id in answers:
            raise ValueError(f"Duplicate public test question ID: {question_id}")
        image_path = PUBLIC_TEST / "public_test_images" / f"{row['image_id']}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image for {question_id}: {image_path}")
        examples.append((question_id, image_path, build_prompt(row)))
        valid_answers = CHOICE_LABELS if row["question_type"] == "Multiple choice" else ("Đúng", "Sai")
        if row["answer"] not in valid_answers:
            raise ValueError(f"Invalid public test answer for {question_id}: {row['answer']!r}")
        answers[question_id] = row["answer"]
    return examples, answers


def write_json(path: Path, value: list | dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main(
    *,
    parser=None,
    prepare_context=None,
    output_name: str = "subtask2_official_baseline",
) -> None:
    if parser is None:
        parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID or local checkpoint path")
    parser.add_argument("--max-tiles", type=int, choices=range(1, 13), default=12,
                        help="Maximum 448px tiles before adding a thumbnail")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use CUDA-enabled PyTorch or select --device cpu.")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16

    rows = read_public_test()
    examples, answers = load_public_test(rows)
    print(f"Loading {args.model} on {device} ({dtype}) for {len(examples)} questions", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)
    contexts = prepare_context(rows, tokenizer, args) if prepare_context else {}
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    # Vintern's legacy config does not propagate the top-level attention setting to Qwen2.
    config.llm_config._attn_implementation = "eager"
    if not config.llm_config.use_sliding_window:
        config.llm_config.sliding_window = None
    model = AutoModel.from_pretrained(
        args.model,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        trust_remote_code=True,
    ).eval().to(device)
    model.config.pad_token_id = model.config.eos_token_id

    generate = model.language_model.generate

    def generate_tokens(*args, **kwargs):
        # Vintern forwards return_dict to generate, which already passes it to Qwen2.forward.
        kwargs.pop("return_dict", None)
        return generate(*args, **kwargs)

    model.language_model.generate = generate_tokens

    predictions = []
    with torch.inference_mode():
        for index, (question_id, image_path, prompt) in enumerate(examples, start=1):
            print(f"[{index}/{len(examples)}] {question_id}", flush=True)
            context = contexts.get(question_id)
            if context:
                prompt = prompt.replace("<image>\n", f"<image>\nNgữ cảnh pháp lý tham khảo\n{context}\n\n", 1)
            pixels = load_image(image_path, args.max_tiles).to(device=device, dtype=dtype)
            response = model.chat(
                tokenizer, pixels, prompt,
                generation_config={"max_new_tokens": 5, "do_sample": False},
                history=None,
            )
            predictions.append({"id": question_id, "answer": response})
            del pixels

    correct = sum(row["answer"] == answers[row["id"]] for row in predictions)
    metrics = {"accuracy": correct / len(answers)}
    write_json(ROOT / f"outputs/predictions/{output_name}_predictions.json", predictions)
    write_json(ROOT / f"outputs/metrics/{output_name}_metrics.json", metrics)
    print(f"Accuracy: {metrics['accuracy']:.4f} ({correct}/{len(answers)})", flush=True)


if __name__ == "__main__":
    main()
