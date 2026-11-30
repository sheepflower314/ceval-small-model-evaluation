"""Compare the shared strict baseline with single sampling and five-sample voting."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluate_ceval import ANSWER, STRICT_PROMPT, build_prompt, key, read_jsonl
from qwen_smoke_test import generate

MAX_NEW_TOKENS = 64
N_SAMPLES = 5
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 0}


def sample(model, tokenizer, device, prompt):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, **SAMPLING)
    if device == "cuda":
        torch.cuda.synchronize()
    generated = output[0, inputs.input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    metrics = {
        "seconds": round(perf_counter() - start, 4),
        "generated_tokens": len(generated),
        "visible_chars": len(answer),
    }
    if device == "cuda":
        metrics["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        metrics["peak_cuda_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
    return answer, metrics


def record(raw, metrics):
    match = ANSWER.fullmatch(raw.strip())
    prediction = match[1] if match else None
    length_limit = metrics["generated_tokens"] == MAX_NEW_TOKENS
    return {
        "output": raw,
        "prediction": prediction,
        "status": [flag for flag, active in (
            ("parse_failed", prediction is None), ("length_limit", length_limit),
        ) if active],
        **metrics,
    }


def pick_vote(samples):
    counts = Counter(row["prediction"] for row in samples if row["prediction"] is not None)
    if not counts:
        return None, {}, "all_invalid"
    max_votes = max(counts.values())
    winners = [answer for answer, count in counts.items() if count == max_votes]
    if len(winners) != 1:
        return None, dict(counts), "tie"
    return winners[0], dict(counts), "selected"


def summarize(rows, strategy):
    results = [(row[strategy]["prediction"], row["reference"]) for row in rows]
    if strategy == "strict_greedy":
        calls = [row[strategy] for row in rows]
    elif strategy == "sample_once":
        calls = [row["samples"][0] for row in rows]
    else:
        calls = [call for row in rows for call in row["samples"]]
    n_correct = sum(prediction == reference for prediction, reference in results)
    total_seconds = sum(call["seconds"] for call in calls)
    summary = {
        "count": len(rows),
        "correct": n_correct,
        "accuracy": n_correct / len(rows),
        "valid_predictions": sum(prediction is not None for prediction, _ in results),
        "calls": len(calls),
        "invalid_calls": sum(call["prediction"] is None for call in calls),
        "length_limit_calls": sum("length_limit" in call["status"] for call in calls),
        "total_seconds": round(total_seconds, 4),
        "mean_seconds_per_question": round(total_seconds / len(rows), 4),
        "total_generated_tokens": sum(call["generated_tokens"] for call in calls),
    }
    if "peak_cuda_allocated_mib" in calls[0]:
        summary["peak_cuda_allocated_mib"] = max(call["peak_cuda_allocated_mib"] for call in calls)
    if strategy == "vote":
        summary["outcomes"] = dict(Counter(row["vote"]["status"] for row in rows))
    return summary


def load_question_set(smoke):
    data = ROOT / "data" / "ceval"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    questions = read_jsonl(data / "questions.jsonl")
    answer_rows = read_jsonl(data / "answers.jsonl")
    answers = {key(row): row["answer"] for row in answer_rows}
    if (len(questions) != 200 or len(answer_rows) != 200 or len(answers) != 200
            or list(map(key, questions)) != list(map(key, manifest["items"]))
            or {key(row) for row in questions} != answers.keys()
            or any(answer not in ("A", "B", "C", "D") for answer in answers.values())):
        raise ValueError("Question, manifest and answer IDs must agree.")
    if smoke:
        questions = list({row["subject"]: row for row in reversed(questions)}.values())
    return manifest, questions, answers


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Run one fixed question per subject.")
    parser.add_argument("--threads", type=int, help="PyTorch intra-op thread count.")
    parser.add_argument("--owner", default=None)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu --smoke for a local check.")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive.")
        torch.set_num_threads(args.threads)

    manifest, questions, answers = load_question_set(args.smoke)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model_dir = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
    model_revision = (model_dir / "revision.txt").read_text(encoding="ascii").strip()
    spec = json.loads((ROOT / "environment" / "model.json").read_text(encoding="utf-8"))
    if model_revision != spec["revision"]:
        raise ValueError("Local model revision differs from the project manifest.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, local_files_only=True, use_safetensors=True,
    ).to(args.device).eval()
    torch.manual_seed(manifest["seed"])

    run_id = f"vote-{args.device}-{'smoke' if args.smoke else 'full'}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    output = ROOT / "runs" / "D_multi_generation" / run_id
    output.mkdir(parents=True)
    files = (
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "evaluate_ceval.py", "qwen_smoke_test.py", "data/ceval/manifest.json",
        "data/ceval/questions.jsonl", "data/ceval/answers.jsonl",
    )
    write_json(output / "config.json", {
        "run_id": run_id, "owner": args.owner, "smoke": args.smoke,
        "command": [sys.argv[0], *sys.argv[1:]],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "file_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
        "dataset": manifest["name"], "dataset_revision": manifest["revision"], "seed": manifest["seed"],
        "model": model_dir.name, "model_revision": model_revision,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "dtype": str(dtype), "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "prompt": STRICT_PROMPT, "answer_regex": ANSWER.pattern, "max_new_tokens": MAX_NEW_TOKENS,
        "strict_greedy": {"do_sample": False}, "sampling": SAMPLING, "samples_per_question": N_SAMPLES,
        "vote_rule": "Discard invalid outputs; choose the unique plurality, otherwise count as incorrect.",
        "sample_once": "Reuse the first draw; no additional inference call.",
        "timing": "Tokenization through decoding; excludes model load and vote aggregation; no warm-up.",
    })
    print(output, flush=True)

    results = []
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as log:
        for index, question in enumerate(questions, 1):
            prompt = build_prompt(STRICT_PROMPT, question)
            greedy = record(*generate(model, tokenizer, args.device, prompt))
            samples = [record(*sample(model, tokenizer, args.device, prompt)) for _ in range(N_SAMPLES)]
            prediction, votes, status = pick_vote(samples)
            reference = answers[key(question)]
            result = {
                "subject": question["subject"], "split": question["split"], "id": question["id"],
                "input": tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False,
                ),
                "reference": reference,
                "strict_greedy": {**greedy, "correct": greedy["prediction"] == reference},
                "samples": samples,
                "sample_once": {"prediction": samples[0]["prediction"],
                                "correct": samples[0]["prediction"] == reference},
                "vote": {"prediction": prediction, "correct": prediction == reference,
                         "counts": votes, "status": status},
            }
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
            log.flush()
            results.append(result)
            if args.smoke or index % 20 == 0:
                print(f"{index}/{len(questions)}", flush=True)

    strategies = ("strict_greedy", "sample_once", "vote")
    subjects = dict.fromkeys(row["subject"] for row in results)
    summary = {
        "actual_calls": len(results) * (1 + N_SAMPLES),
        "overall": {name: summarize(results, name) for name in strategies},
        "by_subject": {
            subject: {
                name: summarize([row for row in results if row["subject"] == subject], name)
                for name in strategies
            }
            for subject in subjects
        },
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
