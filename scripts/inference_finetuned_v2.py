#!/usr/bin/env python3
"""
Inference with Fine-Tuned Models for Digital Twins
====================================================
Loads base model + QLoRA adapter and runs mega-study predictions.
Supports both Llama 3.1 8B and Qwen 2.5 7B.

Requirements:
    pip install torch transformers peft bitsandbytes accelerate numpy

Usage:
    # Llama inference
    python inference_finetuned_v2.py --model_type llama --study preference_redistribution --n_people 10

    # Qwen inference
    python inference_finetuned_v2.py --model_type qwen --study preference_redistribution --n_people 10

    # All studies
    python inference_finetuned_v2.py --model_type llama --study all --n_people 50

    # Score existing results only
    python inference_finetuned_v2.py --model_type llama --score_only --study preference_redistribution

    # Custom adapter path
    python inference_finetuned_v2.py --model_type llama --adapter_path /path/to/adapter --study hiring_algorithms
"""

import json, re, time, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Model configs ─────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    "llama": {
        "model_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "default_adapter": "llama-twin-adapter-v2",
        "output_prefix": "llama_finetuned",
    },
    "qwen": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "default_adapter": "qwen-twin-adapter",
        "output_prefix": "qwen_finetuned",
    },
}

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(".")
PERSONAS_NARRATIVE_DIR = BASE_DIR / "data" / "personas_narrative"
PERSONAS_EXTENDED_NARRATIVE_DIR = BASE_DIR / "data" / "personas_extended_narrative"
MEGA_STUDIES_DIR = BASE_DIR / "data" / "mega_studies"
CONFIGS_PATH = BASE_DIR / "configs" / "mega_study_configs.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

MAX_NEW_TOKENS = 4096

ALL_STUDIES = [
    'accuracy_nudges', 'affective_priming', 'consumer_minimalism',
    'context_effects', 'default_eric', 'digital_certification',
    'hiring_algorithms', 'idea_evaluation', 'idea_generation',
    'infotainment', 'junk_fees', 'obedient_twins',
    'preference_redistribution', 'privacy', 'promiscuous_donors',
    'quantitative_intuition', 'recommendation_algorithms',
    'story_beliefs', 'targeting_fairness'
]

SYSTEM_PROMPT_TEMPLATE = (
    "You are an AI assistant tasked with simulating a specific real person. "
    "Below is their complete profile — a summary of their personality, values, "
    "cognitive style, risk preferences, and consumer behavior.\n\n"
    "When answering new questions, you must:\n"
    "- Respond EXACTLY as this specific person would, not as an average person\n"
    "- Stay consistent with their demonstrated patterns, biases, and tendencies\n"
    "- Do NOT default to the most 'reasonable' or 'normative' answer\n\n"
    "=== THIS PERSON'S PROFILE ===\n\n{persona}"
)


# ── Data loading helpers ──────────────────────────────────────────────────

def load_question_configs(study_name):
    if not CONFIGS_PATH.exists():
        return {}
    with open(CONFIGS_PATH) as f:
        all_configs = json.load(f)
    study_cfg = all_configs.get(study_name, {})
    return {q["question_id"]: q for q in study_cfg.get("questions", [])}


def pid_num(pid):
    m = re.search(r'(\d+)', str(pid))
    return int(m.group(1)) if m else 0


def results_file(study, output_prefix):
    return OUTPUTS_DIR / f"mega_{study}_{output_prefix}_predictions.json"


def load_results(study, output_prefix, model_name, adapter_path):
    rf = results_file(study, output_prefix)
    if rf.exists():
        with open(rf) as f:
            return json.load(f)
    return {"model": model_name, "adapter": str(adapter_path),
            "temperature": 0, "study": study,
            "persona_type": "narrative_finetuned", "predictions": {}}


def save_results(results, study, output_prefix):
    with open(results_file(study, output_prefix), "w") as f:
        json.dump(results, f, indent=2)


def load_persona_narrative(pid, use_extended=False):
    pid_clean = pid.replace("pid_", "")
    if use_extended:
        path = PERSONAS_EXTENDED_NARRATIVE_DIR / f"pid_{pid_clean}_extended_narrative.txt"
        if path.exists():
            with open(path) as f:
                return f.read()
    path = PERSONAS_NARRATIVE_DIR / f"pid_{pid_clean}_narrative.txt"
    if path.exists():
        with open(path) as f:
            return f.read()
    return None


def load_mega_study(study):
    hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
    if not hf_path.exists():
        print(f"  [ERROR] {hf_path} not found.")
        return None
    with open(hf_path) as f:
        return json.load(f)


# ── Response parsing & scoring ────────────────────────────────────────────

def extract_ground_truth(survey_json_str):
    try:
        data = json.loads(survey_json_str) if isinstance(survey_json_str, str) else survey_json_str
    except json.JSONDecodeError:
        return []

    ground_truth = []
    elements = data.get("Elements", data) if isinstance(data, dict) else data

    def process_elements(elements):
        for elem in elements:
            if not isinstance(elem, dict):
                continue
            if elem.get("ElementType") in ["Branch", "Randomizer", "Group"]:
                process_elements(elem.get("Elements", []))
                continue
            if elem.get("ElementType") == "Block":
                for q in elem.get("Questions", []):
                    if q.get("is_descriptive") or q.get("QuestionType") == "DB":
                        continue
                    qid = q.get("QuestionID", "")
                    qtype = q.get("QuestionType", "")
                    answers = q.get("Answers", {})
                    if not answers:
                        continue
                    if qtype == "MC":
                        pos = answers.get("SelectedByPosition")
                        if pos is not None:
                            ground_truth.append({
                                "qid": qid, "type": "MC",
                                "answer_position": pos,
                                "answer_text": answers.get("SelectedText", ""),
                                "n_options": len(q.get("Options", []))
                            })
                    elif qtype == "Matrix":
                        positions = answers.get("SelectedByPosition", [])
                        cols = q.get("Columns", [])
                        if isinstance(positions, list):
                            for i, pos in enumerate(positions):
                                if pos is not None:
                                    ground_truth.append({
                                        "qid": f"{qid}_sub{i}", "type": "Matrix",
                                        "answer_position": pos, "n_options": len(cols)
                                    })
                        elif positions is not None:
                            ground_truth.append({
                                "qid": f"{qid}_sub0", "type": "Matrix",
                                "answer_position": positions, "n_options": len(cols)
                            })
                    elif qtype == "Slider":
                        for i, val in enumerate(answers.get("Values", [])):
                            if val is not None:
                                ground_truth.append({
                                    "qid": f"{qid}_sub{i}", "type": "Slider",
                                    "answer_value": val
                                })
                    elif qtype == "TE":
                        text = answers.get("Text", "")
                        if text:
                            ground_truth.append({
                                "qid": qid, "type": "TE", "answer_text": text
                            })

    if isinstance(elements, list):
        process_elements(elements)
    elif isinstance(elements, dict) and "Elements" in elements:
        process_elements(elements["Elements"])
    return ground_truth


def parse_response(raw):
    c = raw.strip()
    c = re.sub(r'^```json\s*', '', c)
    c = re.sub(r'^```\s*', '', c)
    c = re.sub(r'\s*```$', '', c)
    idx = c.find('{')
    if idx > 0:
        c = c[idx:]
    elif idx < 0:
        print(f"  [WARNING] No JSON object found in response")
        return None

    # Remove control characters that break JSON parsing
    c = re.sub(r'[\x00-\x1f\x7f]', ' ', c)

    # Try parsing as-is first
    try:
        return json.loads(c)
    except json.JSONDecodeError:
        pass

    # If "Extra data" error — find the matching closing brace for the first object
    depth = 0
    end = -1
    for i, ch in enumerate(c):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    if end > 0:
        try:
            return json.loads(c[:end + 1])
        except json.JSONDecodeError as e:
            print(f"  [WARNING] JSON parse failed after brace matching: {e}")
            return None

    print(f"  [WARNING] Could not extract valid JSON from response")
    return None


def score_predictions(predictions, ground_truth, question_configs=None):
    details = []
    scores = []

    if not predictions or not isinstance(predictions, dict):
        return {"per_person_accuracy": 0, "n_scored": 0, "details": []}

    expanded_preds = {}
    for qkey, pred in predictions.items():
        if not isinstance(pred, dict):
            continue
        answers = pred.get("Answers", pred)
        positions = answers.get("SelectedByPosition")
        if isinstance(positions, list):
            for i, pos in enumerate(positions):
                expanded_preds[f"{qkey}_sub{i}"] = {"SelectedByPosition": pos}
        else:
            expanded_preds[qkey] = answers

    pred_keys = sorted(expanded_preds.keys(), key=lambda k: (
        int(k.replace("Q", "").split("_sub")[0]),
        int(k.split("_sub")[1]) if "_sub" in k else -1
    ))

    for i, gt in enumerate(ground_truth):
        if i >= len(pred_keys):
            break
        pkey = pred_keys[i]
        pred = expanded_preds[pkey]

        category = "UNKNOWN"
        scoreable = True
        if question_configs:
            cfg = question_configs.get(pkey, {})
            if not cfg:
                cfg = question_configs.get(gt["qid"], {})
            category = cfg.get("category", "UNKNOWN")
            if category == "KNOWLEDGE":
                scoreable = False

        if gt["type"] in ("MC", "Matrix"):
            true_pos = gt["answer_position"]
            pred_pos = pred.get("SelectedByPosition")

            if pred_pos is None:
                continue

            try:
                pred_pos = int(pred_pos)
            except (ValueError, TypeError):
                continue

            acc = 1.0 if pred_pos == true_pos else 0.0
            detail = {
                "qid": gt["qid"], "pred_key": pkey,
                "true": true_pos, "predicted": pred_pos,
                "accuracy": acc, "category": category,
                "scoreable": scoreable
            }
            details.append(detail)
            if scoreable:
                scores.append(acc)

    n_scored = len(scores)
    per_person_accuracy = np.mean(scores) if scores else 0

    return {
        "per_person_accuracy": round(float(per_person_accuracy), 4),
        "n_scored": n_scored,
        "details": details
    }


def cross_person_correlation(results, output_prefix=""):
    study = results.get("study", "unknown")
    ppl = results.get("predictions", {})

    qdata = defaultdict(lambda: {"true": [], "pred": [], "category": "UNKNOWN"})
    for pid, pd in ppl.items():
        for d in pd.get("details", []):
            qid = d.get("qid")
            tv = d.get("true")
            pv = d.get("predicted")
            cat = d.get("category", "UNKNOWN")
            if tv is not None and pv is not None:
                qdata[qid]["true"].append(float(tv))
                qdata[qid]["pred"].append(float(pv))
                qdata[qid]["category"] = cat

    corrs = []
    per_q = []
    cat_corrs = defaultdict(list)
    cat_accs = defaultdict(list)

    for qid, d in sorted(qdata.items()):
        n = len(d["true"])
        cat = d["category"]
        if n < 5:
            continue
        ta = np.array(d["true"])
        pa = np.array(d["pred"])
        if np.std(ta) == 0 or np.std(pa) == 0:
            r = 0.0
            per_q.append({"qid": qid, "n": n, "r": 0.0, "category": cat, "note": "no variance"})
        else:
            r = np.corrcoef(ta, pa)[0, 1]
            if np.isnan(r):
                continue
            per_q.append({"qid": qid, "n": n, "r": round(r, 4), "category": cat})
        corrs.append(r)
        cat_corrs[cat].append(r)

    for pid, pd in ppl.items():
        cat_scores = defaultdict(list)
        for d in pd.get("details", []):
            cat = d.get("category", "UNKNOWN")
            acc = d.get("accuracy")
            if acc is not None:
                cat_scores[cat].append(acc)
        for cat, sl in cat_scores.items():
            cat_accs[cat].append(np.mean(sl))

    accs = [pd["per_person_accuracy"] for pd in ppl.values() if "per_person_accuracy" in pd]

    model_label = output_prefix.replace("_", " ").title() if output_prefix else "Fine-tuned"

    print("\n" + "=" * 60)
    print(f"MEGA-STUDY ({model_label}, narrative persona): {study}")
    print("=" * 60)
    print(f"People: {len(ppl)}")
    print(f"Questions scored: {len(corrs)}")
    if accs:
        print(f"Avg accuracy:       {np.mean(accs):.4f}")
    if corrs:
        print(f"Avg correlation:    {np.mean(corrs):.4f}")
        print(f"Median correlation: {np.median(corrs):.4f}")

    print()
    print("BY CATEGORY:")
    print(f"  {'Category':<16s} {'Acc':>6s} {'Corr':>6s} {'Qs':>4s}")
    print(f"  {'-'*16} {'-'*6} {'-'*6} {'-'*4}")
    all_cats = sorted(set(list(cat_corrs.keys()) + list(cat_accs.keys())))
    for cat in all_cats:
        c_acc = np.mean(cat_accs[cat]) if cat in cat_accs else 0
        c_corr = np.mean(cat_corrs[cat]) if cat in cat_corrs else 0
        n_qs = len(cat_corrs.get(cat, []))
        print(f"  {cat:<16s} {c_acc:>6.3f} {c_corr:>6.3f} {n_qs:>4d}")

    print()
    if per_q:
        per_q.sort(key=lambda x: x.get("r", 0), reverse=True)
        print("Top 5 questions:")
        for q in per_q[:5]:
            print(f"  {q['qid']}: r={q['r']:.3f} (n={q['n']}) [{q.get('category','')}]")
        print("Bottom 5 questions:")
        for q in per_q[-5:]:
            print(f"  {q['qid']}: r={q['r']:.3f} (n={q['n']}) [{q.get('category','')}]")

    print()
    print("Comparison baselines:")
    print("  Paper GPT-4.1 (full):      r=0.310")
    print("  GPT-4.1-mini (full):       r=0.186")
    print("  Llama 8B zero-shot (sum):  r=0.162")
    print("  Qwen 7B zero-shot (sum):   r=0.057")


# ── Model loading ─────────────────────────────────────────────────────────

def load_model(model_name, adapter_path, hf_token=None):
    """Load base model with QLoRA adapter for inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print(f"Loading base model: {model_name}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        token=hf_token,
    )

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    # Only set pad token if model doesn't have one (Qwen has its own)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Model loaded. Device: {next(model.parameters()).device}")
    print(f"Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    return model, tokenizer


def generate_response(model, tokenizer, persona_text, survey_text):
    """Generate a response using the fine-tuned model."""
    import torch

    system = SYSTEM_PROMPT_TEMPLATE.format(persona=persona_text)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": survey_text},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    if hasattr(input_ids, 'input_ids'):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(model.device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,  # Greedy (temperature=0)
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only the new tokens
    response_ids = output[0][input_ids.shape[1]:]
    return tokenizer.decode(response_ids, skip_special_tokens=True)


# ── Main run loop ─────────────────────────────────────────────────────────

def run(model, tokenizer, study_name, n_people, output_prefix, model_name, adapter_path, target_pids=None, use_extended=False):
    question_configs = load_question_configs(study_name)

    study_data = load_mega_study(study_name)
    if not study_data:
        return

    print(f"Study: {study_name} | {len(study_data)} people available")
    if question_configs:
        cats = defaultdict(int)
        for q in question_configs.values():
            cats[q.get("category", "?")] += 1
        print(f"Config loaded: {dict(cats)}")

    results = load_results(study_name, output_prefix, model_name, adapter_path)
    done = set(results.get("predictions", {}).keys())

    study_data.sort(key=lambda x: pid_num(x["PID"]))

    if target_pids:
        # Filter to only target PIDs
        todo = [entry for entry in study_data if entry["PID"] in target_pids and entry["PID"] not in done]
        print(f"Target PIDs: {len(target_pids)} | In study: {len(todo)} | Already done: {len(target_pids & done)}")
    else:
        todo = [entry for entry in study_data if entry["PID"] not in done]

    print(f"Done: {len(done)} | Todo: {len(todo)} | Will process: {min(n_people, len(todo))}")
    print("=" * 60)

    selected = todo[:n_people]

    for i, entry in enumerate(selected):
        pid = entry["PID"]
        print(f"\n[{i+1}/{len(selected)}] {pid}...", flush=True)

        persona_text = load_persona_narrative(pid, use_extended=use_extended)
        if not persona_text:
            print(f"  [SKIP] No {'extended ' if use_extended else ''}narrative persona found for {pid}")
            continue
        print(f"  Narrative: ~{int(len(persona_text.split()) * 1.3)} tokens", flush=True)

        survey_text = entry["survey_text"]
        ground_truth = extract_ground_truth(entry["survey_json"])
        print(f"  Questions: {len(ground_truth)} scoreable items")

        if len(ground_truth) == 0:
            print(f"  [SKIP] No scoreable questions found")
            continue

        t0 = time.time()
        try:
            raw = generate_response(model, tokenizer, persona_text, survey_text)
            elapsed = time.time() - t0
            print(f"  Generate: {elapsed:.1f}s ({len(raw)} chars)")
        except Exception as e:
            print(f"  [ERROR] {e}")
            continue

        preds = parse_response(raw)
        if not preds:
            continue

        result = score_predictions(preds, ground_truth, question_configs)
        print(f"  Accuracy: {result['per_person_accuracy']:.4f} | Items: {result['n_scored']}")

        cat_scores = defaultdict(list)
        for d in result["details"]:
            cat_scores[d.get("category", "UNKNOWN")].append(d["accuracy"])
        for cat, sc in sorted(cat_scores.items()):
            print(f"    {cat}: {np.mean(sc):.3f} ({len(sc)} items)")

        results["predictions"][pid] = result
        save_results(results, study_name, output_prefix)
        print(f"  Saved ({len(results['predictions'])} total)")

    print("\n" + "=" * 60)
    if len(results["predictions"]) >= 5:
        cross_person_correlation(results, output_prefix)
    else:
        print(f"Have {len(results['predictions'])} people. Need 5+ for cross-person correlation.")


def main():
    p = argparse.ArgumentParser(description="Mega-Study — Fine-Tuned Model Inference (Llama / Qwen)")
    p.add_argument("--model_type", type=str, required=True, choices=["llama", "qwen"],
                    help="Which model to use: llama or qwen")
    p.add_argument("--study", type=str, default="preference_redistribution")
    p.add_argument("--n_people", type=int, default=10)
    p.add_argument("--score_only", action="store_true")
    p.add_argument("--adapter_path", type=str, default=None,
                    help="Path to trained QLoRA adapter (default: auto from model_type)")
    p.add_argument("--hf_token", type=str, default=None,
                    help="HuggingFace token (or set HF_TOKEN env var)")
    p.add_argument("--pids", type=str, default=None,
                    help="Comma-separated list of PIDs to test (e.g., pid_1000,pid_1001)")
    p.add_argument("--use_extended_narrative", action="store_true",
                    help="Use extended narrative personas (~900 tokens) instead of standard (~300 tokens)")
    a = p.parse_args()

    import os
    hf_token = a.hf_token or os.environ.get("HF_TOKEN")

    # Get model config
    cfg = MODEL_CONFIGS[a.model_type]
    model_name = cfg["model_name"]
    output_prefix = cfg["output_prefix"]
    adapter_path = a.adapter_path or cfg["default_adapter"]

    # Parse target PIDs if provided
    target_pids = None
    if a.pids:
        target_pids = set(a.pids.split(","))
        print(f"TARGET PIDs: {len(target_pids)} specified")

    persona_label = "extended narrative (~900 tokens)" if a.use_extended_narrative else "narrative (~300 tokens)"

    print("=" * 60)
    print(f"MODEL: {model_name}")
    print(f"ADAPTER: {adapter_path}")
    print(f"PERSONA: {persona_label}")
    print(f"OUTPUT PREFIX: {output_prefix}")
    print("=" * 60)

    if a.score_only:
        if a.study == "all":
            for study in ALL_STUDIES:
                rf = results_file(study, output_prefix)
                if rf.exists():
                    results = load_results(study, output_prefix, model_name, adapter_path)
                    if len(results.get("predictions", {})) >= 5:
                        cross_person_correlation(results, output_prefix)
        else:
            results = load_results(a.study, output_prefix, model_name, adapter_path)
            cross_person_correlation(results, output_prefix)
    else:
        model, tokenizer = load_model(model_name, adapter_path, hf_token)

        if a.study == "all":
            for study in ALL_STUDIES:
                hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
                if not hf_path.exists():
                    continue
                print(f"\n{'='*60}")
                print(f"RUNNING: {study}")
                print(f"{'='*60}")
                run(model, tokenizer, study, a.n_people, output_prefix, model_name, adapter_path, target_pids, a.use_extended_narrative)
        else:
            run(model, tokenizer, a.study, a.n_people, output_prefix, model_name, adapter_path, target_pids, a.use_extended_narrative)


if __name__ == "__main__":
    main()