"""
BlackBox Hackathon — Mega-Study Qwen 2.5 7B (Compressed Persona) / Vast.ai
===========================================================================
Uses:
- Qwen 2.5 7B on Vast.ai (vLLM, 32K context)
- Compressed personas (~13K tokens) — removes cognitive tests, uses scale endpoints
- Saves to mega_{study}_qwen_compressed_predictions.json

Usage:
    python mega_study_qwen_compressed.py --study preference_redistribution --n_people 50
    python mega_study_qwen_compressed.py --study all --n_people 50
    python mega_study_qwen_compressed.py --score_only --study preference_redistribution
"""

import json, re, time, argparse
import httpx
import numpy as np
from pathlib import Path
from collections import defaultdict
from openai import OpenAI

BASE_DIR = Path(".")
PERSONAS_DIR = BASE_DIR / "data" / "personas_json"
MEGA_STUDIES_DIR = BASE_DIR / "data" / "mega_studies"
CONFIGS_PATH = BASE_DIR / "configs" / "mega_study_configs.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# Vast.ai config
VLLM_BASE_URL = "http://194.228.55.129:31061/v1"
VLLM_API_KEY = "dummy"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEMPERATURE = 0
MAX_TOKENS = 4096

# Blocks to skip (cognitive tests that don't help predict preferences)
SKIP_BLOCK_STARTERS = [
    'Emily',
    'Do you think that the following statement is true or false',
    'Imagine you see a number of cards',
]

ALL_STUDIES = [
    'accuracy_nudges', 'affective_priming', 'consumer_minimalism',
    'context_effects', 'default_eric', 'digital_certification',
    'hiring_algorithms', 'idea_evaluation', 'idea_generation',
    'infotainment', 'junk_fees', 'obedient_twins',
    'preference_redistribution', 'privacy', 'promiscuous_donors',
    'quantitative_intuition', 'recommendation_algorithms',
    'story_beliefs', 'targeting_fairness'
]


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


def results_file(study):
    return OUTPUTS_DIR / f"mega_{study}_qwen_compressed_predictions.json"


def load_results(study):
    rf = results_file(study)
    if rf.exists():
        with open(rf) as f:
            return json.load(f)
    return {"model": MODEL, "temperature": TEMPERATURE, "study": study,
            "persona_type": "compressed", "predictions": {}}


def save_results(results, study):
    with open(results_file(study), "w") as f:
        json.dump(results, f, indent=2)


def load_compressed_persona(pid):
    """Load persona JSON, skip cognitive tests, compress options to scale endpoints."""
    pid_clean = pid.replace("pid_", "")
    persona_path = PERSONAS_DIR / f"{pid}_mega_persona.json"
    if not persona_path.exists():
        persona_path = PERSONAS_DIR / f"pid_{pid_clean}_mega_persona.json"
    if not persona_path.exists():
        return None

    with open(persona_path) as f:
        data = json.load(f)

    lines = []
    for block in data:
        # Check if block should be skipped
        first_q = ''
        for q in block.get('Questions', []):
            if not q.get('is_descriptive') and q.get('QuestionType') != 'DB':
                first_q = q.get('QuestionText', '')
                break
        if any(first_q.startswith(s) for s in SKIP_BLOCK_STARTERS):
            continue

        for q in block.get('Questions', []):
            qt = q.get('QuestionType', '')
            tx = q.get('QuestionText', '')
            if q.get('is_descriptive') or qt == 'DB':
                continue
            ans = q.get('Answers', {})

            if qt == 'MC':
                opts = q.get('Options', [])
                sel = str(ans.get('SelectedText', ''))
                if len(opts) > 2:
                    scale = f'[{opts[0]}...{opts[-1]}]'
                else:
                    scale = f'[{"/".join(str(o) for o in opts)}]'
                lines.append(f'{tx} {scale}')
                lines.append(f'Answer: {sel}')
            elif qt == 'Matrix':
                rows = q.get('Rows', [])
                cols = q.get('Columns', [])
                pos = ans.get('SelectedByPosition', [])
                if len(cols) > 2:
                    scale = f'[{cols[0]}...{cols[-1]}]'
                else:
                    scale = f'[{"/".join(str(c) for c in cols)}]'
                lines.append(f'{tx} {scale}')
                for i, row in enumerate(rows):
                    if i < len(pos):
                        p = pos[i]
                        ct = cols[p-1] if p-1 < len(cols) else str(p)
                        lines.append(f'  {row}: {ct}')
            elif qt == 'TE':
                lines.append(f'{tx}')
                lines.append(f'Answer: {str(ans.get("Text", ""))}')
            elif qt == 'Slider':
                stmts = q.get('Statements', [])
                vals = ans.get('Values', [])
                lines.append(tx)
                for i, s in enumerate(stmts):
                    v = vals[i] if i < len(vals) else 'N/A'
                    lines.append(f'  {s}: {v}')
            lines.append('')

    return '\n'.join(lines)


def load_mega_study(study):
    hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
    if not hf_path.exists():
        print(f"  [ERROR] {hf_path} not found.")
        return None
    with open(hf_path) as f:
        return json.load(f)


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
    try:
        return json.loads(c)
    except json.JSONDecodeError as e:
        print(f"  [WARNING] JSON parse failed: {e}")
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
            category = cfg.get("category", "UNKNOWN")
            scoreable = cfg.get("scoreable", True)
        if not scoreable:
            continue

        if gt["type"] in ["MC", "Matrix"]:
            tv = gt.get("answer_position")
            pv = pred.get("SelectedByPosition") or pred.get("answer_position")
            if tv is None or pv is None:
                continue
            try:
                tv, pv = int(tv), int(pv)
            except (ValueError, TypeError):
                continue
            nr = max(gt.get("n_options", 5) - 1, 1)
            acc = 1 - abs(tv - pv) / nr
            scores.append(acc)
            details.append({
                "qid": gt.get("qid", pkey), "type": gt["type"],
                "true": tv, "predicted": pv, "accuracy": round(acc, 3),
                "category": category, "pred_key": pkey
            })
        elif gt["type"] == "Slider":
            tv = gt.get("answer_value")
            vals = pred.get("Values") or pred.get("values")
            if isinstance(vals, list) and len(vals) > 0:
                pv = vals[0]
            else:
                pv = pred.get("answer_value") or pred.get("SelectedByPosition")
            if tv is None or pv is None:
                continue
            try:
                tv, pv = float(str(tv)), float(str(pv))
            except (ValueError, TypeError):
                continue
            acc = 1 - abs(tv - pv) / 100
            scores.append(acc)
            details.append({
                "qid": gt.get("qid", pkey), "type": gt["type"],
                "true": tv, "predicted": pv, "accuracy": round(acc, 3),
                "category": category, "pred_key": pkey
            })

    return {
        "per_person_accuracy": round(np.mean(scores), 4) if scores else 0,
        "n_scored": len(scores),
        "details": details
    }


def cross_person_correlation(results):
    ppl = results.get("predictions", {})
    study = results.get("study", "unknown")

    if len(ppl) < 5:
        print(f"Need at least 5 people. Have {len(ppl)}.")
        return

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

    print("\n" + "=" * 60)
    print(f"MEGA-STUDY (Qwen 2.5 7B, compressed persona): {study}")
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
    print("Comparison:")
    print("  Llama summary:         see mega_{study}_llama_summary_predictions.json")
    print("  GPT-4.1-mini full:     see mega_{study}_predictions.json")
    print("  Paper GPT-4.1-mini:    acc=0.748, corr=0.197")


def call_llm(client, persona_text, survey_text):
    sys = (
        "You are an AI assistant tasked with simulating a specific real person. "
        "Below is their complete profile — their answers across personality, values, "
        "risk preferences, and consumer behavior questions.\n\n"
        "When answering new questions, you must:\n"
        "- Respond EXACTLY as this specific person would, not as an average person\n"
        "- Stay consistent with their demonstrated patterns, biases, and tendencies\n"
        "- Do NOT default to the most 'reasonable' or 'normative' answer\n\n"
        "=== THIS PERSON'S PROFILE ===\n\n" + persona_text
    )
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": sys},
            {"role": "user", "content": survey_text}
        ],
        max_tokens=MAX_TOKENS
    )
    return resp.choices[0].message.content


def run(study_name, n_people):
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY,
                    timeout=httpx.Timeout(300.0))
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

    results = load_results(study_name)
    done = set(results.get("predictions", {}).keys())

    study_data.sort(key=lambda x: pid_num(x["PID"]))
    todo = [entry for entry in study_data if entry["PID"] not in done]

    print(f"Done: {len(done)} | Todo: {len(todo)} | Will process: {min(n_people, len(todo))}")
    print(f"Model: {MODEL} | Persona: compressed | Temp: {TEMPERATURE}")
    print("=" * 60)

    selected = todo[:n_people]

    for i, entry in enumerate(selected):
        pid = entry["PID"]
        print(f"\n[{i+1}/{len(selected)}] {pid}...", flush=True)

        persona_text = load_compressed_persona(pid)
        if not persona_text:
            print(f"  [SKIP] No persona found for {pid}")
            continue
        print(f"  Compressed: ~{int(len(persona_text.split()) * 1.3)} tokens. Calling LLM...", flush=True)

        survey_text = entry["survey_text"]
        ground_truth = extract_ground_truth(entry["survey_json"])
        print(f"  Questions: {len(ground_truth)} scoreable items")

        if len(ground_truth) == 0:
            print(f"  [SKIP] No scoreable questions found")
            continue

        t0 = time.time()
        try:
            raw = call_llm(client, persona_text, survey_text)
            print(f"  LLM: {time.time()-t0:.1f}s")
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
        save_results(results, study_name)
        print(f"  Saved ({len(results['predictions'])} total)")

    print("\n" + "=" * 60)
    if len(results["predictions"]) >= 5:
        cross_person_correlation(results)
    else:
        print(f"Have {len(results['predictions'])} people. Need 5+ for cross-person correlation.")


def main():
    p = argparse.ArgumentParser(description="BlackBox Mega-Study — Qwen 2.5 7B Compressed / Vast.ai")
    p.add_argument("--study", type=str, default="preference_redistribution")
    p.add_argument("--n_people", type=int, default=50)
    p.add_argument("--score_only", action="store_true")
    a = p.parse_args()

    if a.score_only:
        if a.study == "all":
            for study in ALL_STUDIES:
                rf = results_file(study)
                if rf.exists():
                    results = load_results(study)
                    if len(results.get("predictions", {})) >= 5:
                        cross_person_correlation(results)
        else:
            results = load_results(a.study)
            cross_person_correlation(results)
    elif a.study == "all":
        for study in ALL_STUDIES:
            hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
            if not hf_path.exists():
                continue
            print(f"\n{'='*60}")
            print(f"RUNNING: {study}")
            print(f"{'='*60}")
            run(study, a.n_people)
    else:
        run(a.study, a.n_people)


if __name__ == "__main__":
    main()