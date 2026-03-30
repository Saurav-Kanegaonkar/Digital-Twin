"""
BlackBox Hackathon — Mega-Study Baseline Script
================================================
Tests persona predictions against mega-study surveys.
Uses full persona (625 items) for maximum data.
Scores by question category (PREFERENCE, KNOWLEDGE, BEHAVIORAL, EMOTIONAL, PERSONAL_FACT).

Usage:
    python mega_study_baseline.py --study junk_fees --n_people 10
    python mega_study_baseline.py --study privacy --n_people 20
    python mega_study_baseline.py --study all --n_people 5
    python mega_study_baseline.py --score_only --study junk_fees
"""

import json, re, time, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(".")
PERSONAS_DIR = BASE_DIR / "data" / "personas_json"
MEGA_STUDIES_DIR = BASE_DIR / "data" / "mega_studies"
CONFIGS_PATH = BASE_DIR / "configs" / "mega_study_configs.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

MODEL = "gpt-4.1-mini"
TEMPERATURE = 0

ALL_STUDIES = [
    'accuracy_nudges', 'affective_priming', 'consumer_minimalism',
    'context_effects', 'default_eric', 'digital_certification',
    'hiring_algorithms', 'idea_evaluation', 'idea_generation',
    'infotainment', 'junk_fees', 'obedient_twins',
    'preference_redistribution', 'privacy', 'promiscuous_donors',
    'quantitative_intuition', 'recommendation_algorithms',
    'story_beliefs', 'targeting_fairness'
]


# ============================================================
# Load question category configs
# ============================================================
def load_question_configs(study_name):
    """Load question category config for a study. Returns dict: Q_key -> {category, scoreable}"""
    if not CONFIGS_PATH.exists():
        return {}
    with open(CONFIGS_PATH) as f:
        all_configs = json.load(f)
    study_cfg = all_configs.get(study_name, {})
    questions = study_cfg.get("questions", [])
    return {q["question_id"]: q for q in questions}


def pid_num(pid):
    m = re.search(r'(\d+)', str(pid))
    return int(m.group(1)) if m else 0


def results_file(study):
    return OUTPUTS_DIR / f"mega_{study}_predictions.json"


def load_results(study):
    rf = results_file(study)
    if rf.exists():
        with open(rf) as f:
            return json.load(f)
    return {"model": MODEL, "temperature": TEMPERATURE, "study": study, "predictions": {}}


def save_results(results, study):
    with open(results_file(study), "w") as f:
        json.dump(results, f, indent=2)


# ============================================================
# Load persona and convert to text
# ============================================================
def load_persona_text(pid):
    """Load full persona JSON and convert to text."""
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
        for q in block.get("Questions", []):
            qt = q.get("QuestionType", "")
            tx = q.get("QuestionText", "")
            if q.get("is_descriptive") or qt == "DB":
                continue
            if qt == "MC":
                opts = q.get("Options", [])
                ans = q.get("Answers", {})
                lines.append(tx)
                lines.append("Question Type: Single Choice")
                lines.append("Options:")
                for i, o in enumerate(opts, 1):
                    lines.append(f"  {i} - {o}")
                lines.append(f"Answer: {ans.get('SelectedText', '')}")
                lines.append("")
            elif qt == "Matrix":
                rows = q.get("Rows", [])
                cols = q.get("Columns", [])
                ans = q.get("Answers", {})
                pos = ans.get("SelectedByPosition", [])
                lines.append(tx)
                lines.append("Question Type: Matrix")
                lines.append("Options:")
                for i, c in enumerate(cols, 1):
                    lines.append(f"  {i} = {c}")
                for i, row in enumerate(rows):
                    if i < len(pos):
                        p = pos[i]
                        ct = cols[p-1] if p-1 < len(cols) else str(p)
                        lines.append(f"{i+1}. {row}")
                        lines.append(f"Answer: {p} - {ct}")
                lines.append("")
            elif qt == "TE":
                ans = q.get("Answers", {})
                lines.append(tx)
                lines.append("Question Type: Text Entry")
                lines.append(f"Answer: {ans.get('Text', '')}")
                lines.append("")
            elif qt == "Slider":
                stmts = q.get("Statements", [])
                ans = q.get("Answers", {})
                vals = ans.get("Values", [])
                lines.append(tx)
                lines.append("Question Type: Slider")
                for i, s in enumerate(stmts):
                    v = vals[i] if i < len(vals) else "N/A"
                    lines.append(f"{i+1}. {s}")
                    lines.append(f"Answer: {v}")
                lines.append("")
    return "\n".join(lines)


# ============================================================
# Load mega-study data
# ============================================================
def load_mega_study(study):
    """Load the HuggingFace-downloaded mega-study data."""
    hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
    if not hf_path.exists():
        print(f"  [ERROR] {hf_path} not found. Download it first.")
        return None
    with open(hf_path) as f:
        return json.load(f)


# ============================================================
# Extract ground truth from survey_json
# ============================================================
def extract_ground_truth(survey_json_str):
    """Parse the survey JSON and extract answerable questions with their answers."""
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
                                        "answer_position": pos,
                                        "n_options": len(cols)
                                    })
                        elif positions is not None:
                            ground_truth.append({
                                "qid": f"{qid}_sub0", "type": "Matrix",
                                "answer_position": positions,
                                "n_options": len(cols)
                            })
                    elif qtype == "Slider":
                        values = answers.get("Values", [])
                        for i, val in enumerate(values):
                            if val is not None:
                                ground_truth.append({
                                    "qid": f"{qid}_sub{i}", "type": "Slider",
                                    "answer_value": val
                                })
                    elif qtype == "TE":
                        text = answers.get("Text", "")
                        if text:
                            ground_truth.append({
                                "qid": qid, "type": "TE",
                                "answer_text": text
                            })

    if isinstance(elements, list):
        process_elements(elements)
    elif isinstance(elements, dict) and "Elements" in elements:
        process_elements(elements["Elements"])

    return ground_truth


# ============================================================
# Parse LLM response
# ============================================================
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


# ============================================================
# Score predictions against ground truth
# ============================================================
def score_predictions(predictions, ground_truth, question_configs=None):
    """Score LLM predictions against ground truth answers."""
    details = []
    scores = []

    if not predictions or not isinstance(predictions, dict):
        return {"per_person_accuracy": 0, "n_scored": 0, "details": []}

    # Expand predictions: if a response has a list of SelectedByPosition,
    # split into sub-items (Q19 with 8 answers -> Q19_sub0..Q19_sub7)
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

    # Build ordered prediction keys
    pred_keys = sorted(expanded_preds.keys(), key=lambda k: (
        int(k.replace("Q", "").split("_sub")[0]),
        int(k.split("_sub")[1]) if "_sub" in k else -1
    ))

    # Match by position
    for i, gt in enumerate(ground_truth):
        if i >= len(pred_keys):
            break
        pkey = pred_keys[i]
        pred = expanded_preds[pkey]

        # Look up category from config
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


# ============================================================
# Cross-person correlation with category breakdown
# ============================================================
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
        for cat, scores_list in cat_scores.items():
            cat_accs[cat].append(np.mean(scores_list))

    accs = [pd["per_person_accuracy"] for pd in ppl.values() if "per_person_accuracy" in pd]

    print("\n" + "=" * 60)
    print(f"MEGA-STUDY SCORING: {study}")
    print("=" * 60)
    print(f"People: {len(ppl)}")
    print(f"Questions scored: {len(corrs)}")
    if accs:
        print(f"Avg accuracy:       {np.mean(accs):.4f}  (paper: 0.748)")
    if corrs:
        print(f"Avg correlation:    {np.mean(corrs):.4f}  (paper: 0.197)")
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
    print("Benchmarks (paper overall across 19 studies):")
    print("  Paper GPT-4.1 temp=0:  acc=0.752, corr=0.232")
    print("  Paper GPT-4.1-mini:    acc=0.748, corr=0.197")
    print("  Random baseline:       acc=0.629")


# ============================================================
# Call LLM
# ============================================================
def call_llm(client, persona_text, survey_text):
    sys = (
        "You are an AI assistant tasked with simulating a specific real person. "
        "Below is their complete profile — every answer they gave across hundreds "
        "of survey questions about their personality, values, cognitive style, "
        "risk preferences, and consumer behavior.\n\n"
        "When answering new questions, you must:\n"
        "- Respond EXACTLY as this specific person would, not as an average person\n"
        "- Stay consistent with their demonstrated patterns, biases, and tendencies\n"
        "- Account for their emotional tendencies, not just rational preferences\n"
        "- Remember that real humans are often inconsistent, irrational, and biased\n"
        "- Do NOT default to the most 'reasonable' or 'normative' answer\n\n"
        "=== THIS PERSON'S COMPLETE PROFILE ===\n\n" + persona_text
    )

    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": sys},
            {"role": "user", "content": survey_text}
        ],
        max_tokens=4096
    )
    return resp.choices[0].message.content


# ============================================================
# Run predictions for a study
# ============================================================
def run(study_name, n_people):
    client = OpenAI()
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
    else:
        print("WARNING: No question config found — categories will be UNKNOWN")

    results = load_results(study_name)
    done = set(results.get("predictions", {}).keys())

    study_data.sort(key=lambda x: pid_num(x["PID"]))
    todo = [entry for entry in study_data if entry["PID"] not in done]

    print(f"Done: {len(done)} | Todo: {len(todo)} | Will process: {min(n_people, len(todo))}")
    print(f"Model: {MODEL} | Temp: {TEMPERATURE}")
    print("=" * 60)

    selected = todo[:n_people]

    for i, entry in enumerate(selected):
        pid = entry["PID"]
        print(f"\n[{i+1}/{len(selected)}] {pid}...")

        persona_text = load_persona_text(pid)
        if not persona_text:
            print(f"  [SKIP] No persona found for {pid}")
            continue
        print(f"  Persona: ~{int(len(persona_text.split()) * 1.3)} tokens")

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


# ============================================================
# Run all studies
# ============================================================
def run_all(n_people_per_study):
    for study in ALL_STUDIES:
        hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
        if not hf_path.exists():
            print(f"\n[SKIP] {study} — no data file found")
            continue
        print(f"\n{'='*60}")
        print(f"RUNNING: {study}")
        print(f"{'='*60}")
        run(study, n_people_per_study)


# ============================================================
# Main
# ============================================================
def main():
    p = argparse.ArgumentParser(description="BlackBox Mega-Study Baseline")
    p.add_argument("--study", type=str, default="junk_fees",
                   help="Study name or 'all' for all studies")
    p.add_argument("--n_people", type=int, default=10)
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
        run_all(a.n_people)
    else:
        run(a.study, a.n_people)


if __name__ == "__main__":
    main()