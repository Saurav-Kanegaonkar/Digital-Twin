"""
BlackBox Hackathon — Baseline Replication Script v2
====================================================
Usage:
    python replication_baseline.py --migrate_pilot
    python replication_baseline.py --n_people 50
    python replication_baseline.py --n_people 10 --start_pid 1
    python replication_baseline.py --score_only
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
ANSWER_BLOCKS_DIR = BASE_DIR / "data" / "answer_blocks"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)
RESULTS_FILE = OUTPUTS_DIR / "wave4_predictions.json"
MODEL = "gpt-4.1-mini"
TEMPERATURE = 0


def pid_num(pid):
    m = re.search(r'(\d+)', pid)
    return int(m.group(1)) if m else 0


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return {"model": MODEL, "temperature": TEMPERATURE, "predictions": {}}


def save_results(r):
    with open(RESULTS_FILE, "w") as f:
        json.dump(r, f, indent=2)


def persona_to_text(data):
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


def build_test(answer_data):
    questions = []
    gt = []
    qc = 0
    for block in answer_data:
        for q in block.get("Questions", []):
            qt = q.get("QuestionType", "")
            tx = q.get("QuestionText", "")
            qid = q.get("QuestionID", "")
            if q.get("is_descriptive") or qt == "DB":
                continue
            if qt == "MC":
                qc += 1
                opts = q.get("Options", [])
                ans = q.get("Answers", {})
                questions.append(f"Q{qc}: {tx}")
                questions.append("Question Type: Single Choice")
                questions.append("Options:")
                for i, o in enumerate(opts, 1):
                    questions.append(f"  {i} - {o}")
                questions.append("Answer: [Masked]")
                questions.append("")
                gt.append({"q_num": qc, "qid": qid, "type": "MC",
                           "answer_position": ans.get("SelectedByPosition"),
                           "n_options": len(opts)})
            elif qt == "Matrix":
                rows = q.get("Rows", [])
                cols = q.get("Columns", [])
                ans = q.get("Answers", {})
                pos = ans.get("SelectedByPosition", [])
                for i, row in enumerate(rows):
                    qc += 1
                    questions.append(f"Q{qc}: {tx} - {row}")
                    questions.append("Question Type: Scale")
                    questions.append("Options:")
                    for j, c in enumerate(cols, 1):
                        questions.append(f"  {j} = {c}")
                    questions.append("Answer: [Masked]")
                    questions.append("")
                    gp = pos[i] if i < len(pos) else None
                    gt.append({"q_num": qc, "qid": f"{qid}_sub{i}", "type": "Matrix",
                               "answer_position": gp, "n_options": len(cols)})
            elif qt == "TE":
                qc += 1
                ans = q.get("Answers", {})
                questions.append(f"Q{qc}: {tx}")
                questions.append("Question Type: Text Entry")
                questions.append("Answer: [Masked]")
                questions.append("")
                gt.append({"q_num": qc, "qid": qid, "type": "TE",
                           "answer_text": ans.get("Text", "")})
            elif qt == "Slider":
                stmts = q.get("Statements", [])
                ans = q.get("Answers", {})
                vals = ans.get("Values", [])
                for i, s in enumerate(stmts):
                    qc += 1
                    questions.append(f"Q{qc}: {tx} - {s}")
                    questions.append("Question Type: Slider (0-100)")
                    questions.append("Answer: [Masked]")
                    questions.append("")
                    gv = vals[i] if i < len(vals) else None
                    gt.append({"q_num": qc, "qid": f"{qid}_sub{i}", "type": "Slider",
                               "answer_value": gv})
    return "\n".join(questions), gt


def build_template(gt):
    t = {}
    for g in gt:
        qn = f"Q{g['q_num']}"
        if g["type"] == "MC":
            t[qn] = {"type": "MC", "answer_position": "Masked"}
        elif g["type"] == "Matrix":
            t[qn] = {"type": "Scale", "answer_position": "Masked"}
        elif g["type"] == "TE":
            t[qn] = {"type": "TE", "answer_text": "Masked"}
        elif g["type"] == "Slider":
            t[qn] = {"type": "Slider", "answer_value": "Masked"}
    return t


def call_llm(client, persona_text, test_prompt, template):
    sys = (
        "You are simulating a specific person based on their survey responses below. "
        "Answer the new questions exactly as this person would, based on their personality, "
        "values, demographics, and behavioral patterns shown in their previous answers.\n\n"
        "=== THIS PERSON'S SURVEY RESPONSES ===\n\n" + persona_text
    )
    usr = (
        "Please answer the following NEW questions as if you were this person. "
        "Assume you only see the next question after you answer the previous question.\n\n"
        + test_prompt + "\n\n"
        "### Format Instructions:\n"
        "Respond ONLY with a valid JSON object. No explanation, no markdown.\n"
        "Fill in the Masked values in the following template:\n\n"
        + json.dumps(template, indent=2)
    )
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE,
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": usr}],
        max_tokens=4096
    )
    return resp.choices[0].message.content


def parse_response(raw):
    c = raw.strip()
    c = re.sub(r'^```json\s*', '', c)
    c = re.sub(r'^```\s*', '', c)
    c = re.sub(r'\s*```$', '', c)
    try:
        return json.loads(c)
    except json.JSONDecodeError as e:
        print(f"  [WARNING] JSON parse failed: {e}")
        return None


def score_person(preds, gt):
    details = []
    scores = []
    for g in gt:
        qn = f"Q{g['q_num']}"
        p = preds.get(qn, {})
        if g["type"] in ["MC", "Matrix"]:
            tv = g.get("answer_position")
            pv = p.get("answer_position")
            if tv is None or pv is None:
                continue
            try:
                tv, pv = int(tv), int(pv)
            except (ValueError, TypeError):
                continue
            nr = max(g.get("n_options", 5) - 1, 1)
            acc = 1 - abs(tv - pv) / nr
            scores.append(acc)
            details.append({"qid": g.get("qid", qn), "type": g["type"],
                            "true": tv, "predicted": pv, "accuracy": round(acc, 3)})
        elif g["type"] == "Slider":
            tv = g.get("answer_value")
            pv = p.get("answer_value")
            if tv is None or pv is None:
                continue
            try:
                tv, pv = float(tv), float(pv)
            except (ValueError, TypeError):
                continue
            acc = 1 - abs(tv - pv) / 100
            scores.append(acc)
            details.append({"qid": g.get("qid", qn), "type": g["type"],
                            "true": tv, "predicted": pv, "accuracy": round(acc, 3)})
    return {
        "per_person_accuracy": round(np.mean(scores), 4) if scores else 0,
        "n_scored": len(scores),
        "details": details
    }


def cross_person_correlation(results):
    ppl = results.get("predictions", {})
    if len(ppl) < 5:
        print(f"Need at least 5 people. Have {len(ppl)}.")
        return

    qdata = defaultdict(lambda: {"true": [], "pred": []})
    for pid, pd in ppl.items():
        for d in pd.get("details", []):
            qid = d.get("qid")
            tv = d.get("true")
            pv = d.get("predicted")
            if tv is not None and pv is not None:
                qdata[qid]["true"].append(float(tv))
                qdata[qid]["pred"].append(float(pv))

    corrs = []
    per_q = []
    for qid, d in sorted(qdata.items()):
        n = len(d["true"])
        if n < 5:
            continue
        ta = np.array(d["true"])
        pa = np.array(d["pred"])
        if np.std(ta) == 0 or np.std(pa) == 0:
            corrs.append(0.0)
            per_q.append({"qid": qid, "n": n, "r": 0.0, "note": "no variance"})
            continue
        r = np.corrcoef(ta, pa)[0, 1]
        if not np.isnan(r):
            corrs.append(r)
            per_q.append({"qid": qid, "n": n, "r": round(r, 4)})

    accs = [pd["per_person_accuracy"] for pd in ppl.values() if "per_person_accuracy" in pd]

    print("\n" + "=" * 60)
    print("CROSS-PERSON SCORING (Paper's Method)")
    print("=" * 60)
    print(f"People: {len(ppl)}")
    print(f"Questions scored: {len(corrs)}")
    print(f"Avg accuracy:       {np.mean(accs):.4f}  (paper: 0.748)")
    print(f"Avg correlation:    {np.mean(corrs):.4f}  (paper: 0.197)")
    print(f"Median correlation: {np.median(corrs):.4f}")
    print()
    per_q.sort(key=lambda x: x.get("r", 0), reverse=True)
    print("Top 5 questions:")
    for q in per_q[:5]:
        print(f"  {q['qid']}: r={q['r']:.3f} (n={q['n']})")
    print("Bottom 5 questions:")
    for q in per_q[-5:]:
        print(f"  {q['qid']}: r={q['r']:.3f} (n={q['n']})")
    print()
    print("Benchmarks:")
    print("  Paper GPT-4.1 temp=0:  acc=0.752, corr=0.232")
    print("  Paper GPT-4.1-mini:    acc=0.748, corr=0.197")
    print("  Human test-retest:     acc=0.817")
    print("  Random baseline:       acc=0.629")


def migrate_pilot():
    pilot_file = OUTPUTS_DIR / "pilot_3people_backup.json"
    if not pilot_file.exists():
        print("No pilot file found at outputs/pilot_3people_backup.json")
        return
    with open(pilot_file) as f:
        pilot = json.load(f)
    results = load_results()
    pid_map = ["pid_1000", "pid_1001", "pid_1002"]
    for i, person in enumerate(pilot.get("per_person", [])):
        pid = pid_map[i]
        if pid in results["predictions"]:
            print(f"  {pid} already exists, skipping")
            continue
        for d in person.get("details", []):
            if "qid" not in d:
                d["qid"] = d.get("question", "Q_unknown")
        results["predictions"][pid] = {
            "per_person_accuracy": person["avg_accuracy"],
            "n_scored": person["n_scored"],
            "details": person["details"]
        }
        print(f"  Migrated {pid}")
    save_results(results)
    print(f"Total people: {len(results['predictions'])}")


def run(n_people, start_pid=1):
    client = OpenAI()
    results = load_results()

    all_pids = []
    for pf in PERSONAS_DIR.glob("pid_*_mega_persona.json"):
        pid = pf.stem.replace("_mega_persona", "")
        af = ANSWER_BLOCKS_DIR / f"{pid}_wave4_Q_wave4_A.json"
        if af.exists():
            all_pids.append(pid)
    all_pids.sort(key=pid_num)
    all_pids = [p for p in all_pids if pid_num(p) >= start_pid]

    done = set(results.get("predictions", {}).keys())
    todo = [p for p in all_pids if p not in done]

    print(f"Available: {len(all_pids)} | Done: {len(done)} | Todo: {len(todo)}")
    print(f"Will process: {min(n_people, len(todo))}")
    print(f"Model: {MODEL} | Temp: {TEMPERATURE}")
    print("=" * 60)

    selected = todo[:n_people]
    for i, pid in enumerate(selected):
        print(f"\n[{i+1}/{len(selected)}] {pid}...")
        with open(PERSONAS_DIR / f"{pid}_mega_persona.json") as f:
            persona_data = json.load(f)
        persona_text = persona_to_text(persona_data)
        print(f"  Persona: ~{int(len(persona_text.split()) * 1.3)} tokens")

        with open(ANSWER_BLOCKS_DIR / f"{pid}_wave4_Q_wave4_A.json") as f:
            answer_data = json.load(f)
        test_prompt, gt = build_test(answer_data)
        print(f"  Questions: {len(gt)} items")

        template = build_template(gt)
        t0 = time.time()
        try:
            raw = call_llm(client, persona_text, test_prompt, template)
            print(f"  LLM: {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  [ERROR] {e}")
            continue

        preds = parse_response(raw)
        if not preds:
            continue

        result = score_person(preds, gt)
        print(f"  Accuracy: {result['per_person_accuracy']:.4f} | Items: {result['n_scored']}")

        results["predictions"][pid] = result
        save_results(results)
        print(f"  Saved ({len(results['predictions'])} total)")

    print("\n" + "=" * 60)
    if len(results["predictions"]) >= 5:
        cross_person_correlation(results)
    else:
        print(f"Have {len(results['predictions'])} people. Need 5+ for cross-person correlation.")


def main():
    p = argparse.ArgumentParser(description="BlackBox Baseline Replication v2")
    p.add_argument("--n_people", type=int, default=10)
    p.add_argument("--start_pid", type=int, default=1)
    p.add_argument("--score_only", action="store_true")
    p.add_argument("--migrate_pilot", action="store_true")
    a = p.parse_args()

    if a.migrate_pilot:
        migrate_pilot()
    elif a.score_only:
        results = load_results()
        cross_person_correlation(results)
    else:
        run(a.n_people, a.start_pid)


if __name__ == "__main__":
    main()