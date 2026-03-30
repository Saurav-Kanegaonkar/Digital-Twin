"""
Generate narrative personas from summary scores using GPT-4.1-mini.
Single pass: converts structured scores into natural language with extreme scores
and behavioral quotes woven in naturally.

Usage:
    python generate_narrative_persona.py --n_people 1    # test with 1
    python generate_narrative_persona.py --n_people 200  # generate for all
"""

import json, argparse, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(".")
SUMMARY_DIR = BASE_DIR / "data" / "personas_summary_text"
NARRATIVE_DIR = BASE_DIR / "data" / "personas_narrative"
NARRATIVE_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "gpt-4.1-mini"

CONVERSION_PROMPT = """Convert this personality profile into a single flowing narrative of 250-300 tokens.

RULES:
1. Write as natural paragraphs — no bullet points, no labels, no separate sections.
2. DEMOGRAPHICS FIRST: age, gender, race, location, education, employment, income, marital status — weave into opening sentences.
3. Include political identity and religious views briefly.
4. For Big Five: mention ONLY traits above 85th or below 15th percentile with the percentile number. Translate into plain language alongside the score.
5. For ANY other score at or above 90th or at or below 10th percentile, mention it with the percentile number naturally in the text.
6. Include dictator game AND trust game quotes VERBATIM — highest priority signal. For trust game, keep the 3 most self-revealing thoughts only.
7. Include maximization score, risk aversion, and discount rate if they are extreme (above 90th or below 10th).
8. Include ONE phrase from "aspire to be" if it reveals something unexpected.
9. SKIP all scores between 15th and 85th percentile — they are noise.
10. Every word must carry information. No hedging words like "somewhat" or "tends to."

Here is the profile:

{summary}"""


def generate_narrative(client, summary_text):
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[
            {"role": "user", "content": CONVERSION_PROMPT.format(summary=summary_text)}
        ],
        max_tokens=400
    )
    narrative = resp.choices[0].message.content
    
    # Hard truncate to ~300 tokens (230 words)
    words = narrative.split()
    if len(words) > 230:
        # Find the last sentence boundary within 230 words
        truncated = ' '.join(words[:230])
        # Cut at last period
        last_period = truncated.rfind('.')
        if last_period > len(truncated) * 0.7:  # Only if period is in last 30%
            narrative = truncated[:last_period + 1]
        else:
            narrative = truncated + '.'
    
    return narrative


def main():
    parser = argparse.ArgumentParser(description="Generate narrative personas")
    parser.add_argument("--n_people", type=int, default=1)
    parser.add_argument("--start_pid", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Regenerate even if exists")
    args = parser.parse_args()

    client = OpenAI()

    summary_files = sorted(SUMMARY_DIR.glob("pid_*_mega_persona.txt"))
    print(f"Found {len(summary_files)} summary files")
    print(f"Will process: {args.n_people}")
    print(f"Output dir: {NARRATIVE_DIR}")
    print()

    processed = 0
    for sf in summary_files:
        if processed >= args.n_people:
            break

        pid = sf.stem.replace("_mega_persona", "")
        pid_num = int(pid.replace("pid_", ""))
        if pid_num < args.start_pid:
            continue

        out_path = NARRATIVE_DIR / f"{pid}_narrative.txt"
        if out_path.exists() and not args.force:
            print(f"[SKIP] {pid} — already exists")
            processed += 1
            continue

        summary_text = sf.read_text().strip()
        summary_tokens = int(len(summary_text.split()) * 1.3)

        print(f"[{processed+1}/{args.n_people}] {pid}...", flush=True)
        print(f"  Summary: {summary_tokens} tokens", flush=True)

        t0 = time.time()
        try:
            narrative = generate_narrative(client, summary_text)
            elapsed = time.time() - t0
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        narrative_tokens = int(len(narrative.split()) * 1.3)

        out_path.write_text(narrative)
        print(f"  Narrative: {narrative_tokens} tokens ({elapsed:.1f}s)")
        print(f"  Compression: {summary_tokens} → {narrative_tokens} ({(1-narrative_tokens/summary_tokens)*100:.0f}% reduction)")

        if processed == 0:
            print(f"\n  === FULL NARRATIVE ===")
            print(f"  {narrative}")
            print(f"  === END ===\n")

        processed += 1

    print(f"\nDone. Generated {processed} narratives.")


if __name__ == "__main__":
    main()