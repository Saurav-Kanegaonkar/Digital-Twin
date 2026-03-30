"""
Extract questions from all mega-studies into readable files for analysis.
Saves one file per study with just the questions (no answers, no templates).

Usage:
    python extract_mega_questions.py
"""

import json, os, re
from pathlib import Path

MEGA_STUDIES_DIR = Path("data/mega_studies")
OUTPUT_DIR = Path("outputs/mega_study_questions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STUDIES = [
    'accuracy_nudges', 'affective_priming', 'consumer_minimalism',
    'context_effects', 'default_eric', 'digital_certification',
    'hiring_algorithms', 'idea_evaluation', 'idea_generation',
    'infotainment', 'junk_fees', 'obedient_twins',
    'preference_redistribution', 'privacy', 'promiscuous_donors',
    'quantitative_intuition', 'recommendation_algorithms',
    'story_beliefs', 'targeting_fairness'
]

for study in STUDIES:
    hf_path = MEGA_STUDIES_DIR / study / f"{study}_hf.json"
    if not hf_path.exists():
        print(f"[SKIP] {study} — no data file")
        continue

    with open(hf_path) as f:
        data = json.load(f)

    # Get first person's survey text
    text = data[0]['survey_text']

    # Remove the JSON template at the end
    parts = text.split('### Format Instructions')
    questions_only = parts[0].strip()

    # Also count how many people took this study
    n_people = len(data)

    # Count question types by looking at "Question Type:" lines
    q_types = re.findall(r'Question Type: (.+)', questions_only)
    type_counts = {}
    for qt in q_types:
        qt = qt.strip()
        type_counts[qt] = type_counts.get(qt, 0) + 1

    # Build output
    output = f"STUDY: {study}\n"
    output += f"PEOPLE: {n_people}\n"
    output += f"QUESTION TYPES: {dict(type_counts)}\n"
    output += f"TOTAL QUESTIONS: {len(q_types)}\n"
    output += "=" * 60 + "\n\n"
    output += questions_only

    # Save
    out_path = OUTPUT_DIR / f"{study}_questions.txt"
    with open(out_path, 'w') as f:
        f.write(output)

    print(f"{study:30s} | {n_people:5d} people | {len(q_types):3d} questions | types: {type_counts}")

print(f"\nAll files saved to {OUTPUT_DIR}/")