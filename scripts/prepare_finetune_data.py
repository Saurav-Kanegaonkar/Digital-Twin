#!/usr/bin/env python3
"""
Prepare QLoRA fine-tuning data from persona JSONs + summaries/narratives.
=====================================================================
Converts persona Q&A pairs into ChatML-formatted JSONL for
supervised fine-tuning of Llama 3.1 8B.

Each training example is a single question with the persona text
as context, teaching the model to use persona information for predictions.

Usage:
    python scripts/prepare_finetune_data.py --use_narrative --max_personas 50
    python scripts/prepare_finetune_data.py --val_ratio 0.1 --seed 42
    python scripts/prepare_finetune_data.py --max_personas 50  # uses summary by default
"""

import json
import argparse
import random
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
PERSONAS_JSON_DIR = BASE_DIR / "data" / "personas_json"
PERSONAS_SUMMARY_DIR = BASE_DIR / "data" / "personas_summary_text"
PERSONAS_NARRATIVE_DIR = BASE_DIR / "data" / "personas_narrative"
PERSONAS_EXTENDED_NARRATIVE_DIR = BASE_DIR / "data" / "personas_extended_narrative"
OUTPUT_DIR = BASE_DIR / "output" / "finetune_data"

SYSTEM_PROMPT_TEMPLATE = (
    "You are an AI assistant tasked with simulating a specific real person. "
    "Below is their complete profile — a summary of their personality, values, "
    "cognitive style, risk preferences, and consumer behavior.\n\n"
    "When answering new questions, you must:\n"
    "- Respond EXACTLY as this specific person would, not as an average person\n"
    "- Stay consistent with their demonstrated patterns, biases, and tendencies\n"
    "- Do NOT default to the most 'reasonable' or 'normative' answer\n"
    "- Output ONLY valid JSON in the exact format specified\n\n"
    "=== THIS PERSON'S PROFILE ===\n\n{persona}"
)


def load_persona_summary(pid_num):
    """Load the persona summary text for a given PID number."""
    path = PERSONAS_SUMMARY_DIR / f"pid_{pid_num}_mega_persona.txt"
    if not path.exists():
        return None
    return path.read_text().strip()


def load_persona_narrative(pid_num):
    """Load the narrative persona text for a given PID number."""
    path = PERSONAS_NARRATIVE_DIR / f"pid_{pid_num}_narrative.txt"
    if not path.exists():
        return None
    return path.read_text().strip()


def load_persona_extended_narrative(pid_num):
    """Load the extended narrative persona text for a given PID number."""
    path = PERSONAS_EXTENDED_NARRATIVE_DIR / f"pid_{pid_num}_extended_narrative.txt"
    if not path.exists():
        return None
    return path.read_text().strip()


def truncate_to_tokens(text, max_tokens):
    """Truncate text to approximately max_tokens. Uses word-level approximation (1 word ≈ 1.3 tokens)."""
    if max_tokens is None:
        return text
    max_words = int(max_tokens / 1.3)
    words = text.split()
    if len(words) <= max_words:
        return text
    truncated = ' '.join(words[:max_words])
    # Cut at last sentence boundary
    last_period = truncated.rfind('.')
    if last_period > len(truncated) * 0.7:
        return truncated[:last_period + 1]
    return truncated + '.'


def load_persona_json(pid_num):
    """Load the persona Q&A JSON for a given PID number."""
    path = PERSONAS_JSON_DIR / f"pid_{pid_num}_mega_persona.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def format_mc_question(q):
    """Format a single MC question into survey-style text and expected response."""
    qid = q.get("QuestionID", "Q?")
    text = q.get("QuestionText", "")
    options = q.get("Options", [])
    answers = q.get("Answers", {})

    pos = answers.get("SelectedByPosition")
    sel_text = answers.get("SelectedText", "")
    if pos is None:
        return None, None

    # Build question text (matches mega-study survey format)
    question_str = f"{qid}:\n{text}\nQuestion Type: Single Choice\nOptions:\n"
    for i, opt in enumerate(options, 1):
        question_str += f"  {i} - {opt}\n"
    question_str += "Answer: [Masked]"

    # Build expected response JSON (single-question format)
    response = {
        qid: {
            "Question Type": "MC",
            "Answers": {
                "SelectedByPosition": pos,
                "SelectedText": sel_text
            }
        }
    }

    return question_str, response


def format_matrix_subquestion(q, row_idx):
    """Format a single Matrix sub-question (one row) into survey-style text and response."""
    qid = q.get("QuestionID", "Q?")
    text = q.get("QuestionText", "")
    rows = q.get("Rows", [])
    cols = q.get("Columns", [])
    answers = q.get("Answers", {})

    positions = answers.get("SelectedByPosition", [])
    if not isinstance(positions, list) or row_idx >= len(positions):
        return None, None

    pos = positions[row_idx]
    if pos is None:
        return None, None

    row_text = rows[row_idx] if row_idx < len(rows) else f"Item {row_idx + 1}"

    # Get the selected column text
    sel_text = cols[pos - 1] if (isinstance(pos, int) and 0 < pos <= len(cols)) else ""

    # Build question text
    question_str = f"{qid} (sub-item {row_idx}):\n"
    question_str += f"{text}\n"
    question_str += f"Sub-item: {row_text}\n"
    question_str += "Question Type: Matrix (single row)\nOptions:\n"
    for i, col in enumerate(cols, 1):
        question_str += f"  {i} - {col}\n"
    question_str += "Answer: [Masked]"

    sub_id = f"{qid}_sub{row_idx}"
    response = {
        sub_id: {
            "Question Type": "Matrix",
            "Answers": {
                "SelectedByPosition": pos,
                "SelectedText": sel_text
            }
        }
    }

    return question_str, response


def extract_training_examples(persona_data):
    """Extract all (question_text, response_json) pairs from a persona JSON."""
    examples = []

    for block in persona_data:
        if not isinstance(block, dict):
            continue
        for q in block.get("Questions", []):
            qtype = q.get("QuestionType", "")
            is_desc = q.get("is_descriptive", False)
            answers = q.get("Answers", {})

            # Skip descriptive, DB, and TE questions
            if is_desc or qtype in ("DB", "TE") or not answers:
                continue

            if qtype == "MC":
                question_str, response = format_mc_question(q)
                if question_str and response:
                    examples.append((question_str, response))

            elif qtype == "Matrix":
                rows = q.get("Rows", [])
                positions = answers.get("SelectedByPosition", [])
                n_rows = len(positions) if isinstance(positions, list) else 0
                for row_idx in range(n_rows):
                    question_str, response = format_matrix_subquestion(q, row_idx)
                    if question_str and response:
                        examples.append((question_str, response))

    return examples


def build_conversation(persona_summary, question_text, response_json):
    """Build a ChatML-style conversation dict for SFT training."""
    system = SYSTEM_PROMPT_TEMPLATE.format(persona=persona_summary)
    user_msg = (
        "Answer the following question as this person would. "
        "Output ONLY the JSON response, nothing else.\n\n"
        f"{question_text}"
    )
    assistant_msg = json.dumps(response_json, ensure_ascii=False)

    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg}
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare QLoRA fine-tuning data")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="Fraction of questions per persona for validation (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for train/val split (default: 42)")
    parser.add_argument("--max_personas", type=int, default=None,
                        help="Max personas to process (for testing)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: output/finetune_data/)")
    parser.add_argument("--use_narrative", action="store_true",
                        help="Use narrative personas (~300 tokens) instead of summaries (~2600 tokens)")
    parser.add_argument("--use_extended_narrative", action="store_true",
                        help="Use extended narrative personas (~900 tokens) instead of summaries")
    parser.add_argument("--max_narrative_tokens", type=int, default=None,
                        help="Truncate narrative to this many tokens (e.g., 900)")
    parser.add_argument("--pids", type=str, default=None,
                        help="Comma-separated list of specific PIDs to use (e.g., pid_1,pid_2,pid_3)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)

    # Discover persona files — either specific PIDs or sorted glob
    if args.pids:
        target_pids = args.pids.split(",")
        json_files = []
        for pid in target_pids:
            path = PERSONAS_JSON_DIR / f"{pid}_mega_persona.json"
            if path.exists():
                json_files.append(path)
            else:
                print(f"[WARNING] No JSON found for {pid}")
        print(f"Using {len(json_files)} specified PIDs")
    else:
        json_files = sorted(PERSONAS_JSON_DIR.glob("pid_*_mega_persona.json"))
        if args.max_personas:
            json_files = json_files[:args.max_personas]

    if args.use_extended_narrative:
        persona_label = 'extended narrative (~900 tokens)'
    elif args.use_narrative:
        persona_label = 'narrative (~300 tokens)'
    else:
        persona_label = 'summary (~2600 tokens)'

    print(f"Found {len(json_files)} persona JSONs")
    print(f"Val ratio: {args.val_ratio}")
    print(f"Persona type: {persona_label}")
    if args.max_narrative_tokens:
        print(f"Token truncation: {args.max_narrative_tokens} tokens")
    print(f"Output: {output_dir}")
    print()

    train_examples = []
    val_examples = []
    stats = Counter()
    skipped_no_summary = 0

    for i, json_path in enumerate(json_files):
        # Extract PID number from filename
        pid_str = json_path.stem.replace("_mega_persona", "")
        pid_num = pid_str.replace("pid_", "")

        # Load persona (extended narrative, narrative, or summary)
        if args.use_extended_narrative:
            summary = load_persona_extended_narrative(pid_num)
            if summary and args.max_narrative_tokens:
                summary = truncate_to_tokens(summary, args.max_narrative_tokens)
        elif args.use_narrative:
            summary = load_persona_narrative(pid_num)
        else:
            summary = load_persona_summary(pid_num)
        if not summary:
            skipped_no_summary += 1
            continue

        # Load persona Q&A data
        persona_data = load_persona_json(pid_num)
        if not persona_data:
            continue

        # Extract all training examples
        examples = extract_training_examples(persona_data)
        stats["total_examples"] += len(examples)
        stats["personas_processed"] += 1

        if not examples:
            continue

        # Split into train/val (by question, within this persona)
        indices = list(range(len(examples)))
        random.shuffle(indices)
        n_val = max(1, int(len(indices) * args.val_ratio))
        val_indices = set(indices[:n_val])

        for idx, (question_text, response_json) in enumerate(examples):
            conv = build_conversation(summary, question_text, response_json)
            if idx in val_indices:
                val_examples.append(conv)
            else:
                train_examples.append(conv)

        if (i + 1) % 200 == 0:
            print(f"  Processed {i+1}/{len(json_files)} personas "
                  f"({len(train_examples)} train, {len(val_examples)} val)")

    # Shuffle both sets
    random.shuffle(train_examples)
    random.shuffle(val_examples)

    # Write JSONL files
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    with open(train_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(val_path, "w") as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Print summary
    print()
    print("=" * 60)
    print("DATA PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Personas processed:  {stats['personas_processed']}")
    print(f"Skipped (no summary): {skipped_no_summary}")
    print(f"Total Q&A examples:  {stats['total_examples']}")
    print(f"Train examples:      {len(train_examples)}")
    print(f"Val examples:        {len(val_examples)}")
    print(f"Train file:          {train_path} ({train_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Val file:            {val_path} ({val_path.stat().st_size / 1e6:.1f} MB)")

    # Validate a few examples
    print()
    print("Sample training example:")
    sample = train_examples[0]
    print(f"  System: ...{sample['messages'][0]['content'][-100:]}...")
    print(f"  User: {sample['messages'][1]['content'][:150]}...")
    print(f"  Assistant: {sample['messages'][2]['content'][:200]}")


if __name__ == "__main__":
    main()