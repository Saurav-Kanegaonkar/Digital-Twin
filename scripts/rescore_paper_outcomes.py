"""
Re-score all models using the paper's exact outcome definitions.
Compares our results apples-to-apples with the researchers' published correlations.

Usage:
    python rescore_paper_outcomes.py
    python rescore_paper_outcomes.py --study preference_redistribution
    python rescore_paper_outcomes.py --study all
"""

import json, argparse
import numpy as np
from pathlib import Path

OUTPUTS_DIR = Path("outputs")

# ============================================================
# Paper outcome definitions
# ============================================================

PREFERENCE_REDISTRIBUTION = {
    "outcomes": {
        "Redistribution_1": "Q20",
        "Redistribution_2": "Q21",
        "Trust": "Q13",
        "Fairness": "Q23",
        "Work_vs_Luck": "Q22",
        "Father_education": "Q24",
    },
    "paper_corr": {
        "Redistribution_1": 0.621,
        "Redistribution_2": 0.614,
        "Trust": 0.296,
        "Fairness": 0.298,
        "Work_vs_Luck": 0.346,
        "Father_education": 0.126,
    },
    "aggregation": "single",  # 1:1 mapping
}

HIRING_ALGORITHMS = {
    "outcomes": {
        "Q6": "Q6", "Q8": "Q8", "Q9": "Q9", "Q10": "Q10",
        "Q13": "Q13", "Q14": "Q14", "Q15": "Q15", "Q16": "Q16",
        "job1_item1": "Q19_sub0", "job1_item2": "Q19_sub1",
        "job1_item3": "Q19_sub2", "job1_item4": "Q19_sub3",
        "job1_item5": "Q19_sub4", "job1_item6": "Q19_sub5",
        "job1_item7": "Q19_sub6", "job1_item8": "Q19_sub7",
        "job2_item1": "Q20_sub0", "job2_item2": "Q20_sub1",
        "job2_item3": "Q20_sub2", "job2_item4": "Q20_sub3",
        "job2_item5": "Q20_sub4", "job2_item6": "Q20_sub5",
        "job2_item7": "Q20_sub6", "job2_item8": "Q20_sub7",
        "job3_item1": "Q21_sub0", "job3_item2": "Q21_sub1",
        "job3_item3": "Q21_sub2", "job3_item4": "Q21_sub3",
        "job3_item5": "Q21_sub4", "job3_item6": "Q21_sub5",
        "job3_item7": "Q21_sub6", "job3_item8": "Q21_sub7",
        "job4_item1": "Q22_sub0", "job4_item2": "Q22_sub1",
        "job4_item3": "Q22_sub2", "job4_item4": "Q22_sub3",
        "job4_item5": "Q22_sub4", "job4_item6": "Q22_sub5",
        "job4_item7": "Q22_sub6", "job4_item8": "Q22_sub7",
    },
    "paper_corr": {
        "Q6": 0.688, "Q8": 0.572, "Q9": 0.11, "Q10": 0.27,
        "Q13": 0.15, "Q14": 0.12, "Q15": 0.29, "Q16": 0.37,
        "job1_item1": 0.12, "job1_item2": 0.08, "job1_item3": 0.15,
        "job1_item4": 0.13, "job1_item5": 0.21, "job1_item6": 0.15,
        "job1_item7": 0.13, "job1_item8": 0.03,
        "job2_item1": 0.12, "job2_item2": 0.06, "job2_item3": 0.15,
        "job2_item4": 0.13, "job2_item5": 0.19, "job2_item6": 0.15,
        "job2_item7": 0.10, "job2_item8": 0.06,
        "job3_item1": 0.18, "job3_item2": 0.10, "job3_item3": 0.17,
        "job3_item4": 0.16, "job3_item5": 0.22, "job3_item6": 0.17,
        "job3_item7": 0.13, "job3_item8": 0.10,
        "job4_item1": 0.15, "job4_item2": 0.04, "job4_item3": 0.18,
        "job4_item4": 0.16, "job4_item5": 0.23, "job4_item6": 0.18,
        "job4_item7": 0.12, "job4_item8": 0.08,
    },
    "aggregation": "single",
}

PROMISCUOUS_DONORS = {
    "outcomes": {
        "rating_1": "Q4_sub0", "rating_2": "Q5_sub0",
        "rating_3": "Q6_sub0", "rating_4": "Q7_sub0",
        "rating_5": "Q8_sub0", "rating_6": "Q9_sub0",
        "rating_7": "Q10_sub0", "rating_8": "Q11_sub0",
        "rating_9": "Q12_sub0", "rating_10": "Q13_sub0",
    },
    "paper_corr": {
        "rating_1": 0.417, "rating_2": 0.459, "rating_3": 0.402,
        "rating_4": 0.379, "rating_5": 0.329, "rating_6": 0.390,
        "rating_7": 0.377, "rating_8": 0.329, "rating_9": 0.344,
        "rating_10": 0.300,
    },
    "aggregation": "single",
}

JUNK_FEES = {
    "outcomes": {
        "percent_correct": {
            "type": "sum_correct",
            "qkeys": ["Q1", "Q10", "Q19", "Q28", "Q37", "Q46", "Q55"],
        },
        "fairness_average": {
            "type": "mean",
            "qkeys": ["Q9", "Q18", "Q27", "Q36", "Q45", "Q54", "Q63"],
        },
        "reg_support": {
            "type": "mean",
            "qkeys": ["Q59", "Q60"],
        },
    },
    "paper_corr": {
        "percent_correct": -0.012,
        "fairness_average": 0.287,
        "reg_support": 0.479,
    },
    "aggregation": "composite",
}

STUDY_CONFIGS = {
    "preference_redistribution": PREFERENCE_REDISTRIBUTION,
    "hiring_algorithms": HIRING_ALGORITHMS,
    "promiscuous_donors": PROMISCUOUS_DONORS,
    "junk_fees": JUNK_FEES,
}

# ============================================================
# Model result files
# ============================================================

MODEL_FILES = {
    "GPT-4.1-mini": "mega_{study}_predictions.json",
    "Llama summary": "mega_{study}_llama_summary_predictions.json",
    "Llama finetuned": "mega_{study}_llama_finetuned_predictions.json",
    "Qwen summary": "mega_{study}_qwen_summary_predictions.json",
    "Qwen finetuned": "mega_{study}_qwen_finetuned_predictions.json",
    "Qwen compressed": "mega_{study}_qwen_compressed_predictions.json",
    "Nemotron Ultra": "mega_{study}_nemotron_ultra_predictions.json",
    "Nemotron Ultra (full JSON)": "mega_{study}_nemotron_ultra_full_json_predictions.json",
    "Nemotron Ultra (enriched)": "mega_{study}_nemotron_ultra_enriched_predictions.json"
}


def get_person_details(data):
    """Extract per-person detail dicts from predictions file."""
    return data.get("predictions", {})


def compute_correlation(trues, preds):
    """Compute Pearson r, handling edge cases."""
    if len(trues) < 5:
        return None
    ta = np.array(trues, dtype=float)
    pa = np.array(preds, dtype=float)
    if np.std(ta) == 0 or np.std(pa) == 0:
        return 0.0
    r = np.corrcoef(ta, pa)[0, 1]
    return r if not np.isnan(r) else None


def score_single_outcomes(data, outcomes_map):
    """Score studies where each outcome = single question (1:1 mapping)."""
    ppl = get_person_details(data)
    results = {}
    for outcome_name, qkey in outcomes_map.items():
        trues = []
        preds = []
        for pid, pd in ppl.items():
            for d in pd.get("details", []):
                if d["pred_key"] == qkey:
                    trues.append(float(d["true"]))
                    preds.append(float(d["predicted"]))
        r = compute_correlation(trues, preds)
        results[outcome_name] = r
    return results


def score_junk_fees(data, outcomes_config):
    """Score junk_fees with composite aggregation."""
    ppl = get_person_details(data)
    results = {}

    for outcome_name, config in outcomes_config.items():
        qkeys = config["qkeys"]
        agg_type = config["type"]

        # Collect per-person aggregated values
        trues_agg = []
        preds_agg = []

        for pid, pd in ppl.items():
            # Build lookup: pred_key -> {true, predicted}
            lookup = {}
            for d in pd.get("details", []):
                lookup[d["pred_key"]] = d

            person_trues = []
            person_preds = []
            for qk in qkeys:
                if qk in lookup:
                    person_trues.append(float(lookup[qk]["true"]))
                    person_preds.append(float(lookup[qk]["predicted"]))

            if len(person_trues) < 2:
                continue

            if agg_type == "sum_correct":
                # percent_correct: answer == 1 means correct
                true_score = sum(1 for v in person_trues if v == 1) / len(person_trues) * 100
                pred_score = sum(1 for v in person_preds if v == 1) / len(person_preds) * 100
            elif agg_type == "mean":
                true_score = np.mean(person_trues)
                pred_score = np.mean(person_preds)
            else:
                continue

            trues_agg.append(true_score)
            preds_agg.append(pred_score)

        r = compute_correlation(trues_agg, preds_agg)
        results[outcome_name] = r

    return results


def score_study(study_name, data):
    """Score a study using paper's outcome definitions."""
    config = STUDY_CONFIGS[study_name]
    if config["aggregation"] == "single":
        return score_single_outcomes(data, config["outcomes"])
    elif config["aggregation"] == "composite":
        return score_junk_fees(data, config["outcomes"])
    return {}


def print_study_results(study_name):
    """Print comparison table for a study."""
    config = STUDY_CONFIGS[study_name]
    paper_corr = config["paper_corr"]
    outcome_names = list(paper_corr.keys())

    # Load all available model results
    available_models = {}
    for model_name, file_template in MODEL_FILES.items():
        fpath = OUTPUTS_DIR / file_template.format(study=study_name)
        if fpath.exists():
            with open(fpath) as f:
                data = json.load(f)
            n_people = len(data.get("predictions", {}))
            if n_people >= 5:
                results = score_study(study_name, data)
                available_models[model_name] = {"results": results, "n": n_people}

    if not available_models:
        print(f"  No model results found for {study_name}")
        return

    # Print header
    print(f"\n{'=' * 80}")
    print(f"  {study_name.upper()} — Paper's Outcome Definitions")
    print(f"{'=' * 80}")

    col_width = 14
    header = f"{'Outcome':<20s} {'Paper':>{col_width}s}"
    for model_name in available_models:
        n = available_models[model_name]["n"]
        label = f"{model_name} (n={n})"
        header += f" {label:>{col_width}s}"
    print(header)
    print("-" * (20 + col_width + len(available_models) * (col_width + 1)))

    # Print per-outcome rows
    model_corrs = {m: [] for m in available_models}
    for outcome in outcome_names:
        row = f"{outcome:<20s} {paper_corr[outcome]:>{col_width}.3f}"
        for model_name, mdata in available_models.items():
            r = mdata["results"].get(outcome)
            if r is not None:
                row += f" {r:>{col_width}.3f}"
                model_corrs[model_name].append(r)
            else:
                row += f" {'N/A':>{col_width}s}"
        print(row)

    # Print averages
    print("-" * (20 + col_width + len(available_models) * (col_width + 1)))
    avg_row = f"{'AVERAGE':<20s} {np.mean(list(paper_corr.values())):>{col_width}.3f}"
    for model_name in available_models:
        corrs = model_corrs[model_name]
        if corrs:
            avg_row += f" {np.mean(corrs):>{col_width}.3f}"
        else:
            avg_row += f" {'N/A':>{col_width}s}"
    print(avg_row)
    print()


def print_summary():
    """Print overall summary across all studies."""
    print(f"\n{'=' * 80}")
    print(f"  OVERALL SUMMARY — All Studies Combined")
    print(f"{'=' * 80}")

    all_model_corrs = {}
    all_paper_corrs = []

    for study_name, config in STUDY_CONFIGS.items():
        paper_corr = config["paper_corr"]
        all_paper_corrs.extend(paper_corr.values())

        for model_name, file_template in MODEL_FILES.items():
            fpath = OUTPUTS_DIR / file_template.format(study=study_name)
            if fpath.exists():
                with open(fpath) as f:
                    data = json.load(f)
                if len(data.get("predictions", {})) >= 5:
                    results = score_study(study_name, data)
                    if model_name not in all_model_corrs:
                        all_model_corrs[model_name] = {}
                    all_model_corrs[model_name][study_name] = [
                        r for r in results.values() if r is not None
                    ]

    # Print per-study averages
    col_width = 16
    header = f"{'Study':<28s} {'Paper':>{col_width}s}"
    for model_name in all_model_corrs:
        header += f" {model_name:>{col_width}s}"
    print(header)
    print("-" * (28 + col_width + len(all_model_corrs) * (col_width + 1)))

    grand_paper = []
    grand_model = {m: [] for m in all_model_corrs}

    for study_name, config in STUDY_CONFIGS.items():
        paper_avg = np.mean(list(config["paper_corr"].values()))
        grand_paper.append(paper_avg)
        row = f"{study_name:<28s} {paper_avg:>{col_width}.3f}"
        for model_name in all_model_corrs:
            corrs = all_model_corrs[model_name].get(study_name, [])
            if corrs:
                avg = np.mean(corrs)
                grand_model[model_name].append(avg)
                row += f" {avg:>{col_width}.3f}"
            else:
                row += f" {'—':>{col_width}s}"
        print(row)

    print("-" * (28 + col_width + len(all_model_corrs) * (col_width + 1)))
    grand_row = f"{'GRAND AVERAGE':<28s} {np.mean(grand_paper):>{col_width}.3f}"
    for model_name in all_model_corrs:
        corrs = grand_model[model_name]
        if corrs:
            grand_row += f" {np.mean(corrs):>{col_width}.3f}"
        else:
            grand_row += f" {'—':>{col_width}s}"
    print(grand_row)
    print()


def main():
    p = argparse.ArgumentParser(description="Re-score using paper's outcome definitions")
    p.add_argument("--study", type=str, default="all",
                   help="Study name or 'all'")
    a = p.parse_args()

    if a.study == "all":
        for study_name in STUDY_CONFIGS:
            print_study_results(study_name)
        print_summary()
    else:
        print_study_results(a.study)


if __name__ == "__main__":
    main()