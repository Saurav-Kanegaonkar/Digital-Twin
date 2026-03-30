# Digital Twin Prediction

Can an LLM predict how a real person would answer survey questions they've never seen — based only on their personality profile?

This repo documents my experiments on the [Twin-2K-500 dataset](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) from Toubia et al. (2025), Columbia Business School. The dataset contains psychological profiles of 2,058 real US participants across 500+ questions and 19 follow-up mega-studies.

I explored three approaches: zero-shot prompting across multiple LLMs, persona format optimization, and QLoRA fine-tuning. Total research cost: ~$19.

**Paper:** [Digital Twins of Human Decision-Makers](https://arxiv.org/pdf/2509.19088v3) — Peng, Gui, Toubia et al., Columbia University

---

## Setup

### 1. Clone this repo
```bash
git clone https://github.com/YOUR_USERNAME/digital-twin-prediction.git
cd digital-twin-prediction
```

### 2. Run the setup script
The setup script copies relevant scripts and configs from your local hackathon project and downloads the dataset from HuggingFace.

```bash
chmod +x setup.sh
./setup.sh
```

**Note:** The setup script expects your original project at `/Users/sauravkanegaonkar/Desktop/Hackathon/Blackbox Hackathon/`. If your path differs, update `SOURCE_DIR` in `setup.sh`.

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set API keys
```bash
export OPENAI_API_KEY="your-key"        # For GPT-4.1-mini
export NVIDIA_API_KEY="your-key"        # For Nemotron Ultra (free via NIM)
```

For Llama/Qwen inference, you'll need a [Vast.ai](https://vast.ai) instance with vLLM. Update `VLLM_BASE_URL` in the relevant scripts.

---

## Results

### Zero-Shot Baseline Comparison (preference_redistribution, 50 people)

| Model | Persona Format | Correlation (r) |
|-------|---------------|-----------------|
| Paper (GPT-4.1) | Full (~22K tokens) | 0.383 |
| Nemotron Ultra 253B | Summary (~2.6K tokens) | 0.341 |
| Llama 3.1 8B | Summary (~2.6K tokens) | 0.340 |
| GPT-4.1-mini | Full (~22K tokens) | 0.319 |
| Qwen 2.5 7B | Summary (~2.6K tokens) | 0.201 |

### Cross-Study Average (3 studies, paper's outcome definitions)

| Model | pref_redistribution | hiring_algorithms | promiscuous_donors | Average |
|-------|--------------------:|------------------:|-------------------:|--------:|
| Paper (GPT-4.1) | 0.383 | 0.173 | 0.373 | **0.310** |
| GPT-4.1-mini | 0.319 | 0.054 | 0.185 | **0.186** |
| Llama 3.1 8B | 0.340 | 0.136 | 0.010 | **0.162** |
| Qwen 2.5 7B | 0.201 | -0.048 | 0.018 | **0.057** |

### Fine-Tuned vs Zero-Shot (preference_redistribution, 50 people)

| Model | Type | Correlation (r) |
|-------|------|-----------------|
| Llama 3.1 8B | zero-shot, summary | 0.340 |
| Llama 3.1 8B | fine-tuned, narrative | 0.052 |
| Qwen 2.5 7B | zero-shot, summary | 0.201 |
| Qwen 2.5 7B | fine-tuned, narrative | 0.059 |

Fine-tuning destroyed the signal. See [Key Findings](#key-findings) for why.

---

## Approaches

### 1. Zero-Shot Prompting

Tested four models with identity-framing prompts ("You ARE this person") on multiple mega-studies. Each model receives a persona profile and predicts survey responses in structured JSON format.

**Scripts:**
- `scripts/mega_study_baseline.py` — GPT-4.1-mini with full persona (~22K tokens)
- `scripts/mega_study_llama_summary.py` — Llama 3.1 8B with summary persona via Vast.ai vLLM
- `scripts/mega_study_qwen_summary.py` — Qwen 2.5 7B with summary persona via Vast.ai vLLM

### 2. Persona Format Optimization

Discovered that persona format matters more than model size for smaller models.

Llama 3.1 8B with summary persona (2,614 tokens) achieved r=0.251, while the same model with full persona (22,000 tokens) scored r=0.068. The model drowns in too much context. This isn't a limitation — it's a finding about how smaller LLMs process personality information.

We also generated compressed narrative personas (~300 tokens) using GPT-4.1-mini, keeping only extreme personality traits (above 85th or below 15th percentile) and verbatim trust game quotes.

**Scripts:**
- `scripts/generate_narrative_persona.py` — Generates narrative personas from summary text

### 3. QLoRA Fine-Tuning

Fine-tuned both Llama 3.1 8B and Qwen 2.5 7B with QLoRA on an A100 40GB (Vast.ai).

**Training setup:**
- 50 personas, ~20,600 training examples
- Narrative personas (~300 tokens) at max_seq_length=640
- QLoRA config: r=16, alpha=32, dropout=0.05, all linear layers, 4-bit NF4
- Llama: 3 hrs, train loss 0.077 | Qwen: 2.5 hrs, train loss 0.087

**First attempt failed:** Summary personas (~2,614 tokens) exceeded max_seq_length=512. Training examples were truncated before the JSON answer, so the model never learned the output format. Fixed by switching to narrative personas at seq_length=640.

**Second attempt trained successfully but underperformed zero-shot baselines.** See Key Findings below.

**Scripts:**
- `scripts/prepare_finetune_data.py` — Converts personas + questions into ChatML JSONL
- `scripts/finetune_llama.py` — QLoRA training with peft/trl/bitsandbytes
- `scripts/inference_finetuned_v2.py` — Inference with base model + QLoRA adapter

### Utilities

Scripts used across multiple approaches:

- `scripts/rescore_paper_outcomes.py` — Re-scores predictions from any approach using the paper's exact outcome definitions (single questions, averages, or composite scores per study). Use this for apples-to-apples comparison against the paper's reported correlations.

---

## Key Findings

### 1. Smaller models benefit from shorter personas
Llama 3.1 8B with a 2,600-token summary outperformed the same model with a 22,000-token full persona (r=0.251 vs r=0.068). More context isn't always better — smaller models lose the signal in noise.

### 2. Llama 3.1 8B competes with GPT-4.1-mini
Despite being much smaller, Llama matched or beat GPT-4.1-mini on 2 of 3 sub-studies (preference_redistribution: 0.340 vs 0.319, hiring_algorithms: 0.136 vs 0.054). GPT-4.1-mini won on promiscuous_donors (0.185 vs 0.010) due to Llama's scale-mapping failure.

### 3. Fine-tuning learned formatting, not prediction
Both fine-tuned models scored near zero (Llama r=0.052, Qwen r=0.059) despite zero-shot baselines of 0.340 and 0.201. In-sample predictions (people seen during training) scored even worse (r=0.025), confirming the model learned to produce valid JSON but not to map personas to answers. The likely cause: narrative personas (300 tokens) lost too much signal compared to the summaries (2,600 tokens) that zero-shot models used.

### 4. Non-standard scales break open-source models
Promiscuous_donors uses labels 1,4,5,6,7,8,9 mapped to positions 1-7. Llama outputs label values instead of position values, resulting in near-zero correlation (r=0.010). Remapping barely helped (r=0.016).

### 5. Qwen 2.5 7B is not competitive
Qwen predicted the same answer for nearly every person on many questions, collapsing individual variation. This is a distinct failure mode from Llama's scale issues — Qwen fails to differentiate between personas entirely.

### 6. All models fall well below the paper
The paper's GPT-4.1 achieved r=0.310 averaged across studies. Our best (GPT-4.1-mini at r=0.186) is 40% lower. The gap is likely due to model capability (GPT-4.1 vs mini) and the paper's optimized persona format.

---

## Future Work

These are concrete next steps, not speculative ideas:

1. **Fine-tune with summary personas at longer seq_length (~3,000)** — The narrative compression almost certainly caused the fine-tuning failure. Training with the richer 2,600-token summaries should recover signal.

2. **Train on all 2,058 personas instead of 50** — 50 personas is not enough diversity to learn generalizable persona-to-answer mapping.

3. **Proper train/val split by persona** — Current split was by question (same personas in both sets). Need to split by persona (e.g., train on 1,800, validate on 258 unseen people) to measure true generalization.

4. **Test on the 16 unexplored mega-studies** — Only 3 of 19 sub-studies have been evaluated. Studies like `privacy`, `consumer_minimalism`, and others are untested territory.

5. **KNN nearest-question retrieval** — Use semantic similarity to find training questions similar to each test question, then use the person's real answers as a prediction prior. Multiple hackathon teams found this promising.

6. **Ridge regression per question** — Train a simple ridge model on person features to predict each question. One hackathon team achieved r=0.347 on political questions with this approach — no LLM needed.

7. **Category-aware ensembling** — Different approaches work for different question types. Combine LLM predictions, ML models, and fine-tuned outputs, selecting the best per category.

---

## Repo Structure

```
digital-twin-prediction/
├── README.md
├── setup.sh                          # Copies files from local project + downloads data
├── requirements.txt
├── configs/
│   └── mega_study_configs.json       # 514 question category configs
├── scripts/
│   ├── mega_study_baseline.py        # GPT-4.1-mini zero-shot
│   ├── mega_study_llama_summary.py   # Llama 3.1 8B zero-shot (summary persona)
│   ├── mega_study_qwen_summary.py    # Qwen 2.5 7B zero-shot (summary persona)
│   ├── rescore_paper_outcomes.py     # Re-score using paper's outcome definitions
│   ├── generate_narrative_persona.py # Generate compressed narrative personas
│   ├── prepare_finetune_data.py      # Build ChatML JSONL for QLoRA
│   ├── finetune_llama.py             # QLoRA fine-tuning
│   └── inference_finetuned_v2.py     # Inference with fine-tuned adapter
├── data/                             # Downloaded by setup.sh (not committed)
│   ├── personas_json/
│   ├── personas_summary_text/
│   ├── personas_narrative/           # Copied from local project by setup.sh (pre-generated)
│   └── mega_studies/
└── results/                          # Saved prediction JSONs
```

---

## Cost Breakdown

| Resource | Cost |
|----------|------|
| OpenAI API (GPT-4.1-mini inference + narrative generation) | ~$8-9 |
| Vast.ai GPU (Llama/Qwen inference + fine-tuning) | ~$7-10 |
| Nemotron Ultra 253B (NVIDIA NIM free tier) | $0 |
| **Total** | **~$15-19** |

---

## Technical Notes

### Scoring methodology
The paper defines outcome variables per study (some are single questions, some are averages). `rescore_paper_outcomes.py` implements these exact definitions for apples-to-apples comparison. Cross-person Pearson correlation is the primary metric: for each outcome, correlate predicted vs true values across all people.

### Q-numbering
Survey text uses relative IDs (Q1, Q2...) while ground truth uses absolute Qualtrics IDs (QID478, QID690...). The scoring pipeline maps between them via the `pred_key` field. Matrix questions become Q4_sub0, Q4_sub1, etc.

### Vast.ai setup for fine-tuning
```
Instance: A100 40GB, PyTorch template
Packages: torch==2.4.0+cu121, transformers==4.45.0, bitsandbytes==0.43.1,
          accelerate==0.31.0, peft==0.12.0, trl==0.9.6, datasets==2.20.0
Patches: Replace self.optimizer.train() and self.optimizer.eval() with pass
         in transformers trainer.py
         Use attn_implementation="eager" (not flash_attention_2)
```

---

## Acknowledgments

Based on the dataset and methodology from:
> Peng, Gui, Toubia et al. (2025). "Digital Twins of Human Decision-Makers." Columbia Business School.

This work was done as part of research at UC Davis Graduate School of Management (MSBA '26).
