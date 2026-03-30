#!/bin/bash
# setup.sh — Initialize the digital-twin-prediction repo
# Copies relevant files from the local hackathon project and downloads the dataset

set -e

# ============================================================
# CONFIGURATION — Update these paths if needed
# ============================================================
SOURCE_DIR="/Users/sauravkanegaonkar/Desktop/Hackathon/Blackbox Hackathon"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"

# ============================================================
# PRE-FLIGHT CHECKS
# ============================================================
if [ ! -d "$SOURCE_DIR" ]; then
    echo "ERROR: Source directory not found: $SOURCE_DIR"
    echo "Update SOURCE_DIR in this script to point to your hackathon project."
    exit 1
fi

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is required. Install it first."
    exit 1
fi

# Check for pip
if ! command -v pip3 &> /dev/null; then
    echo "WARNING: pip3 not found. You'll need to install dependencies manually."
fi

echo "============================================"
echo "  Digital Twin Prediction — Setup"
echo "============================================"
echo ""
echo "Source: $SOURCE_DIR"
echo "Repo:   $REPO_DIR"
echo ""

# ============================================================
# CREATE DIRECTORY STRUCTURE
# ============================================================
echo "[1/5] Creating directory structure..."
mkdir -p "$REPO_DIR/scripts"
mkdir -p "$REPO_DIR/configs"
mkdir -p "$REPO_DIR/data/personas_json"
mkdir -p "$REPO_DIR/data/personas_summary_text"
mkdir -p "$REPO_DIR/data/personas_narrative"
mkdir -p "$REPO_DIR/data/mega_studies"
mkdir -p "$REPO_DIR/results"

# ============================================================
# COPY SCRIPTS
# ============================================================
echo "[2/5] Copying scripts..."

SCRIPTS=(
    "mega_study_baseline.py"
    "mega_study_llama.py"
    "mega_study_llama_summary.py"
    "mega_study_qwen_compressed.py"
    "mega_study_qwen_summary.py"
    "rescore_paper_outcomes.py"
    "generate_narrative_persona.py"
    "prepare_finetune_data.py"
    "finetune_llama.py"
    "inference_finetuned_v2.py"
    "extract_mega_questions.py"
    "replication_baseline.py"
)

copied=0
skipped=0
for script in "${SCRIPTS[@]}"; do
    if [ -f "$SOURCE_DIR/scripts/$script" ]; then
        cp "$SOURCE_DIR/scripts/$script" "$REPO_DIR/scripts/"
        echo "  ✓ $script"
        ((copied++))
    else
        echo "  ✗ $script (not found, skipping)"
        ((skipped++))
    fi
done
echo "  Copied: $copied | Skipped: $skipped"

# ============================================================
# COPY CONFIGS
# ============================================================
echo "[3/5] Copying configs..."

if [ -f "$SOURCE_DIR/configs/mega_study_configs.json" ]; then
    cp "$SOURCE_DIR/configs/mega_study_configs.json" "$REPO_DIR/configs/"
    echo "  ✓ mega_study_configs.json"
else
    echo "  ✗ mega_study_configs.json (not found)"
fi

# ============================================================
# COPY EXISTING DATA (personas and predictions)
# ============================================================
echo "[4/5] Copying local data..."

# Persona files
if [ -d "$SOURCE_DIR/data/personas_summary_text" ]; then
    cp "$SOURCE_DIR/data/personas_summary_text/"*.txt "$REPO_DIR/data/personas_summary_text/" 2>/dev/null && \
        echo "  ✓ Summary personas" || echo "  ✗ No summary persona files found"
fi

if [ -d "$SOURCE_DIR/data/personas_narrative" ]; then
    cp "$SOURCE_DIR/data/personas_narrative/"*.txt "$REPO_DIR/data/personas_narrative/" 2>/dev/null && \
        echo "  ✓ Narrative personas" || echo "  ✗ No narrative persona files found"
fi

# Saved prediction results
if [ -d "$SOURCE_DIR/outputs" ]; then
    cp "$SOURCE_DIR/outputs/"mega_*_predictions.json "$REPO_DIR/results/" 2>/dev/null && \
        echo "  ✓ Prediction results" || echo "  ✗ No prediction files found"
elif [ -d "$SOURCE_DIR/output" ]; then
    cp "$SOURCE_DIR/output/"mega_*_predictions.json "$REPO_DIR/results/" 2>/dev/null && \
        echo "  ✓ Prediction results" || echo "  ✗ No prediction files found"
fi

# ============================================================
# DOWNLOAD DATASET FROM HUGGINGFACE
# ============================================================
echo "[5/5] Downloading Twin-2K-500 dataset from HuggingFace..."

# Check if huggingface_hub is installed
if python3 -c "import huggingface_hub" 2>/dev/null; then
    echo "  Downloading persona JSONs..."
    python3 -c "
from huggingface_hub import snapshot_download
import os

# Download main dataset (persona JSONs)
snapshot_download(
    repo_id='LLM-Digital-Twin/Twin-2K-500',
    repo_type='dataset',
    local_dir='$REPO_DIR/data/twin_2k_500_raw',
    ignore_patterns=['*.md']
)
print('  ✓ Twin-2K-500 downloaded')

# Download mega-study data
snapshot_download(
    repo_id='LLM-Digital-Twin/Twin-2K-500-Mega-Study',
    repo_type='dataset',
    local_dir='$REPO_DIR/data/mega_studies_raw',
    ignore_patterns=['*.md']
)
print('  ✓ Mega-study data downloaded')
" 2>/dev/null || echo "  ✗ Download failed. You can manually download from:"
    echo "    https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500"
    echo "    https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study"
else
    echo "  huggingface_hub not installed. Install it with:"
    echo "    pip install huggingface_hub"
    echo "  Then re-run this script, or download manually from:"
    echo "    https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500"
    echo "    https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study"
fi

# ============================================================
# CREATE .gitignore
# ============================================================
cat > "$REPO_DIR/.gitignore" << 'EOF'
# Data (too large for git, downloaded by setup.sh)
data/
results/

# Fine-tuned adapters
*-adapter*/
*-adapter-*/

# Python
__pycache__/
*.pyc
*.pyo
.env

# OS
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
EOF
echo ""
echo "✓ Created .gitignore"

# ============================================================
# CREATE requirements.txt
# ============================================================
cat > "$REPO_DIR/requirements.txt" << 'EOF'
openai>=1.0
numpy
scipy
requests
huggingface_hub
datasets

# For fine-tuning (Vast.ai GPU required)
# torch==2.4.0+cu121
# transformers==4.45.0
# bitsandbytes==0.43.1
# accelerate==0.31.0
# peft==0.12.0
# trl==0.9.6
EOF
echo "✓ Created requirements.txt"

# ============================================================
# DONE
# ============================================================
echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo "  1. pip install -r requirements.txt"
echo "  2. Set your API keys:"
echo "     export OPENAI_API_KEY='your-key'"
echo "     export NVIDIA_API_KEY='your-key'"
echo "  3. Check scripts/ for available experiments"
echo ""
