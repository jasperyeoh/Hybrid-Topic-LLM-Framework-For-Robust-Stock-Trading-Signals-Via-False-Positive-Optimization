#!/bin/bash
# Run step2_llm_sentiment.py in the 6000q3 conda environment

cd ${PROJECT_ROOT}

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate 6000q3

# Run the script
python3 scripts/step2_llm_sentiment.py

