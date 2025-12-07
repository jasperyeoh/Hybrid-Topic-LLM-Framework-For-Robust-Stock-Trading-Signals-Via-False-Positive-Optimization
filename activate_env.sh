#!/bin/bash
# Quick activation script for the virtual environment
# Usage: source activate_env.sh

cd "$(dirname "$0")"
source venv/bin/activate
echo "✅ Virtual environment activated!"
echo "📁 Working directory: $(pwd)"
echo "🐍 Python: $(which python)"
echo ""
echo "You can now run:"
echo "  python3 scripts/step1_lda.py      # Topic modeling (already completed)"
echo "  python3 scripts/step2_llm_sentiment.py  # LLM sentiment analysis"
echo ""

