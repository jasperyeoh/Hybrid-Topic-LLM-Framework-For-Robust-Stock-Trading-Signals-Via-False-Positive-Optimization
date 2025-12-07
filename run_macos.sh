#!/bin/bash
# macOS runner script for Step 2
# This script is optimized for macOS (no proxy needed)

echo "=========================================="
echo "Running Step 2 on macOS"
echo "=========================================="
echo ""

# Check if we're on macOS
if [[ "$OSTYPE" != "darwin"* ]]; then
    echo "⚠️  Warning: This script is designed for macOS"
    echo "   Current OS: $OSTYPE"
    echo ""
fi

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.8+"
    exit 1
fi

echo "Python version: $(python3 --version)"
echo ""

# Check if virtual environment exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
elif [ -n "$CONDA_DEFAULT_ENV" ]; then
    echo "Using conda environment: $CONDA_DEFAULT_ENV"
else
    echo "⚠️  No virtual environment detected"
    echo "   Consider creating one: python3 -m venv venv"
    echo ""
fi

# Check API key
if [ -z "$OPENAI_API_KEY" ]; then
    echo "ℹ️  OPENAI_API_KEY not set in environment"
    echo "   Using API key from script (if configured)"
    echo ""
else
    echo "✅ OPENAI_API_KEY found in environment"
    echo ""
fi

# Test API connection (optional)
read -p "Test API connection first? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Testing OpenAI API connection..."
    python3 scripts/test_openai_api.py
    if [ $? -ne 0 ]; then
        echo ""
        echo "❌ API test failed. Please check your configuration."
        exit 1
    fi
    echo ""
fi

# Run Step 2
echo "Running Step 2: LLM Sentiment Analysis..."
echo ""
python3 scripts/step2_llm_sentiment.py

