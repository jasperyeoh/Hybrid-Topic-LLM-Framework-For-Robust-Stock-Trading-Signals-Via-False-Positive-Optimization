#!/usr/bin/env python3
"""
Step 2 v1: Enhanced LLM-Based Market Sentiment Analysis with Chain of Thought
Uses multi-dimensional analysis: Relevance, Sentiment, and Impact scores.
"""

import os
import re
import json
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any

# File paths (using relative paths for cross-platform compatibility)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_with_topics.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v1.csv")
CACHE_PATH = os.path.join(DATA_DIR, "sentiment_cache_v1.json")

# LLM Configuration
USE_OPENAI = True  # Set to False to use local model
OPENAI_MODEL = "gpt-3.5-turbo"  # or "gpt-4", "gpt-4-turbo-preview"
LOCAL_MODEL_NAME = "meta-llama/Llama-3-8b-instruct"  # Hugging Face model

# Proxy Configuration for OpenAI API (if needed to bypass firewall)
OPENAI_BASE_URL = None  # Set to None to use default, or set to proxy URL

# Processing Configuration
TEST_MODE = True  # ⚠️ Set to True to process only first 10 rows (RECOMMENDED for first run)
MAX_ROWS = None  # Set to None to process all rows, or specify a number
BATCH_SIZE = 10  # Number of rows to process before showing progress

# API Key Configuration
# Option 1: Set via environment variable (recommended): export OPENAI_API_KEY="your-key"
# Option 2: The API key is hardcoded in get_sentiment_openai() function below
# IMPORTANT: Never commit API keys to version control!
# Set via environment variable: export OPENAI_API_KEY="your-key"

# Enhanced System prompt with Chain of Thought approach
SYSTEM_PROMPT = """You are a Senior Quantitative Analyst at a top-tier hedge fund.

Your task is to analyze a daily digest of global news headlines and quantify their potential impact on the US Stock Market (DJIA).

Input: A list of Top 25 news headlines for a specific date.

Analysis Steps:

1. **Filter**: Ignore entertainment, minor local crimes, or celebrity gossip. Focus on Macroeconomics, Geopolitics (War, Trade, Energy), Central Banks, and Major Tech/Corporate scandals.

2. **Weigh**: Assign higher weight to news involving the US, China, EU, Russia, and Oil/Energy sectors.

3. **Reason**: Determine if the news cluster suggests a "Risk-On" (Bullish) or "Risk-Off" (Bearish) environment.

Output Format (JSON only):

{
    "relevance_score": <int, 0-10, how relevant is this to DJIA?>,
    "sentiment_score": <float, -1.0 (Very Bearish) to 1.0 (Very Bullish)>,
    "impact_score": <int, 0-10, expected volatility magnitude>,
    "reasoning": "<string, concise analysis, max 50 words>"
}"""

def get_sentiment_openai(text: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Get multi-dimensional sentiment analysis using OpenAI API with structured JSON output."""
    try:
        import openai
        import requests
        
        # Priority: function parameter > environment variable > hardcoded fallback
        if api_key:
            final_key = api_key
        elif os.getenv("OPENAI_API_KEY"):
            final_key = os.getenv("OPENAI_API_KEY")
        else:
            # Fallback: hardcoded API key (for convenience, but environment variable is preferred)
            raise ValueError(
                "OpenAI API key not found! Please set OPENAI_API_KEY environment variable.\n"
                "Example: export OPENAI_API_KEY='your-api-key-here'"
            )
        
        # Configure client with proxy support
        client_kwargs = {"api_key": final_key}
        
        # Use custom base URL if specified (for proxy services)
        global OPENAI_BASE_URL
        if OPENAI_BASE_URL:
            client_kwargs["base_url"] = OPENAI_BASE_URL
        
        # Configure proxy from environment variables if available
        http_proxy = os.getenv("HTTP_PROXY") or os.getenv("http_proxy")
        https_proxy = os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")
        
        if http_proxy or https_proxy:
            # Try to use httpx for proxy support
            try:
                import httpx
                proxies = {}
                if http_proxy:
                    proxies["http://"] = http_proxy
                if https_proxy:
                    proxies["https://"] = https_proxy
                
                # Create custom HTTP client with proxy
                http_client = httpx.Client(proxies=proxies, timeout=60.0)
                client_kwargs["http_client"] = http_client
            except ImportError:
                # Fallback: httpx not available, proxy may not work
                pass
        
        client = openai.OpenAI(**client_kwargs)
        
        # Use JSON mode for structured output
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Analyze the following daily news digest:\n\n{text[:2000]}"}  # Limit to 2000 chars
            ],
            temperature=0.3,
            max_tokens=300,
            response_format={"type": "json_object"}  # Force JSON output
        )
        
        content = response.choices[0].message.content.strip()
        
        # Parse JSON response
        try:
            # Extract JSON if wrapped in markdown code blocks (fallback)
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
            
            # Validate and clamp values
            relevance_score = int(result.get("relevance_score", 0))
            relevance_score = max(0, min(10, relevance_score))  # Clamp to [0, 10]
            
            sentiment_score = float(result.get("sentiment_score", 0.0))
            sentiment_score = max(-1.0, min(1.0, sentiment_score))  # Clamp to [-1, 1]
            
            impact_score = int(result.get("impact_score", 0))
            impact_score = max(0, min(10, impact_score))  # Clamp to [0, 10]
            
            reasoning = str(result.get("reasoning", ""))[:200]  # Limit reasoning length
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "reasoning": reasoning
            }
        except json.JSONDecodeError as e:
            # Fallback: try to extract numbers from text
            print(f"  Warning: JSON parsing failed, using fallback extraction. Error: {str(e)}")
            numbers = re.findall(r'-?\d+\.?\d*', content)
            
            # Try to extract scores from text
            relevance_match = re.search(r'relevance[_\s]*score[:\s]*(\d+)', content, re.IGNORECASE)
            sentiment_match = re.search(r'sentiment[_\s]*score[:\s]*(-?\d+\.?\d*)', content, re.IGNORECASE)
            impact_match = re.search(r'impact[_\s]*score[:\s]*(\d+)', content, re.IGNORECASE)
            
            relevance_score = int(relevance_match.group(1)) if relevance_match else 0
            sentiment_score = float(sentiment_match.group(1)) if sentiment_match else (float(numbers[0]) if numbers else 0.0)
            impact_score = int(impact_match.group(1)) if impact_match else 0
            
            # Clamp values
            relevance_score = max(0, min(10, relevance_score))
            sentiment_score = max(-1.0, min(1.0, sentiment_score))
            impact_score = max(0, min(10, impact_score))
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "reasoning": content[:200] if content else "Failed to parse response"
            }
            
    except Exception as e:
        print(f"  Error with OpenAI API: {str(e)}")
        # Return default neutral values on error
        return {
            "relevance_score": 0,
            "sentiment_score": 0.0,
            "impact_score": 0,
            "reasoning": f"Error: {str(e)}"
        }

def get_sentiment_local(text: str) -> Dict[str, Any]:
    """Get sentiment using local Hugging Face model."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        # Load model and tokenizer (cache on first call)
        if not hasattr(get_sentiment_local, "tokenizer"):
            print("  Loading local LLM model (this may take a while on first run)...")
            get_sentiment_local.tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_NAME)
            get_sentiment_local.model = AutoModelForCausalLM.from_pretrained(
                LOCAL_MODEL_NAME,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            print("  ✓ Model loaded")
        
        tokenizer = get_sentiment_local.tokenizer
        model = get_sentiment_local.model
        
        # Format prompt
        prompt = f"{SYSTEM_PROMPT}\n\nUser: Analyze the following daily news digest:\n\n{text[:2000]}\n\nAssistant:"
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.3,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Parse response (similar to OpenAI version)
        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            
            result = json.loads(response)
            
            # Validate and clamp values
            relevance_score = int(result.get("relevance_score", 0))
            relevance_score = max(0, min(10, relevance_score))
            
            sentiment_score = float(result.get("sentiment_score", 0.0))
            sentiment_score = max(-1.0, min(1.0, sentiment_score))
            
            impact_score = int(result.get("impact_score", 0))
            impact_score = max(0, min(10, impact_score))
            
            reasoning = str(result.get("reasoning", ""))[:200]
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "reasoning": reasoning
            }
        except json.JSONDecodeError:
            # Fallback: return default values
            return {
                "relevance_score": 0,
                "sentiment_score": 0.0,
                "impact_score": 0,
                "reasoning": "Failed to parse response"
            }
            
    except Exception as e:
        print(f"  Error with local model: {str(e)}")
        return {
            "relevance_score": 0,
            "sentiment_score": 0.0,
            "impact_score": 0,
            "reasoning": f"Error: {str(e)}"
        }

def get_sentiment(text: str, use_cache: bool = True) -> Dict[str, Any]:
    """Get multi-dimensional sentiment analysis for text, with optional caching."""
    # Check cache
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, 'r') as f:
                cache = json.load(f)
                if text in cache:
                    return cache[text]
        except:
            pass
    
    # Get sentiment from LLM
    if USE_OPENAI:
        result = get_sentiment_openai(text)
    else:
        result = get_sentiment_local(text)
    
    # Update cache
    if use_cache:
        try:
            cache = {}
            if os.path.exists(CACHE_PATH):
                with open(CACHE_PATH, 'r') as f:
                    cache = json.load(f)
            cache[text] = result
            with open(CACHE_PATH, 'w') as f:
                json.dump(cache, f, indent=2)
        except:
            pass
    
    return result

def main():
    print("=" * 70)
    print("Step 2 v1: Enhanced LLM-Based Market Sentiment Analysis")
    print("Multi-dimensional Analysis: Relevance, Sentiment, Impact")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n[1/5] Loading data...")
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")
    
    df = pd.read_csv(INPUT_PATH, encoding='utf-8')
    print(f"✓ Loaded {len(df)} rows")
    print(f"  Columns: {list(df.columns)}")
    
    # Apply row limits for testing
    original_len = len(df)
    if TEST_MODE:
        df = df.head(10)
        print(f"  ⚠ TEST MODE: Processing only first 10 rows")
    elif MAX_ROWS:
        df = df.head(MAX_ROWS)
        print(f"  ⚠ Limited to first {MAX_ROWS} rows")
    print(f"  Will process {len(df)} rows")
    
    # Step 2: Check LLM configuration
    print("\n[2/5] Checking LLM configuration...")
    if USE_OPENAI:
        print(f"  Using OpenAI API (model: {OPENAI_MODEL})")
        print(f"  Using JSON mode for structured output")
        if not os.getenv("OPENAI_API_KEY"):
            print("  ⚠ Warning: OPENAI_API_KEY not set. Will attempt to use default.")
    else:
        print(f"  Using local model: {LOCAL_MODEL_NAME}")
    print("  Cache enabled: Yes")
    
    # Step 3: Process sentiment for each row
    print("\n[3/5] Processing multi-dimensional sentiment analysis...")
    print("  This may take a while depending on API rate limits...")
    
    relevance_scores = []
    sentiment_scores = []
    impact_scores = []
    reasoning_list = []
    
    for idx, row in df.iterrows():
        daily_digest = str(row['Daily_Digest'])
        
        if (idx + 1) % BATCH_SIZE == 0:
            print(f"    Processing {idx + 1}/{len(df)} rows...")
            if len(sentiment_scores) > 0:
                avg_sentiment = np.mean(sentiment_scores)
                avg_relevance = np.mean(relevance_scores)
                avg_impact = np.mean(impact_scores)
                print(f"      Current averages - Relevance: {avg_relevance:.2f}, Sentiment: {avg_sentiment:.4f}, Impact: {avg_impact:.2f}")
        
        result = get_sentiment(daily_digest, use_cache=True)
        relevance_scores.append(result['relevance_score'])
        sentiment_scores.append(result['sentiment_score'])
        impact_scores.append(result['impact_score'])
        reasoning_list.append(result['reasoning'])
        
        # Small delay to avoid rate limiting (if using API)
        if USE_OPENAI and (idx + 1) % 50 == 0:
            import time
            time.sleep(1)
    
    df['Relevance_Score'] = relevance_scores
    df['Sentiment_Score'] = sentiment_scores
    df['Impact_Score'] = impact_scores
    df['Sentiment_Reasoning'] = reasoning_list
    
    print(f"✓ Processed {len(sentiment_scores)} analyses")
    print(f"\n  Relevance Score - Range: [{min(relevance_scores)}, {max(relevance_scores)}], Mean: {np.mean(relevance_scores):.2f}")
    print(f"  Sentiment Score - Range: [{min(sentiment_scores):.4f}, {max(sentiment_scores):.4f}], Mean: {np.mean(sentiment_scores):.4f}")
    print(f"  Impact Score - Range: [{min(impact_scores)}, {max(impact_scores)}], Mean: {np.mean(impact_scores):.2f}")
    
    # Step 4: Correlation analysis with market labels
    print("\n[4/5] Analyzing correlation with market movements...")
    label_0_sentiment = df[df['Label'] == 0]['Sentiment_Score'].mean()
    label_1_sentiment = df[df['Label'] == 1]['Sentiment_Score'].mean()
    label_0_relevance = df[df['Label'] == 0]['Relevance_Score'].mean()
    label_1_relevance = df[df['Label'] == 1]['Relevance_Score'].mean()
    label_0_impact = df[df['Label'] == 0]['Impact_Score'].mean()
    label_1_impact = df[df['Label'] == 1]['Impact_Score'].mean()
    
    print(f"  Label 0 (Market Down) - Sentiment: {label_0_sentiment:.4f}, Relevance: {label_0_relevance:.2f}, Impact: {label_0_impact:.2f}")
    print(f"  Label 1 (Market Up) - Sentiment: {label_1_sentiment:.4f}, Relevance: {label_1_relevance:.2f}, Impact: {label_1_impact:.2f}")
    print(f"  Sentiment Difference: {abs(label_0_sentiment - label_1_sentiment):.4f}")
    
    # Step 5: Save results
    print("\n[5/5] Saving results...")
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
    print(f"✓ Saved to: {OUTPUT_PATH}")
    print(f"  Output shape: {df.shape}")
    print(f"  New columns: Relevance_Score, Sentiment_Score, Impact_Score, Sentiment_Reasoning")
    
    # Print sample results
    print("\n" + "=" * 70)
    print("Sample Results (first 3 rows):")
    print("=" * 70)
    for i in range(min(3, len(df))):
        print(f"\nRow {i+1} (Date: {df.iloc[i]['Date']}, Label: {df.iloc[i]['Label']}):")
        print(f"  Relevance Score: {df.iloc[i]['Relevance_Score']}/10")
        print(f"  Sentiment Score: {df.iloc[i]['Sentiment_Score']:.4f}")
        print(f"  Impact Score: {df.iloc[i]['Impact_Score']}/10")
        print(f"  Reasoning: {df.iloc[i]['Sentiment_Reasoning'][:150]}...")
    
    print("\n" + "=" * 70)
    print("✓ All steps completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()

