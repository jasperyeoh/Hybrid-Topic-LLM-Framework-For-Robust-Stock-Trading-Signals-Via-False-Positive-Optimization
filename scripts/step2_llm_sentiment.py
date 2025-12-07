#!/usr/bin/env python3
"""
Step 2: LLM-Based Semantic Reasoning for Market Sentiment Analysis
Uses Zero-shot Reasoning with Large Language Models to infer market sentiment scores.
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
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment.csv")
CACHE_PATH = os.path.join(DATA_DIR, "sentiment_cache.json")

# LLM Configuration
USE_OPENAI = True  # Set to False to use local model
OPENAI_MODEL = "gpt-3.5-turbo"  # or "gpt-4", "gpt-4-turbo-preview"
LOCAL_MODEL_NAME = "meta-llama/Llama-3-8b-instruct"  # Hugging Face model

# Proxy Configuration for OpenAI API (if needed to bypass firewall)
# Option 1: Set environment variables: export HTTP_PROXY="http://proxy:port" and export HTTPS_PROXY="http://proxy:port"
# Option 2: Use a proxy service that provides OpenAI-compatible API endpoint
OPENAI_BASE_URL = None  # Set to None to use default, or set to proxy URL like "https://api.openai-proxy.com/v1"
# Example: OPENAI_BASE_URL = "https://api.openai-proxy.com/v1"  # If you have a proxy service

# Processing Configuration
TEST_MODE = False  # ⚠️ Set to True to process only first 10 rows (RECOMMENDED for first run)
MAX_ROWS = None  # Set to None to process all rows, or specify a number
BATCH_SIZE = 10  # Number of rows to process before showing progress

# API Key Configuration
# IMPORTANT: Never commit API keys to version control!
# Option 1 (Recommended): Set via environment variable: export OPENAI_API_KEY="your-key"
# Option 2: Create a .env file (make sure .env is in .gitignore)
# The script will automatically use the environment variable if set

# System prompt for financial analyst role
SYSTEM_PROMPT = """You are a Senior Financial Analyst with expertise in global macroeconomics and equity markets. 
Your task is to analyze daily news headlines and determine their potential impact on the US stock market, specifically the Dow Jones Industrial Average (DJIA).

Analyze the news content and consider:
1. Economic indicators and policy changes
2. Geopolitical events and conflicts
3. Corporate earnings and business news
4. Market sentiment and investor psychology
5. Global economic trends

Output a sentiment score between -1.0 and 1.0 where:
- -1.0 to -0.5: Strongly Bearish (likely to cause market decline)
- -0.5 to 0.0: Moderately Bearish (slightly negative impact)
- 0.0: Neutral (no clear market impact)
- 0.0 to 0.5: Moderately Bullish (slightly positive impact)
- 0.5 to 1.0: Strongly Bullish (likely to cause market rise)

Respond ONLY with a JSON object containing:
{
    "sentiment_score": <float between -1.0 and 1.0>,
    "reasoning": "<brief explanation in 1-2 sentences>"
}"""

def get_sentiment_openai(text: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Get sentiment using OpenAI API with proxy support."""
    try:
        import openai
        import requests
        
        # Priority: function parameter > environment variable
        # SECURITY: Never hardcode API keys in source code!
        if api_key:
            final_key = api_key
        elif os.getenv("OPENAI_API_KEY"):
            final_key = os.getenv("OPENAI_API_KEY")
        else:
            raise ValueError(
                "OpenAI API key not found! Please set OPENAI_API_KEY environment variable.\n"
                "Example: export OPENAI_API_KEY='your-api-key-here'"
            )
        
        # Configure client with proxy support
        client_kwargs = {"api_key": final_key}
        
        # Use custom base URL if specified (for proxy services)
        # Access global variable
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
        
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Analyze the following daily news digest:\n\n{text[:2000]}"}  # Limit to 2000 chars
            ],
            temperature=0.3,
            max_tokens=200
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to parse JSON from response
        try:
            # Extract JSON if wrapped in markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
            return {
                "sentiment_score": float(result.get("sentiment_score", 0.0)),
                "reasoning": result.get("reasoning", "")
            }
        except json.JSONDecodeError:
            # Fallback: try to extract number from text
            numbers = re.findall(r'-?\d+\.?\d*', content)
            if numbers:
                score = float(numbers[0])
                score = max(-1.0, min(1.0, score))  # Clamp to [-1, 1]
                return {
                    "sentiment_score": score,
                    "reasoning": content[:200]
                }
            return {"sentiment_score": 0.0, "reasoning": "Failed to parse response"}
            
    except Exception as e:
        print(f"  Error with OpenAI API: {str(e)}")
        return {"sentiment_score": 0.0, "reasoning": f"Error: {str(e)}"}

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
                max_new_tokens=200,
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
            return {
                "sentiment_score": float(result.get("sentiment_score", 0.0)),
                "reasoning": result.get("reasoning", "")
            }
        except json.JSONDecodeError:
            numbers = re.findall(r'-?\d+\.?\d*', response)
            if numbers:
                score = float(numbers[0])
                score = max(-1.0, min(1.0, score))
                return {
                    "sentiment_score": score,
                    "reasoning": response[:200]
                }
            return {"sentiment_score": 0.0, "reasoning": "Failed to parse response"}
            
    except Exception as e:
        print(f"  Error with local model: {str(e)}")
        return {"sentiment_score": 0.0, "reasoning": f"Error: {str(e)}"}

def get_sentiment(text: str, use_cache: bool = True) -> Dict[str, Any]:
    """Get sentiment score for text, with optional caching."""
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
    print("=" * 60)
    print("Step 2: LLM-Based Market Sentiment Analysis")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n[1/4] Loading data...")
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
    print("\n[2/4] Checking LLM configuration...")
    if USE_OPENAI:
        print(f"  Using OpenAI API (model: {OPENAI_MODEL})")
        if not os.getenv("OPENAI_API_KEY"):
            print("  ⚠ Warning: OPENAI_API_KEY not set. Will attempt to use default.")
    else:
        print(f"  Using local model: {LOCAL_MODEL_NAME}")
    print("  Cache enabled: Yes")
    
    # Step 3: Process sentiment for each row
    print("\n[3/4] Processing sentiment scores...")
    print("  This may take a while depending on API rate limits...")
    
    sentiment_scores = []
    reasoning_list = []
    
    for idx, row in df.iterrows():
        daily_digest = str(row['Daily_Digest'])
        
        if (idx + 1) % BATCH_SIZE == 0:
            print(f"    Processing {idx + 1}/{len(df)} rows...")
            if len(sentiment_scores) > 0:
                avg_score = np.mean(sentiment_scores)
                print(f"      Current average sentiment: {avg_score:.4f}")
        
        result = get_sentiment(daily_digest, use_cache=True)
        sentiment_scores.append(result['sentiment_score'])
        reasoning_list.append(result['reasoning'])
        
        # Small delay to avoid rate limiting (if using API)
        if USE_OPENAI and (idx + 1) % 50 == 0:
            import time
            time.sleep(1)
    
    df['Sentiment_Score'] = sentiment_scores
    df['Sentiment_Reasoning'] = reasoning_list
    
    print(f"✓ Processed {len(sentiment_scores)} sentiment scores")
    print(f"  Score range: [{min(sentiment_scores):.4f}, {max(sentiment_scores):.4f}]")
    print(f"  Mean score: {np.mean(sentiment_scores):.4f}")
    print(f"  Std score: {np.std(sentiment_scores):.4f}")
    
    # Step 4: Save results
    print("\n[4/4] Saving results...")
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
    print(f"✓ Saved to: {OUTPUT_PATH}")
    print(f"  Output shape: {df.shape}")
    print(f"  New columns: Sentiment_Score, Sentiment_Reasoning")
    
    # Print sample results
    print("\n" + "=" * 60)
    print("Sample Results (first 3 rows):")
    print("=" * 60)
    for i in range(min(3, len(df))):
        print(f"\nRow {i+1} (Date: {df.iloc[i]['Date']}, Label: {df.iloc[i]['Label']}):")
        print(f"  Sentiment Score: {df.iloc[i]['Sentiment_Score']:.4f}")
        print(f"  Reasoning: {df.iloc[i]['Sentiment_Reasoning'][:150]}...")
    
    print("\n" + "=" * 60)
    print("✓ All steps completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()

