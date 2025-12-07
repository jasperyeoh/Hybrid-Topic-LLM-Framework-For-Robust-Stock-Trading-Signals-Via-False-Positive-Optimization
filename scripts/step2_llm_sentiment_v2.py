#!/usr/bin/env python3
"""
Step 2 v2: Enhanced LLM-Based Market Sentiment Analysis with Relative Market Expectations
Uses multi-dimensional analysis with expectation gap and market digestion factors.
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
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_with_sentiment_v2.csv")
CACHE_PATH = os.path.join(DATA_DIR, "sentiment_cache_v2.json")

# LLM Configuration
USE_OPENAI = True  # Set to False to use local model
OPENAI_MODEL = "gpt-3.5-turbo"  # or "gpt-4", "gpt-4-turbo-preview"
LOCAL_MODEL_NAME = "meta-llama/Llama-3-8b-instruct"  # Hugging Face model

# Proxy Configuration for OpenAI API (if needed to bypass firewall)
OPENAI_BASE_URL = None  # Set to None to use default, or set to proxy URL

# Processing Configuration
TEST_MODE = False  # ⚠️ Set to True to process only first 10 rows (RECOMMENDED for first run)
MAX_ROWS = None  # Set to None to process all rows, or specify a number
BATCH_SIZE = 10  # Number of rows to process before showing progress

# API Key Configuration
# IMPORTANT: Never commit API keys to version control!
# Option 1 (Recommended): Set via environment variable: export OPENAI_API_KEY="your-key"
# Option 2: Create a .env file (make sure .env is in .gitignore)
# The script will automatically use the environment variable if set

# Enhanced System prompt with relative market expectations and fine-grained sentiment
SYSTEM_PROMPT = """You are a Senior Quantitative Analyst at a top-tier hedge fund specializing in market microstructure and behavioral finance.

Your task is to analyze a daily digest of global news headlines and quantify their potential impact on the US Stock Market (DJIA) using a sophisticated multi-dimensional framework.

Input: A list of Top 25 news headlines for a specific date.

CRITICAL ANALYSIS FRAMEWORK:

1. **Relevance Filtering (Strict)**: 
   - Score 9-10: Direct impact on US economy, major central bank decisions, US-China trade, major US corporate earnings/scandals, major geopolitical events affecting oil/energy
   - Score 6-8: Indirect impact (EU/Russia/China policy affecting global markets), regional conflicts with energy implications
   - Score 3-5: Peripheral relevance (minor regional conflicts, local politics)
   - Score 0-2: Irrelevant (entertainment, minor local crime, celebrity news) - FILTER OUT

2. **Sentiment Analysis (Fine-Grained)**:
   You MUST distinguish between different intensities of negative/positive sentiment:
   
   **Very Bearish (-1.0 to -0.6)**: 
   - Unexpected major negative events (wars, major defaults, surprise rate hikes)
   - Events that create systemic risk or contagion
   - Negative news that is WORSE than market expectations
   
   **Moderately Bearish (-0.6 to -0.2)**:
   - Expected negative news (ongoing conflicts, anticipated policy changes)
   - Negative news that is BETTER than worst-case expectations
   - Negative news that may trigger policy support (creating potential upside)
   
   **Neutral to Slightly Negative (-0.2 to 0.0)**:
   - Negative news that is ALREADY PRICED IN by the market
   - Mixed signals with offsetting factors
   - Negative news with positive policy responses already announced
   
   **Slightly Positive (0.0 to 0.4)**:
   - Positive news that is BETTER than expectations
   - Negative news with strong policy support announced
   - Resolution of uncertainties
   
   **Very Bullish (0.4 to 1.0)**:
   - Unexpected major positive events (peace deals, major stimulus, better-than-expected data)
   - Events that reduce systemic risk
   - Positive news that is SIGNIFICANTLY BETTER than expectations

3. **Expectation Gap Analysis**:
   Consider whether the news is:
   - WORSE than market expectations → More bearish
   - BETTER than market expectations → More bullish (even if negative)
   - IN LINE with expectations → Neutral impact
   - ALREADY PRICED IN → Reduced impact

4. **Market Digestion Factor**:
   - Is this news NEW and UNEXPECTED? → Higher impact
   - Is this news CONTINUATION of known trends? → Lower impact
   - Has the market had time to digest this? → Lower impact

5. **Impact Magnitude (Volatility)**:
   - Score 9-10: Major systemic events, surprise rate decisions, major wars, major defaults
   - Score 7-8: Significant geopolitical events, major policy announcements, major earnings surprises
   - Score 5-6: Moderate events with clear market implications
   - Score 3-4: Minor events with limited market impact
   - Score 0-2: Negligible impact

Output Format (JSON only):

{
    "relevance_score": <int, 0-10, strict relevance to DJIA>,
    "sentiment_score": <float, -1.0 (Very Bearish) to 1.0 (Very Bullish), MUST use full range>,
    "impact_score": <int, 0-10, expected volatility magnitude>,
    "expectation_gap": <float, -1.0 (much worse than expected) to 1.0 (much better than expected)>,
    "reasoning": "<string, concise analysis explaining sentiment intensity and expectation gap, max 60 words>"
}

IMPORTANT: You MUST use the FULL range of sentiment scores. Do not cluster all negative news around -0.7 to -0.8. Distinguish between:
- Very negative unexpected news → -0.8 to -1.0
- Expected negative news → -0.4 to -0.6
- Negative but better than feared → -0.2 to -0.4
- Neutral/Already priced in → -0.1 to 0.1
- Positive surprises → 0.2 to 1.0"""

def get_sentiment_openai(text: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """Get multi-dimensional sentiment analysis using OpenAI API with structured JSON output."""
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
            max_tokens=350,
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
            
            expectation_gap = float(result.get("expectation_gap", 0.0))
            expectation_gap = max(-1.0, min(1.0, expectation_gap))  # Clamp to [-1, 1]
            
            reasoning = str(result.get("reasoning", ""))[:250]  # Limit reasoning length
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "expectation_gap": expectation_gap,
                "reasoning": reasoning
            }
        except json.JSONDecodeError as e:
            # Fallback: try to extract numbers from text
            print(f"  Warning: JSON parsing failed, using fallback extraction. Error: {str(e)}")
            
            # Try to extract scores from text
            relevance_match = re.search(r'relevance[_\s]*score[:\s]*(\d+)', content, re.IGNORECASE)
            sentiment_match = re.search(r'sentiment[_\s]*score[:\s]*(-?\d+\.?\d*)', content, re.IGNORECASE)
            impact_match = re.search(r'impact[_\s]*score[:\s]*(\d+)', content, re.IGNORECASE)
            expectation_match = re.search(r'expectation[_\s]*gap[:\s]*(-?\d+\.?\d*)', content, re.IGNORECASE)
            
            relevance_score = int(relevance_match.group(1)) if relevance_match else 0
            sentiment_score = float(sentiment_match.group(1)) if sentiment_match else 0.0
            impact_score = int(impact_match.group(1)) if impact_match else 0
            expectation_gap = float(expectation_match.group(1)) if expectation_match else 0.0
            
            # Clamp values
            relevance_score = max(0, min(10, relevance_score))
            sentiment_score = max(-1.0, min(1.0, sentiment_score))
            impact_score = max(0, min(10, impact_score))
            expectation_gap = max(-1.0, min(1.0, expectation_gap))
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "expectation_gap": expectation_gap,
                "reasoning": content[:250] if content else "Failed to parse response"
            }
            
    except Exception as e:
        print(f"  Error with OpenAI API: {str(e)}")
        # Return default neutral values on error
        return {
            "relevance_score": 0,
            "sentiment_score": 0.0,
            "impact_score": 0,
            "expectation_gap": 0.0,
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
                max_new_tokens=350,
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
            
            expectation_gap = float(result.get("expectation_gap", 0.0))
            expectation_gap = max(-1.0, min(1.0, expectation_gap))
            
            reasoning = str(result.get("reasoning", ""))[:250]
            
            return {
                "relevance_score": relevance_score,
                "sentiment_score": sentiment_score,
                "impact_score": impact_score,
                "expectation_gap": expectation_gap,
                "reasoning": reasoning
            }
        except json.JSONDecodeError:
            # Fallback: return default values
            return {
                "relevance_score": 0,
                "sentiment_score": 0.0,
                "impact_score": 0,
                "expectation_gap": 0.0,
                "reasoning": "Failed to parse response"
            }
            
    except Exception as e:
        print(f"  Error with local model: {str(e)}")
        return {
            "relevance_score": 0,
            "sentiment_score": 0.0,
            "impact_score": 0,
            "expectation_gap": 0.0,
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
    print("Step 2 v2: Enhanced LLM-Based Market Sentiment Analysis")
    print("Multi-dimensional Analysis with Relative Market Expectations")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n[1/6] Loading data...")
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
    print("\n[2/6] Checking LLM configuration...")
    if USE_OPENAI:
        print(f"  Using OpenAI API (model: {OPENAI_MODEL})")
        print(f"  Using JSON mode for structured output")
        if not os.getenv("OPENAI_API_KEY"):
            print("  ⚠ Warning: OPENAI_API_KEY not set. Will attempt to use default.")
    else:
        print(f"  Using local model: {LOCAL_MODEL_NAME}")
    print("  Cache enabled: Yes")
    
    # Step 3: Process sentiment for each row
    print("\n[3/6] Processing multi-dimensional sentiment analysis...")
    print("  This may take a while depending on API rate limits...")
    
    relevance_scores = []
    sentiment_scores = []
    impact_scores = []
    expectation_gaps = []
    reasoning_list = []
    
    for idx, row in df.iterrows():
        daily_digest = str(row['Daily_Digest'])
        
        if (idx + 1) % BATCH_SIZE == 0:
            print(f"    Processing {idx + 1}/{len(df)} rows...")
            if len(sentiment_scores) > 0:
                avg_sentiment = np.mean(sentiment_scores)
                avg_relevance = np.mean(relevance_scores)
                avg_impact = np.mean(impact_scores)
                avg_expectation = np.mean(expectation_gaps)
                print(f"      Current averages - Relevance: {avg_relevance:.2f}, Sentiment: {avg_sentiment:.4f}, Impact: {avg_impact:.2f}, Expectation Gap: {avg_expectation:.4f}")
        
        result = get_sentiment(daily_digest, use_cache=True)
        relevance_scores.append(result['relevance_score'])
        sentiment_scores.append(result['sentiment_score'])
        impact_scores.append(result['impact_score'])
        expectation_gaps.append(result['expectation_gap'])
        reasoning_list.append(result['reasoning'])
        
        # Small delay to avoid rate limiting (if using API)
        if USE_OPENAI and (idx + 1) % 50 == 0:
            import time
            time.sleep(1)
    
    df['Relevance_Score'] = relevance_scores
    df['Sentiment_Score'] = sentiment_scores
    df['Impact_Score'] = impact_scores
    df['Expectation_Gap'] = expectation_gaps
    df['Sentiment_Reasoning'] = reasoning_list
    
    print(f"✓ Processed {len(sentiment_scores)} analyses")
    print(f"\n  Relevance Score - Range: [{min(relevance_scores)}, {max(relevance_scores)}], Mean: {np.mean(relevance_scores):.2f}, Std: {np.std(relevance_scores):.2f}")
    print(f"  Sentiment Score - Range: [{min(sentiment_scores):.4f}, {max(sentiment_scores):.4f}], Mean: {np.mean(sentiment_scores):.4f}, Std: {np.std(sentiment_scores):.4f}")
    print(f"  Impact Score - Range: [{min(impact_scores)}, {max(impact_scores)}], Mean: {np.mean(impact_scores):.2f}, Std: {np.std(impact_scores):.2f}")
    print(f"  Expectation Gap - Range: [{min(expectation_gaps):.4f}, {max(expectation_gaps):.4f}], Mean: {np.mean(expectation_gaps):.4f}, Std: {np.std(expectation_gaps):.4f}")
    
    # Step 4: Correlation analysis with market labels
    print("\n[4/6] Analyzing correlation with market movements...")
    label_0 = df[df['Label'] == 0]
    label_1 = df[df['Label'] == 1]
    
    if len(label_0) > 0 and len(label_1) > 0:
        print(f"  Label 0 (Market Down) - {len(label_0)} samples:")
        print(f"    Sentiment: {label_0['Sentiment_Score'].mean():.4f}, Relevance: {label_0['Relevance_Score'].mean():.2f}, Impact: {label_0['Impact_Score'].mean():.2f}, Expectation Gap: {label_0['Expectation_Gap'].mean():.4f}")
        print(f"  Label 1 (Market Up) - {len(label_1)} samples:")
        print(f"    Sentiment: {label_1['Sentiment_Score'].mean():.4f}, Relevance: {label_1['Relevance_Score'].mean():.2f}, Impact: {label_1['Impact_Score'].mean():.2f}, Expectation Gap: {label_1['Expectation_Gap'].mean():.4f}")
        print(f"  Differences:")
        print(f"    Sentiment: {abs(label_0['Sentiment_Score'].mean() - label_1['Sentiment_Score'].mean()):.4f}")
        print(f"    Expectation Gap: {abs(label_0['Expectation_Gap'].mean() - label_1['Expectation_Gap'].mean()):.4f}")
    
    # Step 5: Calculate correlations
    print("\n[5/6] Calculating correlations...")
    correlations = {}
    for col in ['Sentiment_Score', 'Relevance_Score', 'Impact_Score', 'Expectation_Gap']:
        corr = np.corrcoef(df['Label'], df[col])[0, 1]
        correlations[col] = corr
        print(f"  {col} vs Label: {corr:.4f}")
    
    # Step 6: Save results
    print("\n[6/6] Saving results...")
    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
    print(f"✓ Saved to: {OUTPUT_PATH}")
    print(f"  Output shape: {df.shape}")
    print(f"  New columns: Relevance_Score, Sentiment_Score, Impact_Score, Expectation_Gap, Sentiment_Reasoning")
    
    # Print sample results
    print("\n" + "=" * 70)
    print("Sample Results (first 3 rows):")
    print("=" * 70)
    for i in range(min(3, len(df))):
        print(f"\nRow {i+1} (Date: {df.iloc[i]['Date']}, Label: {df.iloc[i]['Label']}):")
        print(f"  Relevance Score: {df.iloc[i]['Relevance_Score']}/10")
        print(f"  Sentiment Score: {df.iloc[i]['Sentiment_Score']:.4f}")
        print(f"  Impact Score: {df.iloc[i]['Impact_Score']}/10")
        print(f"  Expectation Gap: {df.iloc[i]['Expectation_Gap']:.4f}")
        print(f"  Reasoning: {df.iloc[i]['Sentiment_Reasoning'][:150]}...")
    
    print("\n" + "=" * 70)
    print("✓ All steps completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()

