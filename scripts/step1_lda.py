#!/usr/bin/env python3
"""
Step 1: Data Preprocessing and LDA Topic Modeling
Processes news headlines and extracts topic distributions using Latent Dirichlet Allocation.
"""

import os
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# File paths (using relative paths for cross-platform compatibility)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # Go up one level from scripts/ to project root
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INPUT_PATH = os.path.join(DATA_DIR, "Combined_News_DJIA.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_with_topics.csv")

def clean_byte_string(text):
    """
    Remove byte-string artifacts from text.
    Handles patterns like: b'text', b"text", b""text"", etc.
    """
    if pd.isna(text):
        return ""
    
    text = str(text)
    
    # Remove b' or b" prefix
    text = re.sub(r"^b['\"]", "", text)
    
    # Remove trailing quote if it exists (handles both ' and ")
    text = re.sub(r"['\"]$", "", text)
    
    # Handle nested quotes (e.g., b""text"" -> text)
    text = re.sub(r'^["\']+', "", text)  # Remove leading quotes
    text = re.sub(r'["\']+$', "", text)  # Remove trailing quotes
    
    return text.strip()

def preprocess_text(text):
    """
    Clean and preprocess text:
    - Remove non-alphabetic characters (keep spaces)
    - Convert to lowercase
    - Remove extra whitespace
    """
    if pd.isna(text) or text == "":
        return ""
    
    # Remove non-alphabetic characters, keep spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def main():
    print("=" * 60)
    print("Step 1: Data Preprocessing and LDA Topic Modeling")
    print("=" * 60)
    
    # Step 1: Robust Data Loading
    print("\n[1/5] Loading data...")
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")
    
    try:
        df = pd.read_csv(INPUT_PATH, encoding='utf-8')
        print(f"✓ Successfully loaded {len(df)} rows")
        print(f"  Columns: {list(df.columns[:5])}... (and {len(df.columns)-5} more)")
    except UnicodeDecodeError:
        print("  Warning: UTF-8 encoding failed, trying latin-1...")
        df = pd.read_csv(INPUT_PATH, encoding='latin-1')
        print(f"✓ Successfully loaded {len(df)} rows with latin-1 encoding")
    
    # Step 2: Text Preprocessing
    print("\n[2/5] Preprocessing text...")
    
    # Create Daily_Digest by concatenating Top1-Top25
    print("  Creating Daily_Digest column...")
    top_columns = [f'Top{i}' for i in range(1, 26)]
    
    # Clean byte-string artifacts and concatenate
    daily_digests = []
    for idx, row in df.iterrows():
        headlines = []
        for col in top_columns:
            if col in df.columns:
                text = row[col]
                # Clean byte-string artifacts
                cleaned = clean_byte_string(text)
                if cleaned:
                    headlines.append(cleaned)
        
        # Join all headlines with space
        daily_digest = " ".join(headlines)
        daily_digests.append(daily_digest)
        
        if (idx + 1) % 500 == 0:
            print(f"    Processed {idx + 1}/{len(df)} rows...")
    
    df['Daily_Digest'] = daily_digests
    
    # Apply text preprocessing (remove non-alphabetic, lowercase, etc.)
    print("  Applying text cleaning (remove non-alphabetic, lowercase)...")
    df['Daily_Digest'] = df['Daily_Digest'].apply(preprocess_text)
    
    print(f"✓ Preprocessing complete. Sample digest length: {len(df['Daily_Digest'].iloc[0])} chars")
    
    # Step 3: LDA Topic Modeling
    print("\n[3/5] Training LDA model...")
    print("  Using CountVectorizer (max_features=5000, stop_words='english')...")
    
    # Create document-term matrix
    vectorizer = CountVectorizer(
        max_features=5000,
        stop_words='english',
        lowercase=False  # Already lowercased
    )
    
    # Fit and transform
    dtm = vectorizer.fit_transform(df['Daily_Digest'])
    print(f"  Document-Term Matrix shape: {dtm.shape}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Train LDA model
    print("  Training LDA (n_components=10, n_jobs=-1)...")
    lda = LatentDirichletAllocation(
        n_components=10,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    lda.fit(dtm)
    print("✓ LDA model trained successfully")
    
    # Get topic distributions for each document
    print("  Extracting topic distributions...")
    topic_distributions = lda.transform(dtm)
    
    # Add topic distribution columns to dataframe
    for i in range(10):
        df[f'Topic_{i+1}'] = topic_distributions[:, i]
    
    print(f"✓ Added 10 topic distribution columns")
    
    # Step 4: Output & Visualization
    print("\n[4/5] Extracting top keywords for each topic...")
    
    # Get feature names (vocabulary)
    feature_names = vectorizer.get_feature_names_out()
    
    # Print top 10 keywords for each topic
    print("\n" + "=" * 60)
    print("Top 10 Keywords for Each Topic:")
    print("=" * 60)
    
    for topic_idx in range(10):
        # Get top words for this topic
        topic_weights = lda.components_[topic_idx]
        top_indices = topic_weights.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        top_weights = [topic_weights[i] for i in top_indices]
        
        print(f"\nTopic {topic_idx + 1}:")
        for word, weight in zip(top_words, top_weights):
            print(f"  {word:20s} (weight: {weight:.4f})")
    
    # Step 5: Save results
    print("\n[5/5] Saving results...")
    
    # Select columns to save
    output_columns = ['Date', 'Label', 'Daily_Digest'] + [f'Topic_{i+1}' for i in range(10)]
    df_output = df[output_columns].copy()
    
    # Save to CSV
    df_output.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
    print(f"✓ Saved results to: {OUTPUT_PATH}")
    print(f"  Output shape: {df_output.shape}")
    print(f"  Columns: {list(df_output.columns)}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics:")
    print("=" * 60)
    print(f"Total documents: {len(df_output)}")
    print(f"Date range: {df_output['Date'].min()} to {df_output['Date'].max()}")
    print(f"Label distribution:")
    print(df_output['Label'].value_counts().sort_index())
    print(f"\nTopic distribution statistics:")
    topic_cols = [f'Topic_{i+1}' for i in range(10)]
    print(df_output[topic_cols].describe().T[['mean', 'std', 'min', 'max']])
    
    print("\n" + "=" * 60)
    print("✓ All steps completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()

