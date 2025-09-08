#!/usr/bin/env python3
"""
Comparison Script for Music Writer Text Normalization
Compares performance of Rule-Based, NER-Based, and LLM-Based approaches.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import time
import os
import warnings
from tqdm import tqdm
warnings.filterwarnings("ignore")

# Import the three normalizer classes from separate files
from rule_based_normalizer import RuleBasedTextNormalizer
from ner_based_normalizer import NERBasedTextNormalizer  
from llm_based_normalizer import LLMBasedTextNormalizer

# Remove the mock classes since we're using real ones
# Mock classes removed - using actual implementations from separate files

def calculate_metrics(expected: List[str], predicted: List[str]) -> Dict[str, float]:
    """Calculate various accuracy metrics."""
    
    # Exact match accuracy
    exact_matches = sum(1 for e, p in zip(expected, predicted) if e == p)
    exact_accuracy = exact_matches / len(expected) if expected else 0
    
    # Token-level metrics (treating each name as a token)
    total_expected_tokens = 0
    total_predicted_tokens = 0
    correct_tokens = 0
    
    for e, p in zip(expected, predicted):
        e_tokens = set(e.split('/')) if e else set()
        p_tokens = set(p.split('/')) if p else set()
        
        total_expected_tokens += len(e_tokens)
        total_predicted_tokens += len(p_tokens)
        correct_tokens += len(e_tokens.intersection(p_tokens))
    
    precision = correct_tokens / total_predicted_tokens if total_predicted_tokens > 0 else 0
    recall = correct_tokens / total_expected_tokens if total_expected_tokens > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'exact_accuracy': exact_accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'exact_matches': exact_matches,
        'total_samples': len(expected)
    }

def run_comparison(data: pd.DataFrame) -> Dict[str, Dict]:
    """Run all three approaches and compare results."""
    
    print("Initializing normalizers...")
    rule_normalizer = RuleBasedTextNormalizer()
    ner_normalizer = NERBasedTextNormalizer()
    llm_normalizer = LLMBasedTextNormalizer()
    
    approaches = {
        'Rule-Based': rule_normalizer,
        'NER-Based': ner_normalizer,
        'LLM-Based': llm_normalizer
    }
    
    results = {}
    
    for approach_name, normalizer in approaches.items():
        print(f"\\nRunning {approach_name} approach...")
        
        start_time = time.time()
        
        # Apply normalization with progress bar
        predictions = []
        for idx, row in tqdm(data.iterrows(), total=len(data), desc=f"Processing {approach_name}"):
            raw_text = row['raw_comp_writers_text']
            prediction = normalizer.normalize_text(raw_text)
            predictions.append(prediction)
        
        end_time = time.time()
        
        # Calculate metrics
        expected = data['CLEAN_TEXT'].fillna('').tolist()
        metrics = calculate_metrics(expected, predictions)
        metrics['processing_time'] = end_time - start_time
        metrics['time_per_sample'] = metrics['processing_time'] / len(data)
        
        results[approach_name] = {
            'metrics': metrics,
            'predictions': predictions
        }
        
        print(f"{approach_name} Results:")
        print(f"  Exact Accuracy: {metrics['exact_accuracy']:.3f}")
        print(f"  F1 Score: {metrics['f1_score']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  Processing Time: {metrics['processing_time']:.2f}s")
    
    return results

def create_comparison_dataframe(data: pd.DataFrame, results: Dict) -> pd.DataFrame:
    """Create detailed comparison dataframe."""
    
    comparison_df = data[['raw_comp_writers_text', 'CLEAN_TEXT']].copy()
    
    for approach_name, result_data in results.items():
        comparison_df[f'{approach_name}_prediction'] = result_data['predictions']
        comparison_df[f'{approach_name}_correct'] = (
            comparison_df['CLEAN_TEXT'].fillna('') == 
            comparison_df[f'{approach_name}_prediction']
        )
    
    return comparison_df

def analyze_error_patterns(comparison_df: pd.DataFrame, approaches: List[str]) -> None:
    """Analyze common error patterns across approaches."""
    
    print("\\n" + "="*60)
    print("ERROR PATTERN ANALYSIS")
    print("="*60)
    
    # Cases where all methods fail
    all_wrong = comparison_df[
        comparison_df[[f'{app}_correct' for app in approaches]].sum(axis=1) == 0
    ]
    
    print(f"\\nCases where ALL methods fail ({len(all_wrong)} cases):")
    for idx, row in all_wrong.head(5).iterrows():
        print(f"Raw: {row['raw_comp_writers_text']}")
        print(f"Expected: {row['CLEAN_TEXT']}")
        for app in approaches:
            print(f"{app}: {row[f'{app}_prediction']}")
        print("-" * 40)
    
    # Cases where only one method succeeds
    for approach in approaches:
        only_this_correct = comparison_df[
            comparison_df[f'{approach}_correct'] & 
            ~comparison_df[[f'{app}_correct' for app in approaches if app != approach]].any(axis=1)
        ]
        
        print(f"\\nCases where only {approach} succeeds ({len(only_this_correct)} cases):")
        for idx, row in only_this_correct.head(3).iterrows():
            print(f"Raw: {row['raw_comp_writers_text']}")
            print(f"Expected: {row['CLEAN_TEXT']}")
            print(f"{approach}: {row[f'{approach}_prediction']} ✓")
            for app in approaches:
                if app != approach:
                    print(f"{app}: {row[f'{app}_prediction']} ✗")
            print("-" * 40)

def create_sample_dataset() -> pd.DataFrame:
    """Create sample dataset for testing."""
    
    sample_data = [
        ("Jordan Riley/Adam Argyle/Martin Brammer", "Jordan Riley/Adam Argyle/Martin Brammer"),
        ("Martin Hygård", "Martin Hygård"),
        ("<Unknown>/Wright, Justyce Kaseem", "Justyce Kaseem Wright"),
        ("Mendel Brikman", ""),
        ("Alvin Lee", "Alvin Lee"),
        ("Haddag Samir/MusicAlligator", "Haddag Samir"),
        ("UNKNOWN WRITER (999990)", ""),
        ("Ferhan C/Aaron Tyler/Blue Stamp Music", "Ferhan C/Aaron Tyler"),
        ("Lavel Jackson & Demarcus Ford", "Lavel Jackson/Demarcus Ford"),
        ("Traditional", ""),
        ("ZAIKS/Mariusz Duda/District 6 Music Publishing Ltd", "Mariusz Duda"),
        ("Mike Hoyer/JERRY CHESNUT/SONY/ATV MUSIC PUBLISHING", "JERRY CHESNUT/Mike Hoyer"),
        ("DJ PALEMBANG/Copyright Control", "DJ PALEMBANG"),
        ("Pixouu/Abdou Gambetta/Copyright Control", "Pixouu/Abdou Gambetta"),
        ("Antonio Short & Alexander Thai", "Antonio Short/Alexander Thai")
    ]
    
    return pd.DataFrame(sample_data, columns=['raw_comp_writers_text', 'CLEAN_TEXT'])

def main(sample_size: int = 200):
    """Main comparison function."""
    
    print("Music Writer Text Normalization - Approach Comparison")
    print("="*60)
    
    # Load dataset - try to load the actual dataset first
    try:
        # Load the actual dataset
        data = pd.read_csv('normalization_assesment_dataset_10k.csv')
        print(f"Loaded dataset with {len(data)} samples")
        
        # Take only first sample_size rows
        data = data.head(sample_size)
        print(f"Using first {len(data)} samples for comparison")
        
    except FileNotFoundError:
        print("Dataset file not found, using sample data")
        # For demo, use sample data
        data = create_sample_dataset()
        if len(data) > sample_size:
            data = data.head(sample_size)
    
    print(f"\\nProcessing {len(data)} samples")
    
    # Run comparison
    results = run_comparison(data)
    
    # Create detailed comparison
    comparison_df = create_comparison_dataframe(data, results)
    
    # Print summary table
    print("\\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60)
    
    summary_data = []
    for approach_name, result_data in results.items():
        metrics = result_data['metrics']
        summary_data.append([
            approach_name,
            f"{metrics['exact_accuracy']:.3f}",
            f"{metrics['f1_score']:.3f}",
            f"{metrics['precision']:.3f}",
            f"{metrics['recall']:.3f}",
            f"{metrics['processing_time']:.2f}s"
        ])
    
    summary_df = pd.DataFrame(summary_data, columns=[
        'Approach', 'Exact Accuracy', 'F1 Score', 'Precision', 'Recall', 'Time'
    ])
    print(summary_df.to_string(index=False))
    
    # Analyze error patterns
    approaches = list(results.keys())
    analyze_error_patterns(comparison_df, approaches)
    
    # Save results
    comparison_df.to_csv('all_approaches_comparison.csv', index=False)
    print(f"\\nDetailed comparison results saved to 'all_approaches_comparison.csv'")
    
    # Save summary metrics
    summary_df.to_csv('summary_metrics.csv', index=False)
    print(f"Summary metrics saved to 'summary_metrics.csv'")
    
    return results, comparison_df

if __name__ == "__main__":
    results, comparison_df = main(sample_size=300)
