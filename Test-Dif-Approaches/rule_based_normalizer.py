#!/usr/bin/env python3
"""
Approach 1: Rule-Based Text Normalization for Music Industry Writer Data
Uses regex patterns and known entity patterns to clean composer/writer text.
"""

import re
import pandas as pd
from typing import List, Optional
from tqdm import tqdm

class RuleBasedTextNormalizer:
    def __init__(self):
        # Define patterns for non-writer entities to remove
        self.publisher_patterns = [
            r'\b(?:copyright\s+control|publishing|music|ltd|limited|inc|corp|corporation)\b',
            r'\b(?:sony|universal|warner|bmg|emi)\b',
            r'\b(?:district\s+\d+|blue\s+stamp|musicAlligator)\b',
            r'\b(?:zaiks|ascap|bmi|sesac|prs|gema)\b'
        ]
        
        # Patterns for unknown/placeholder entries
        self.unknown_patterns = [
            r'^unknown\s*writer.*$',
            r'^#unknown#$',
            r'^traditional$',
            r'^\s*$',
            r'^<unknown>',
            r'^\d+$',  # Pure numbers
            r'^fo\s+man$'  # Specific case from dataset
        ]
        
        # Patterns for likely person names (basic heuristics)
        self.name_indicators = [
            r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',  # First Last
            r'\b[A-Z]\.\s*[A-Z][a-z]+\b',      # F. Last
            r'\b[A-Z][a-z]+\s+[A-Z]\.\s*[A-Z][a-z]+\b'  # First M. Last
        ]
    
    def clean_separators(self, text: str) -> str:
        """Standardize separators to forward slash."""
        # Replace & with /
        text = re.sub(r'\s*&\s*', '/', text)
        # Remove quotes
        text = re.sub(r'["\']', '', text)
        # Clean up multiple slashes
        text = re.sub(r'/+', '/', text)
        return text.strip()
    
    def is_publisher_entity(self, segment: str) -> bool:
        """Check if segment contains publisher/label terms."""
        segment_lower = segment.lower().strip()
        
        for pattern in self.publisher_patterns:
            if re.search(pattern, segment_lower, re.IGNORECASE):
                return True
        return False
    
    def is_unknown_placeholder(self, segment: str) -> bool:
        """Check if segment is an unknown/placeholder entry."""
        segment_clean = segment.strip().lower()
        
        for pattern in self.unknown_patterns:
            if re.match(pattern, segment_clean, re.IGNORECASE):
                return True
        return False
    
    def is_likely_person_name(self, segment: str) -> bool:
        """Basic heuristic to identify if segment looks like a person name."""
        segment = segment.strip()
        
        # Check for obvious non-names
        if self.is_publisher_entity(segment) or self.is_unknown_placeholder(segment):
            return False
        
        # Check for parenthetical expressions (often performance info)
        if '(' in segment and ')' in segment:
            return False
        
        # Very short segments unlikely to be full names
        if len(segment) < 3:
            return False
        
        # Contains numbers (likely IDs or codes)
        if re.search(r'\d', segment):
            return False
        
        # Basic name pattern matching
        for pattern in self.name_indicators:
            if re.search(pattern, segment):
                return True
        
        # Single word names (stage names, etc.)
        if len(segment.split()) == 1 and segment.isalpha():
            return True
        
        # Multi-word without obvious business indicators
        words = segment.split()
        if len(words) >= 2 and all(word.replace('-', '').replace("'", "").isalpha() for word in words):
            return True
        
        return False
    
    def reorder_name_if_needed(self, name: str) -> str:
        """Attempt to reorder last, first format to first last."""
        name = name.strip()
        
        # Check if it might be "Last, First" format
        if ',' in name and not '/' in name:
            parts = name.split(',')
            if len(parts) == 2:
                last_part = parts[0].strip()
                first_part = parts[1].strip()
                
                # Simple heuristic: if first part looks like surname and second like given name
                if (len(last_part.split()) == 1 and len(first_part.split()) >= 1):
                    return f"{first_part} {last_part}"
        
        return name
    
    def normalize_text(self, raw_text: str) -> str:
        """Main normalization function."""
        if not raw_text or pd.isna(raw_text):
            return ""
        
        # Clean separators first
        text = self.clean_separators(raw_text)
        
        # Split by main separator (/)
        segments = [seg.strip() for seg in text.split('/') if seg.strip()]
        
        # Filter segments
        person_names = []
        for segment in segments:
            segment = segment.strip()
            
            if not segment:
                continue
                
            # Skip if it's a known non-writer entity
            if self.is_unknown_placeholder(segment) or self.is_publisher_entity(segment):
                continue
            
            # If it looks like a person name, process it
            if self.is_likely_person_name(segment):
                # Attempt name reordering
                processed_name = self.reorder_name_if_needed(segment)
                person_names.append(processed_name)
        
        # Join and return
        result = '/'.join(person_names)
        return result.strip()

def test_normalizer():
    """Test the normalizer with sample data."""
    normalizer = RuleBasedTextNormalizer()
    
    test_cases = [
        "Jordan Riley/Adam Argyle/Martin Brammer",
        "<Unknown>/Wright, Justyce Kaseem", 
        "Pixouu/Abdou Gambetta/Copyright Control",
        "Mike Hoyer/JERRY CHESNUT/SONY/ATV MUSIC PUBLISHING (UK) LIMITED",
        "UNKNOWN WRITER (999990)",
        "Ferhan C/Aaron Tyler/Blue Stamp Music",
        "Lavel Jackson & Demarcus Ford",
        "Traditional",
        "ZAIKS/Mariusz Duda/District 6 Music Publishing Ltd",
        "DJ PALEMBANG/Copyright Control"
    ]
    
    print("Rule-Based Normalizer Test Results:")
    print("=" * 50)
    
    for test_case in test_cases:
        result = normalizer.normalize_text(test_case)
        print(f"Raw: {test_case}")
        print(f"Clean: {result}")
        print("-" * 30)

def process_dataset(csv_file_path: str) -> pd.DataFrame:
    """Process entire dataset and return results."""
    normalizer = RuleBasedTextNormalizer()
    
    # Load dataset
    df = pd.read_csv(csv_file_path)
    
    # Apply normalization
    df['PREDICTED_CLEAN'] = df['raw_comp_writers_text'].apply(normalizer.normalize_text)
    
    # Calculate accuracy (exact match)
    df['EXACT_MATCH'] = df['CLEAN_TEXT'].fillna('') == df['PREDICTED_CLEAN']
    accuracy = df['EXACT_MATCH'].mean()
    
    print(f"Rule-Based Approach Accuracy: {accuracy:.3f}")
    
    # Show some examples
    print("\nSample Results:")
    for idx, row in df.head(8).iterrows():
        print(f"Raw: {row['raw_comp_writers_text']}")
        print(f"Expected: {row['CLEAN_TEXT']}")
        print(f"Predicted: {row['PREDICTED_CLEAN']}")
        print(f"Match: {row['EXACT_MATCH']}")
        print("-" * 40)
    
    print(f"Rule-Based Approach Accuracy: {accuracy:.3f}")
    return df

if __name__ == "__main__":
    # Run tests
    # test_normalizer()
    
    # Process dataset - update this path to your actual CSV file
    try:
        df_results = process_dataset('normalization_assesment_dataset_10k.csv')  # Change this to your actual file path
    except FileNotFoundError:
        print("Dataset file not found. Please update the file path in the script.")
        print("Example: df_results = process_dataset('data/music_writers.csv')")
