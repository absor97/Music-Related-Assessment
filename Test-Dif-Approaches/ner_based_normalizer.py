#!/usr/bin/env python3
"""
Approach 2: NER-Based Text Normalization for Music Industry Writer Data
Uses spaCy NER and HuggingFace transformers to identify person names.
"""

import re
import pandas as pd
import spacy
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from typing import List, Optional, Tuple
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings("ignore")

class NERBasedTextNormalizer:
    def __init__(self):
        # Load spaCy model
        try:
            self.nlp = None

            self.nlp = spacy.load("en_core_web_lg")
        except OSError:
            print("Please install spaCy English model: python -m spacy download en_core_web_lg")
            self.nlp = None
        
        # Load HuggingFace NER pipeline
        try:
            self.hf_ner = pipeline(
                "ner", 
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                aggregation_strategy="simple"
            )
        except Exception as e:
            print(f"Could not load HuggingFace model: {e}")
            self.hf_ner = None
        
        # Publisher/label terms for filtering
        self.business_terms = {
            'copyright', 'control', 'publishing', 'music', 'ltd', 'limited', 
            'inc', 'corp', 'corporation', 'sony', 'universal', 'warner', 
            'bmg', 'emi', 'district', 'stamp', 'musicAlligator', 'zaiks',
            'ascap', 'bmi', 'sesac', 'prs', 'gema'
        }
        
        # Unknown patterns
        self.unknown_patterns = [
            r'^unknown\s*writer.*$',
            r'^#unknown#$',
            r'^traditional$',
            r'^\s*$',
            r'^<unknown>',
            r'^\d+$'
        ]
    
    def clean_separators(self, text: str) -> str:
        """Standardize separators."""
        text = re.sub(r'\s*&\s*', '/', text)
        text = re.sub(r'["\']', '', text)
        text = re.sub(r'/+', '/', text)
        return text.strip()
    
    def is_unknown_placeholder(self, segment: str) -> bool:
        """Check if segment is unknown/placeholder."""
        segment_clean = segment.strip().lower()
        for pattern in self.unknown_patterns:
            if re.match(pattern, segment_clean, re.IGNORECASE):
                return True
        return False
    
    def contains_business_terms(self, text: str) -> bool:
        """Check if text contains business/publisher terms."""
        text_lower = text.lower()
        for term in self.business_terms:
            if term in text_lower:
                return True
        return False
    
    def extract_persons_spacy(self, text: str) -> List[str]:
        """Extract person names using spaCy NER."""
        if not self.nlp:
            return []
        
        doc = self.nlp(text)
        persons = []
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                person_text = ent.text.strip()
                # Additional validation
                if (len(person_text) > 2 and 
                    not self.contains_business_terms(person_text) and
                    not self.is_unknown_placeholder(person_text)):
                    persons.append(person_text)
        
        return persons
    
    def extract_persons_huggingface(self, text: str) -> List[str]:
        """Extract person names using HuggingFace NER."""
        if not self.hf_ner:
            return []
        
        try:
            results = self.hf_ner(text)
            persons = []
            
            for entity in results:
                if entity['entity_group'] == 'PER' and entity['score'] > 0.8:
                    person_text = entity['word'].strip()
                    # Additional validation
                    if (len(person_text) > 2 and 
                        not self.contains_business_terms(person_text) and
                        not self.is_unknown_placeholder(person_text)):
                        persons.append(person_text)
            
            return persons
        except Exception as e:
            print(f"HuggingFace NER error: {e}")
            return []
    
    def segment_based_ner(self, text: str) -> List[str]:
        """Apply NER to individual segments and combine results."""
        # Clean and split
        text = self.clean_separators(text)
        segments = [seg.strip() for seg in text.split('/') if seg.strip()]
        
        all_persons = []
        
        for segment in tqdm(segments):
            if self.is_unknown_placeholder(segment):
                continue
            
            # Apply both NER methods
            spacy_persons = self.extract_persons_spacy(segment)
            hf_persons = self.extract_persons_huggingface(segment)
            
            # If either method finds persons, use those
            if spacy_persons or hf_persons:
                # Combine and deduplicate
                combined = list(set(spacy_persons + hf_persons))
                all_persons.extend(combined)
            else:
                # Fallback: check if segment looks like a name using simple rules
                if self.looks_like_person_name(segment):
                    all_persons.append(segment)
        
        # Remove duplicates while preserving order
        seen = set()
        result = []
        for person in all_persons:
            if person not in seen:
                seen.add(person)
                result.append(person)
        
        return result
    
    def looks_like_person_name(self, text: str) -> bool:
        """Simple fallback to identify potential person names."""
        text = text.strip()
        
        # Skip if contains business terms
        if self.contains_business_terms(text):
            return False
        
        # Skip if unknown
        if self.is_unknown_placeholder(text):
            return False
        
        # Skip if contains parentheses (often performance info)
        if '(' in text and ')' in text:
            return False
        
        # Skip if contains numbers
        if re.search(r'\d', text):
            return False
        
        # Must be at least somewhat alphabetic
        if not any(c.isalpha() for c in text):
            return False
        
        # Simple patterns for names
        words = text.split()
        if len(words) == 1:
            # Single word name (stage name)
            return text.isalpha() and len(text) > 2
        elif len(words) >= 2:
            # Multi-word name
            return all(word.replace('-', '').replace("'", "").isalpha() for word in words)
        
        return False
    
    def reorder_name_if_needed(self, name: str) -> str:
        """Handle last, first format."""
        name = name.strip()
        
        if ',' in name and not '/' in name:
            parts = name.split(',')
            if len(parts) == 2:
                last_part = parts[0].strip()
                first_part = parts[1].strip()
                if len(last_part.split()) == 1 and len(first_part.split()) >= 1:
                    return f"{first_part} {last_part}"
        
        return name
    
    def normalize_text(self, raw_text: str) -> str:
        """Main normalization function using NER."""
        if not raw_text or pd.isna(raw_text):
            return ""
        
        # Extract persons using NER
        persons = self.segment_based_ner(raw_text)
        
        # Process each person name
        processed_persons = []
        for person in persons:
            processed_name = self.reorder_name_if_needed(person)
            processed_persons.append(processed_name)
        
        return '/'.join(processed_persons)

def test_ner_normalizer():
    """Test the NER normalizer with sample data."""
    normalizer = NERBasedTextNormalizer()
    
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
    
    print("NER-Based Normalizer Test Results:")
    print("=" * 50)
    
    for test_case in test_cases:
        result = normalizer.normalize_text(test_case)
        print(f"Raw: {test_case}")
        print(f"Clean: {result}")
        print("-" * 30)

def process_dataset(csv_file_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Process entire dataset and return results."""
    normalizer = NERBasedTextNormalizer()
    
    # Load dataset
    df = pd.read_csv(csv_file_path)
    if max_rows:
        print(f"Processing the first {max_rows} rows.")
        df_to_process = df.head(max_rows).copy()
    else:
        print(f"Processing all {len(df)} rows.")
        df_to_process = df.copy()

    
    # Apply normalization
    df_to_process['PREDICTED_CLEAN'] = df_to_process['raw_comp_writers_text'].apply(normalizer.normalize_text)
    
    # Calculate accuracy
    df_to_process['EXACT_MATCH'] = df_to_process['CLEAN_TEXT'].fillna('') == df_to_process['PREDICTED_CLEAN']
    accuracy = df_to_process['EXACT_MATCH'].mean()
    
    print(f"NER-Based Approach Accuracy: {accuracy:.3f}")
    
    # Show examples
    print("\nSample Results:")
    for idx, row in df_to_process.head(10).iterrows():
        print(f"Raw: {row['raw_comp_writers_text']}")
        print(f"Expected: {row['CLEAN_TEXT']}")
        print(f"Predicted: {row['PREDICTED_CLEAN']}")
        print(f"Match: {row['EXACT_MATCH']}")
        print("-" * 40)
    
    print(f"NER-Based Approach Accuracy: {accuracy:.3f}")

    return df_to_process

if __name__ == "__main__":
    # Install required packages first:
    # pip install spacy transformers torch tqdm
    # python -m spacy download en_core_web_sm
    
    # test_ner_normalizer()
    
    # Process dataset - update this path to your actual CSV file
    CSV_FILE_PATH = 'normalization_assesment_dataset_10k.csv'
    try:
        if os.path.exists(CSV_FILE_PATH):
            # Process a small sample (e.g., 12 rows) to match your provided example.
            # To process the full file, remove the max_rows argument or set it to None.
            df_results = process_dataset(CSV_FILE_PATH, max_rows=5)
        else:
            print(f"\nDataset file not found: {CSV_FILE_PATH}")
            print("Please update the CSV_FILE_PATH variable in the script.")
    except Exception as e:
        print(f"\nAn error occurred during dataset processing: {e}")