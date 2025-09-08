#!/usr/bin/env python3
"""
Hybrid Agent-Based Text Normalization for Music Industry Writer Data
Combines rule-based (for simple cases) with LLM agent + NER tool (for complex cases).
"""

import re
import pandas as pd
from typing import List, Optional, Dict, Any
import os
import warnings
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")

# LangChain and Pydantic imports
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import initialize_agent, AgentType
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from tqdm import tqdm

# Import existing normalizers
from rule_based_normalizer import RuleBasedTextNormalizer
from ner_based_normalizer import NERBasedTextNormalizer


class NormalizedWriters(BaseModel):
    """Output model for normalized writer names."""
    writers: List[str] = Field(description="List of cleaned writer names, person names only")


class NERProcessingTool(BaseTool):
    """Tool that uses NER-based normalization for complex text processing."""
    
    name: str = "ner_text_processor"
    description: str = """Use this tool for complex text normalization that requires advanced name entity recognition.
    This tool is best for cases with:
    - Mixed content with unknown placeholders like '<Unknown>/' or 'UNKNOWN WRITER'
    - Complex business entity patterns that need sophisticated filtering
    - Names in unusual formats or with special characters
    - Text where simple rule-based patterns might fail
    
    Input: Raw messy writer/composer text
    Output: Normalized text with only person names, separated by '/'
    """
    
    ner_normalizer: Any = Field(default=None, exclude=True)
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, 'ner_normalizer', NERBasedTextNormalizer())
    
    def _run(self, text: str) -> str:
        """Execute NER-based normalization."""
        try:
            return self.ner_normalizer.normalize_text(text)
        except Exception as e:
            return f"Error in NER processing: {e}"
    
    def _arun(self, text: str) -> str:
        """Async execution (not implemented)."""
        raise NotImplementedError("This tool does not support async execution.")


class AgentBasedTextNormalizer:
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gpt-5-mini"):
        """
        Initialize hybrid agent-based normalizer.
        """
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")

        # Initialize rule-based normalizer for simple cases
        self.rule_normalizer = RuleBasedTextNormalizer()
        
        # Initialize LLM for direct calls (avoid agent stop parameter issues)
        self.llm = ChatOpenAI(
            openai_api_key=api_key,
            model=model_name,
            temperature=0,
            max_tokens=500
        )
        
        # Initialize NER tool (optional - can be disabled)
        # self.ner_tool = NERProcessingTool()
        
        # Create prompt template for LLM
        self.llm_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert in music industry writer/composer text normalization. 
Your task is to extract only person names from messy input text, removing all business entities, publishers, and placeholders.

CRITICAL RULES:
1. Extract ONLY person names (writers, composers, artists, producers)
2. Remove publishers, labels, societies (Sony, Warner, BMI, ASCAP, Copyright Control, etc.)
3. Remove placeholders like 'Unknown Writer', 'Traditional', '#unknown#', '<Unknown>'
4. Reorder "Last, First" format to "First Last"
5. Use ONLY '/' as separator between names
6. Remove duplicates
7. If no valid names found, return empty string

For complex cases, you can use NER-based processing by calling the ner_text_processor tool.

Examples:
- "ZAIKS/Mariusz Duda/District 6 Music Publishing Ltd" → "Mariusz Duda"
- "<Unknown>/Wright, Justyce Kaseem" → "Justyce Kaseem Wright"
- "Mike Hoyer/JERRY CHESNUT/SONY/ATV MUSIC PUBLISHING" → "Mike Hoyer/JERRY CHESNUT"

Return only the final normalized result with person names separated by '/', or empty string if no valid names."""
            ),
            ("human", "Process this text: {input_text}")
        ])
        
        self.llm_chain = self.llm_prompt | self.llm
        
        # Business terms for complexity detection
        self.business_terms = {
            'copyright', 'control', 'publishing', 'music', 'ltd', 'limited',
            'inc', 'corp', 'corporation', 'sony', 'universal', 'warner',
            'bmg', 'emi', 'district', 'stamp', 'alligator', 'zaiks',
            'ascap', 'bmi', 'sesac', 'prs', 'gema'
        }
        
        # Complex patterns that suggest agent processing
        self.complex_patterns = [
            r'<unknown>',
            r'unknown\s*writer',
            r'#unknown#',
            r'traditional',
            r'\([^)]*(?:publishing|music|ltd|inc|corp)\b[^)]*\)',  # Business info in parentheses
            r'\b(?:ca|pa)\s+',  # Prefix patterns
            r'[^\x00-\x7F]+',  # Non-ASCII characters
            r'various\s*artists',
            r'public\s*domain'
        ]

    def is_simple_case(self, text: str) -> bool:
        """
        Simple rule-based check: Returns True if this is a straightforward case.
        Simple cases = clean person names separated by / or & with no business entities.
        """
        if not text or pd.isna(text):
            return True
        
        text_lower = text.lower().strip()
        
        # If contains any complex patterns, not simple
        for pattern in self.complex_patterns:
            if re.search(pattern, text_lower):
                return False
        
        # If contains any business terms, not simple
        for term in self.business_terms:
            if term in text_lower:
                return False
        
        # If has parenthetical content, not simple
        if '(' in text and ')' in text:
            return False
        
        # If has comma-separated names (needs reordering), not simple
        if re.search(r'[A-Za-z]+\s*,\s*[A-Za-z]+', text):
            return False
        
        # Check if all segments look like simple names
        segments = re.split(r'[/&]', text)
        clean_segments = [seg.strip() for seg in segments if seg.strip()]
        
        if not clean_segments:
            return True
            
        # All segments must look like simple person names
        return all(self._looks_like_simple_name(seg) for seg in clean_segments)
    
    def _looks_like_simple_name(self, text: str) -> bool:
        """Check if a segment looks like a simple person name."""
        text = text.strip()
        
        if len(text) < 2:
            return False
            
        # Should be mostly alphabetic
        if not any(c.isalpha() for c in text):
            return False
            
        # Should not contain numbers or special business indicators
        if re.search(r'\d', text) or any(term in text.lower() for term in ['ltd', 'inc', 'corp', 'publishing']):
            return False
            
        # Should be reasonable length for a name
        if len(text) > 50:
            return False
            
        return True

    def normalize_with_agent(self, raw_text: str) -> str:
        """Use LLM only for complex text processing."""
        
        try:
            # Direct LLM processing only
            response = self.llm_chain.invoke({"input_text": raw_text})
            result = response.content.strip() if hasattr(response, 'content') else str(response).strip()
            
            # Clean up the result
            if result:
                # Remove any explanatory text, keep only the final result
                if '\n' in result:
                    lines = result.split('\n')
                    # Look for the cleanest line (usually the last meaningful one)
                    for line in reversed(lines):
                        line = line.strip()
                        if line and not line.startswith(('The ', 'Result:', 'Final:', 'Output:', 'Answer:')):
                            result = line
                            break
                
                # Clean separators
                result = re.sub(r'\s*&\s*', '/', result)
                result = re.sub(r'/+', '/', result)
                result = result.strip('/')
                
                return result
            return ""
        except Exception as e:
            print(f"LLM error for '{raw_text}': {e}")
            return self.rule_normalizer.normalize_text(raw_text)

    def normalize_text(self, raw_text: str) -> str:
        """
        Main normalization function with clean flow:
        1. Simple rule check → rule-based processing
        2. Complex cases → LLM with NER tool available
        """
        if not raw_text or pd.isna(raw_text):
            return ""
        
        # Step 1: Simple rule-based check
        if self.is_simple_case(raw_text):
            # Fast rule-based processing for simple cases
            return self.rule_normalizer.normalize_text(raw_text)
        else:
            # Step 2: Complex cases go to LLM (with NER tool available)
            result = self.normalize_with_agent(raw_text)
            
            # Fallback to rule-based if LLM fails completely
            if not result or len(result.strip()) == 0:
                result = self.rule_normalizer.normalize_text(raw_text)
            
            return result


def test_agent_normalizer():
    """Test the agent normalizer with sample data."""
    normalizer = AgentBasedTextNormalizer()
    
    test_cases = [
        # Simple cases (should use rule-based)
        "Jordan Riley/Adam Argyle/Martin Brammer",
        "John Smith & Jane Doe",
        
        # Complex cases (should use agent + NER tool)
        "<Unknown>/Wright, Justyce Kaseem", 
        "Pixouu/Abdou Gambetta/Copyright Control",
        "Mike Hoyer/JERRY CHESNUT/SONY/ATV MUSIC PUBLISHING (UK) LIMITED",
        "UNKNOWN WRITER (999990)",
        "Ferhan C/Aaron Tyler/Blue Stamp Music",
        "Traditional",
        "ZAIKS/Mariusz Duda/District 6 Music Publishing Ltd",
        "DJ PALEMBANG/Copyright Control",
        "CA MAZUR FABIAN/PA FABIAN MAZUR & UNKWN",
        "Day & Murray (Bowles, Gaudet, Middleton & Shanahan)"
    ]
    
    print("Agent-Based Normalizer Test Results:")
    print("=" * 60)
    
    for test_case in test_cases:
        is_simple = normalizer.is_simple_case(test_case)
        approach = "rule-based" if is_simple else "LLM-only"
        result = normalizer.normalize_text(test_case)
        print(f"Raw: {test_case}")
        print(f"Approach: {approach}")
        print(f"Clean: {result}")
        print("-" * 40)


def process_dataset(csv_file_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Process entire dataset and return results."""
    normalizer = AgentBasedTextNormalizer()
    
    # Load dataset
    df = pd.read_csv(csv_file_path)
    
    if max_rows:
        print(f"Processing first {max_rows} rows for testing...")
        df = df.head(max_rows)
    
    print(f"Processing {len(df)} rows with Agent-Based approach...")
    
    # Apply normalization with progress bar
    results = []
    approaches = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        raw_text = row['raw_comp_writers_text']
        is_simple = normalizer.is_simple_case(raw_text)
        approach = "rule-based" if is_simple else "LLM-only"
        result = normalizer.normalize_text(raw_text)
        
        results.append(result)
        approaches.append(approach)
    
    df['PREDICTED_CLEAN'] = results
    df['APPROACH'] = approaches
    
    # Calculate accuracy
    df['EXACT_MATCH'] = df['CLEAN_TEXT'].fillna('') == df['PREDICTED_CLEAN']
    accuracy = df['EXACT_MATCH'].mean()
    
    # Show approach distribution
    approach_dist = df['APPROACH'].value_counts()
    print(f"\nApproach Distribution:")
    print(approach_dist)
    print(f"\nOverall Accuracy: {accuracy:.3f}")
    
    # Show accuracy by approach
    print("\nAccuracy by Approach:")
    for approach in ['rule-based', 'LLM-only']:
        subset = df[df['APPROACH'] == approach]
        if len(subset) > 0:
            acc = subset['EXACT_MATCH'].mean()
            print(f"{approach}: {acc:.3f} ({len(subset)} cases)")
    
    # Show examples
    print("\nSample Results:")
    for idx, row in df.head(4).iterrows():
        print(f"Raw: {row['raw_comp_writers_text']}")
        print(f"Expected: {row['CLEAN_TEXT']}")
        print(f"Predicted: {row['PREDICTED_CLEAN']}")
        print(f"Approach: {row['APPROACH']}")
        print(f"Match: {row['EXACT_MATCH']}")
        print("-" * 50)
    
    # Save results
    output_file = 'agent_based_results.csv'
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")
    
    return df


if __name__ == "__main__":
    # Test the normalizer first
    print("Testing Agent-Based Normalizer...")
    # test_agent_normalizer()
    
    print("\n" + "="*60 + "\n")
    
    # Process dataset - update this path to your actual CSV file
    try:
        df_results = process_dataset('normalization_assesment_dataset_10k.csv', max_rows=5)  # Test with 50 rows first
    except FileNotFoundError:
        print("Dataset file not found. Please update the file path in the script.")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have set OPENAI_API_KEY and installed required packages:")
        print("pip install langchain langchain-openai openai python-dotenv")