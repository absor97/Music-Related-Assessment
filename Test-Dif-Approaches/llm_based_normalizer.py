#!/usr/bin/env python3
"""
Approach 3: LLM-Based Text Normalization for Music Industry Writer Data
Uses LangChain LCEL with ChatOpenAI and structured output for intelligent text normalization.
"""

import re
import pandas as pd
from typing import List, Optional
import os
import warnings
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


warnings.filterwarnings("ignore")

# --- Modern LangChain and Pydantic Imports ---
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from tqdm import tqdm


class NormalizedWriters(BaseModel):
    """Output model for normalized writer names."""
    writers: List[str] = Field(description="List of cleaned writer names, person names only")


class LLMBasedTextNormalizer:
    def __init__(self, api_key: Optional[str] = None, model_name: str = "gpt-5-mini"):
        """
        Initialize LLM normalizer.
        """
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OpenAI API key not found. Ensure it is set in your .env file as OPENAI_API_KEY.")

        self.llm = ChatOpenAI(
            openai_api_key=api_key,
            model=model_name,
            temperature=0,
            max_tokens=200
        )

        self.llm_structured = self.llm.with_structured_output(NormalizedWriters)
        self._create_prompts()

        self.business_terms = {
            'copyright', 'control', 'publishing', 'music', 'ltd', 'limited',
            'inc', 'corp', 'corporation', 'sony', 'universal', 'warner',
            'bmg', 'emi', 'district', 'stamp', 'alligator', 'zaiks',
            'ascap', 'bmi', 'sesac', 'prs', 'gema'
        }

    def _create_prompts(self):
        """Create prompt templates for different normalization tasks."""
        self.normalization_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert linguist specializing in the normalization of noisy music metadata.
        Your task is to parse raw, messy writer/composer text and extract a clean, normalized list of unique person names.

        ### INSTRUCTIONS
        1.  **Extract Person Names Only**: Your primary goal is to identify and extract the full names of people (writers, composers, artists). Stage names (e.g., "The Alchemist"), single names ("Sting"), and names with initials are all valid.
        2.  **Standardize Separators**: The input text uses various separators like `/`, `,`, `&`, and `;`. Treat all of them as delimiters. The final output MUST use only `/` as the separator, with no spaces around it (e.g., "Name1/Name2").
        3.  **Remove Organizations & Publishers**: Eliminate all business entities, publishers, labels, and societies. Examples to remove include "Copyright Control", "Music Publishing", "Sony/ATV", "BMI", "ASCAP", "PRS", "GEMA", "ZAIKS", "Warner Chappell", "Productions", "Publishing", "Ltd", "Inc".
        4.  **Remove Placeholders & Junk**: Delete common placeholders and non-name text. Examples to remove include "Unknown Writer", "Traditional", "Public Domain", "#unknown#", "<Unknown>", "Anonymous", "Various Artists", "WRITER UNKNOWN", numbers-only strings (e.g., "0"), and meaningless characters.
        5.  **Reorder "Last, First" Names**: This is a critical rule. You MUST reorder names from the `Last, First Middle` format to `First Middle Last`. For example, "Ross, James" becomes "James Ross". Do NOT split them into "Ross/James".
        6.  **Clean Parenthetical Text**:
            - If parentheses `()` contain additional valid person names, extract and integrate them into the main list.
            - If they contain publishers, societies, ID codes, or other non-name metadata, remove the entire parenthetical block.
        7.  **Strip Prefixes**: Remove common metadata prefixes like `CA ` and `PA ` (note the required trailing space).
        8.  **Handle Scripts & Accents**: Preserve all accents and diacritics on Latin characters (e.g., `José`, `Tú Nhi`). Remove any names written entirely in non-Latin scripts (e.g., Korean, Japanese, Cyrillic).
        9.  **Deduplicate**: Ensure the final list contains only unique names. If a name appears multiple times in the raw text, it must only appear once in the clean output.
        10. **Empty Output**: If the cleaning process results in no valid names, output a completely empty string.

        ### EXAMPLES

        # Removing publishers and placeholders
        RAW: "ZAIKS/Mariusz Duda/District 6 Music Publishing Ltd"
        CLEAN: "Mariusz Duda"

        # Handling complex separators, multiple "Last, First" names, and reordering
        RAW: "Sinead Harnett, Kathleen Brien & Ross, James"
        CLEAN: "Sinead Harnett/Kathleen Brien/James Ross"

        # Extracting names from parentheses
        RAW: "Day & Murray (Bowles, Gaudet, Middleton & Shanahan)"
        CLEAN: "Day/Murray/Bowles/Gaudet/Middleton/Shanahan"

        # Removing placeholders and junk from parentheses
        RAW: "John Lennon & Paul McCartney (Sony/ATV Music)"
        CLEAN: "John Lennon/Paul McCartney"
        
        # Stripping prefixes and handling deduplication
        RAW: "CA MAZUR FABIAN/PA FABIAN MAZUR & UNKWN"
        CLEAN: "FABIAN MAZUR"

        # Handling non-Latin scripts
        RAW: "Ken/혁/IVeR/RAVI"
        CLEAN: "Ken/RAVI"

        # Removing "Various Artists" and other junk
        RAW: "Adam Pék/Cory James/Various Artists/Copyright Control (PRS)/Nick Sinna"
        CLEAN: "Adam Pék/Cory James/Nick Sinna"

        # Deduplication of repeated names
        RAW: "RADO,RADO,RADO,JEON GOON,RADO,FLYT,FLYT"
        CLEAN: "RADO/JEON GOON/FLYT"
        
        # Correct reordering of a single "Last, First" name and removing junk
        RAW: "<Unknown>/Roth, Andrew"
        CLEAN: "Andrew Roth"
        
        # Returning empty for only invalid inputs
        RAW: "Traditional/Public Domain"
        CLEAN: ""

        Now, normalize the following:
        """
            ),
            ("human", "RAW: {input_text}\nCLEAN:")
        ])
        self.normalization_chain = self.normalization_prompt | self.llm_structured

    def clean_separators(self, text: str) -> str:
        """Basic separator cleaning."""
        text = re.sub(r'\s*&\s*', '/', text)
        text = re.sub(r'["\']', '', text)
        text = re.sub(r'/+', '/', text)
        return text.strip()

    def fallback_rule_based_clean(self, text: str) -> str:
        """Fallback rule-based cleaning if LLM fails."""
        if not text or pd.isna(text):
            return ""
        text = self.clean_separators(text)
        segments = [seg.strip() for seg in text.split('/') if seg.strip()]
        clean_segments = []
        for segment in segments:
            segment_lower = segment.lower()
            if (re.match(r'^unknown\s*writer', segment_lower) or
                re.match(r'^#unknown#$', segment_lower) or
                re.match(r'^traditional$', segment_lower) or
                re.match(r'^\s*$', segment_lower) or
                re.match(r'^\d+$', segment) or
                any(term in segment_lower for term in self.business_terms)):
                continue
            if '(' in segment and ')' in segment:
                continue
            if len(segment) > 2 and any(c.isalpha() for c in segment):
                if ',' in segment:
                    parts = [p.strip() for p in segment.split(',', 1)]
                    if len(parts) == 2:
                        segment = f"{parts[1]} {parts[0]}".strip()
                clean_segments.append(segment)
        return '/'.join(clean_segments)

    def normalize_with_llm(self, raw_text: str) -> str:
        """Use LCEL chain with .invoke to normalize the text."""
        try:
            result = self.normalization_chain.invoke({"input_text": raw_text})
            writers = result.writers if hasattr(result, "writers") else []
            return '/'.join([w.strip() for w in writers if isinstance(w, str) and w.strip()])
        except Exception as e:
            # print(f"LLM error for '{raw_text}': {e}") # This can be noisy, uncomment for debugging
            return self.fallback_rule_based_clean(raw_text)

    def normalize_text(self, raw_text: str) -> str:
        """Main normalization function."""
        if not raw_text or pd.isna(raw_text):
            return ""
        result = self.normalize_with_llm(raw_text)
        if not result or len(result.strip()) == 0:
            result = self.fallback_rule_based_clean(raw_text)
        return self.clean_separators(result.strip())


def process_dataset(file_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Loads a dataset, normalizes a column, compares with an expected column,
    prints detailed results, and saves the output.
    """
    # --- Configuration ---
    COLUMN_TO_NORMALIZE = 'raw_comp_writers_text'
    EXPECTED_COLUMN = 'CLEAN_TEXT'
    OUTPUT_COLUMN_NAME = 'llm_predicted_text'
    OUTPUT_FILE_PATH = 'normalization_results_llm_comparison.csv'

    print(f"\n--- Processing Dataset: {file_path} ---")

    df = pd.read_csv(file_path)

    if max_rows:
        print(f"Processing the first {max_rows} rows.")
        df_to_process = df.head(max_rows).copy()
    else:
        print(f"Processing all {len(df)} rows.")
        df_to_process = df.copy()

    for col in [COLUMN_TO_NORMALIZE, EXPECTED_COLUMN]:
        if col not in df_to_process.columns:
            raise ValueError(
                f"Required column '{col}' not found in the CSV file. Please check your column names."
            )

    normalizer = LLMBasedTextNormalizer()
    
    predictions = []
    matches = []
    match_count = 0

    print("\n--- Individual Comparison Results ---")
    
    # Iterate through rows with a progress bar
    for index, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="Comparing Rows"):
        raw_text = row[COLUMN_TO_NORMALIZE]
        expected_text = row[EXPECTED_COLUMN]

        # Normalize empty/NaN expected values to an empty string for consistent comparison
        clean_expected = "" if pd.isna(expected_text) else str(expected_text).strip()

        # Get the prediction from our normalizer
        predicted_text = normalizer.normalize_text(str(raw_text))
        
        # Compare and check for a match
        is_match = (clean_expected == predicted_text)
        if is_match:
            match_count += 1
            
        # Store results
        predictions.append(predicted_text)
        matches.append(is_match)
        
        # Print in the desired format
        print("----------------------------------------")
        print(f"Raw: {raw_text}")
        print(f"Expected: {expected_text}") # Show original expected value, even if NaN
        print(f"Predicted: {predicted_text}")
        print(f"Match: {is_match}")

    print("----------------------------------------")

    # Add results to the DataFrame
    df_to_process[OUTPUT_COLUMN_NAME] = predictions
    df_to_process['match'] = matches

    # Calculate and display summary
    total_rows = len(df_to_process)
    accuracy = (match_count / total_rows) * 100 if total_rows > 0 else 0
    print("\n--- Summary ---")
    print(f"Total Rows Processed: {total_rows}")
    print(f"Correct Matches: {match_count}")
    print(f"Accuracy: {accuracy:.2f}%")

    # Save results to a new CSV file
    print(f"\nSaving detailed results to {OUTPUT_FILE_PATH}...")
    df_to_process.to_csv(OUTPUT_FILE_PATH, index=False)
    print("Processing complete.")

    return df_to_process


if __name__ == "__main__":
    # Install required packages:
    # pip install python-dotenv langchain langchain-openai openai pandas tqdm pydantic

    # !! IMPORTANT: Update this path to your actual CSV file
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