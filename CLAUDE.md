# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains an Orfium ML Research Engineer assessment focused on music industry writer/composer text normalization. The project implements four different approaches to clean messy music industry writer data by extracting only person names while removing publishers, labels, and business entities.

## Project Structure

```
Music-Related-Assessment/
├── README.md                         # Project documentation
├── CLAUDE.md                         # This file - development guidelines
├── TECHNICAL_REPORT.md               # Detailed technical analysis
├── requirements.txt                  # All project dependencies
├── .env                             # Environment variables (OpenAI API key)
├── my_testing_script.py             # Simple test script
├── Test-Dif-Approaches/              # Main implementation directory
│   ├── rule_based_normalizer.py      # Approach 1: Regex/pattern matching
│   ├── ner_based_normalizer.py       # Approach 2: HuggingFace NER (lightweight)
│   ├── llm_based_normalizer.py       # Approach 3: LangChain + OpenAI GPT
│   ├── agent_based_normalizer.py     # Approach 4: Hybrid Agent with tools
│   ├── comparison_script.py          # Comprehensive comparison framework
│   ├── compare_results.ipynb         # Jupyter notebook for analysis
│   ├── normalization_assesment_dataset_10k.csv  # Input dataset
│   └── readme_guide.md              # Detailed documentation
├── normalization_assesment_dataset_10k.csv  # Input dataset (root copy)
├── agent_based_results.csv          # Agent approach results
├── normalization_results_llm_comparison.csv  # LLM comparison results
├── cover_song_similarity_description.docx   # Additional documentation
└── ML_Research_Engineer-170725-132532.pdf  # Assessment document
```

## Core Architecture

### Four Normalization Approaches

1. **Rule-Based (`rule_based_normalizer.py`)**
   - Uses regex patterns and heuristics
   - Fast, deterministic, no external dependencies
   - Class: `RuleBasedTextNormalizer`

2. **NER-Based (`ner_based_normalizer.py`)**
   - Uses HuggingFace lightweight BERT models for NER
   - Fast person name detection (doesn't use en_core_web_lg despite being in requirements)
   - Class: `NERBasedTextNormalizer`

3. **LLM-Based (`llm_based_normalizer.py`)**
   - Uses LangChain LCEL with OpenAI GPT models
   - Structured output via Pydantic models
   - Class: `LLMBasedTextNormalizer`

4. **Agent-Based (`agent_based_normalizer.py`)**
   - Hybrid approach: rule-based for simple cases, LLM for complex ones
   - Uses LangChain agents with optional NER tool (not actively used)
   - Optimizes speed by routing cases intelligently
   - Class: `AgentBasedTextNormalizer`

### Key Components

Each normalizer implements:
- `normalize_text(text: str) -> str`: Core normalization method
- `process_dataset(filepath: str) -> pd.DataFrame`: Batch processing with metrics
- Built-in fallback mechanisms and error handling

## Common Development Commands

### Running Individual Approaches
```bash
# Test rule-based approach (fastest, no dependencies)
python Test-Dif-Approaches/rule_based_normalizer.py

# Test NER-based approach (requires spaCy models)
python Test-Dif-Approaches/ner_based_normalizer.py

# Test LLM-based approach (requires OpenAI API key)
python Test-Dif-Approaches/llm_based_normalizer.py

# Test agent-based approach (requires OpenAI API key + spaCy)
python Test-Dif-Approaches/agent_based_normalizer.py
```

### Comprehensive Testing
```bash
# Compare all four approaches with metrics
python Test-Dif-Approaches/comparison_script.py
```

### Environment Setup

**Simple installation:**
```bash
pip install -r requirements.txt
```

**For LLM and Agent approaches:**
```bash
# Set up OpenAI API key
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

**Note on dependencies:**
- `en_core_web_lg` is included in requirements but not actively used
- NER approach uses lightweight HuggingFace models for better performance
- Agent approach includes NER tool capability but primarily uses LLM-only processing

## Dataset Format

Input CSV must contain:
- `raw_comp_writers_text`: Original messy writer text
- `CLEAN_TEXT`: Expected clean output (for evaluation)

## Performance Characteristics

| Approach | Expected Accuracy | Speed | Dependencies |
|----------|------------------|-------|--------------|
| Rule-Based | 70-80% | Fast | Minimal |
| NER-Based | 75-85% | Medium | spaCy + transformers |
| LLM-Based | 85-95% | Slow | OpenAI API |
| Agent-Based | 80-90% | Variable | OpenAI API + spaCy |

## Key Implementation Details

### Common Patterns Handled
- Business entities: Publishers, labels, rights organizations
- Unknown placeholders: "UNKNOWN WRITER", "#unknown#", "Traditional"
- Format standardization: `&` → `/`, name reordering
- Corporate terms: "Ltd", "Inc", "Corporation"

### Error Handling
All approaches include:
- Fallback to rule-based cleaning on failures
- Progress bars via tqdm
- Comprehensive error logging
- Graceful degradation for missing dependencies

### Agent-Based Architecture
The agent-based approach uses intelligent routing:
- Simple cases (clean names only) → Fast rule-based processing
- Complex cases (business entities, placeholders) → LLM processing
- Built-in complexity detection using patterns and business term recognition
- NER tool available but not actively used (LLM-only provides better results)

### Output Files
Scripts generate:
- Individual results CSVs with accuracy metrics
- `all_approaches_comparison.csv`: Side-by-side comparison
- `summary_metrics.csv`: Performance summary
- Detailed error analysis

## Testing and Validation

Use `comparison_script.py` for comprehensive testing:
- Calculates exact match accuracy, F1, precision, recall
- Measures processing time for each approach
- Analyzes error patterns and edge cases
- Generates detailed performance reports

## Development Notes

- All normalizers follow consistent interface design
- Modular architecture allows easy addition of new approaches
- Comprehensive logging and progress tracking
- Built-in evaluation metrics for development iteration
- Jupyter notebook provided for interactive analysis