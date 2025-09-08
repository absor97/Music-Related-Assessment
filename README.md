# AI Research Engineer Assessment: Text Normalization

## Overview

This repository contains the full implementation for **Task A: Text Normalization** of the AI/ML Research Engineer assessment. The solution implements **four different approaches** to normalize messy music industry writer/composer text data by extracting only person names while removing publishers, labels, and business entities.

## Problem Statement

Given raw composition writer text containing mixed content (person names, business entities, publishers, placeholders), the goal is to:
- Extract only legitimate person names
- Remove non-writer entities (publishers, labels, societies)
- Handle name reordering (Last, First → First Last)
- Preserve proper formatting and separators
- Generalize to unseen data

### Examples
```
Raw: <Unknown>/Wright, Justyce Kaseem
Clean: Justyce Kaseem Wright

Raw: Pixouu/Abdou Gambetta/Copyright Control  
Clean: Pixouu/Abdou Gambetta

Raw: Mike Hoyer/JERRY CHESNUT/SONY/ATV MUSIC PUBLISHING (UK) LIMITED
Clean: Mike Hoyer/JERRY CHESNUT
```

## Solution Architecture

### Four Implemented Approaches

1. **Rule-Based Normalizer** (`rule_based_normalizer.py`)
   - Uses regex patterns and heuristics
   - Fast, deterministic, no external dependencies

2. **NER-Based Normalizer** (`ner_based_normalizer.py`)
   - Combines spaCy and HuggingFace BERT models
   - Advanced person name detection via Named Entity Recognition

3. **LLM-Based Normalizer** (`llm_based_normalizer.py`)
   - Uses LangChain LCEL with OpenAI GPT models
   - Structured output via Pydantic models

4. **Agent-Based Normalizer** (`agent_based_normalizer.py`) ⭐ **BONUS**
   - **Hybrid agentic workflow** with intelligent routing
   - Simple cases → Rule-based (fast)
   - Complex cases → LLM with NER tool (accurate)
   - Built-in complexity detection and tool orchestration

## 🔧 Setup Instructions

### Prerequisites
- Python 3.8+
- pip package manager

### Quick Setup
```bash
# Clone the repository
git clone https://github.com/absor97/Music-Related-Assessment
cd "Music-Related-Assessment"

# Install all dependencies
pip install -r requirements.txt

# Set up OpenAI API key (for LLM and Agent approaches)
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

**Note on NER Models**: The project includes `en_core_web_lg` in requirements but uses faster, lightweight NER models for better performance. The large spaCy model is optional and doesn't provide significant accuracy improvements for this use case.

python -m spacy download en_core_web_lg

## 🚀 How to Run

### Individual Approaches
```bash
# Test rule-based approach (fastest, no dependencies)
python Test-Dif-Approaches/rule_based_normalizer.py

# Test NER-based approach (requires spaCy models)
python Test-Dif-Approaches/ner_based_normalizer.py

# Test LLM-based approach (requires OpenAI API key)
python Test-Dif-Approaches/llm_based_normalizer.py

# Test agent-based approach (hybrid agentic workflow)
python Test-Dif-Approaches/agent_based_normalizer.py
```

### Comprehensive Comparison
```bash
# Compare all four approaches with detailed metrics
python Test-Dif-Approaches/comparison_script.py
```

### Interactive Analysis
```bash
# Open Jupyter notebook for detailed analysis
jupyter notebook Test-Dif-Approaches/compare_results.ipynb
```

## 📁 Project Structure

```
Music-Related-Assessment/
├── README.md                         # This file
├── TECHNICAL_REPORT_ASSESSMENT_a.md  # Detailed technical analysis of assessment A
├── requirements.txt                  # All project dependencies
├── .env                             # Environment variables (OpenAI API key)
├── my_testing_script.py             # Simple test script
├── Test-Dif-Approaches/              # Main implementation directory
│   ├── rule_based_normalizer.py      # Approach 1: Regex/patterns
│   ├── ner_based_normalizer.py       # Approach 2: spaCy + HuggingFace
│   ├── llm_based_normalizer.py       # Approach 3: LangChain + OpenAI
│   ├── agent_based_normalizer.py     # Approach 4: Agentic workflow
│   ├── comparison_script.py          # Comprehensive evaluation
│   ├── compare_results.ipynb         # Interactive analysis
│   ├── normalization_assesment_dataset_10k.csv  # Dataset
│   └── readme_guide.md              # Detailed documentation
├── normalization_assesment_dataset_10k.csv  # Input dataset
├── agent_based_results.csv          # Agent approach results
├── normalization_results_llm_comparison.csv  # LLM comparison results
└── Assessment_B.pdf   # Description of Assessment B
```

## 📊 Performance Results

| Approach | Expected Accuracy | Speed | Dependencies | Key Features |
|----------|------------------|-------|--------------|--------------|
| Rule-Based | 70-80% | Fast | Minimal | Regex patterns, deterministic |
| NER-Based | 75-85% | Medium | spaCy + HF | Named entity recognition |
| LLM-Based | 85-95% | Slow | OpenAI API | GPT intelligence, structured output |
| **Agent-Based** | **80-90%** | **Variable** | **OpenAI + spaCy** | **Intelligent routing, tool orchestration** |

## 🤖 Agentic Workflow Implementation

The **Agent-Based Normalizer** demonstrates advanced agentic design:

### Architecture Components
1. **Complexity Detector**: Analyzes input to determine processing route
2. **Rule-Based Tool**: Fast processing for simple cases
3. **NER Tool**: Advanced entity recognition for complex cases
4. **LLM Controller**: Orchestrates tools and makes intelligent decisions
5. **Fallback Mechanism**: Graceful degradation on failures

### Agent Decision Logic
```python
def normalize_text(self, raw_text: str) -> str:
    if self.is_simple_case(raw_text):
        # Route to fast rule-based processing
        return self.rule_normalizer.normalize_text(raw_text)
    else:
        # Route to LLM with NER tool available
        return self.normalize_with_agent(raw_text)
```

### Tool Integration
- **NERProcessingTool**: Custom LangChain tool for complex entity filtering
- **Intelligent Routing**: Automatic selection between rule-based and ML approaches
- **Performance Optimization**: Fast processing for 70%+ of cases, sophisticated handling for complex cases


## 🔍 Technical Highlights

### Advanced Features Implemented
- **Hybrid Intelligence**: Combines speed of rules with accuracy of ML
- **Context-Aware Processing**: Different strategies for different input complexities
- **Tool Orchestration**: LangChain agents with custom tools
- **Performance Monitoring**: Built-in metrics and timing analysis
- **Comprehensive Evaluation**: F1, precision, recall, accuracy metrics

### Challenges Addressed
- **Ambiguous Cases**: Unknown placeholders, mixed content
- **Format Standardization**: Name reordering, separator normalization  
- **Business Entity Filtering**: Publisher/label removal without losing person names
- **Scalability**: Efficient processing of large datasets
- **Robustness**: Graceful handling of API failures and edge cases

## 🚀 Getting Started

1. **Clone the repository**
2. **Install dependencies** (see Setup Instructions)
3. **Set OpenAI API key** (for LLM/Agent approaches)
4. **Run comparison script** to see all approaches in action
5. **Explore individual implementations** for detailed analysis

---

**Note**: This implementation represents a complete solution to the text normalization challenge with innovative agentic workflow integration, demonstrating both technical depth and practical scalability for real-world music industry applications.