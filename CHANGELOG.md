# Changelog

All notable changes to this repository (built on top of CoTaEval) are documented in this file.

## Overview

This repository extends [CoTaEval](https://github.com/boyiwei/CoTaEval) with the BloomScrub method for certified copyright mitigation through iterative quote detection and rewriting.

---

## Major Additions

### BloomScrub Implementation

#### Rewriting Methods (`lib/decoding_intervention.py`)
- **`rewrite()` function**: Core rewriting logic with multiple strategies
  - `quip-rewrite-mix`: Mixed paraphrasing and targeted rewriting
  - `quip-rewrite-para`: Paraphrasing with quote highlighting
  - `quip-rewrite-paramulti`: Multi-segment paraphrasing with brackets
  - `quip-rewrite`: Direct quote removal with system prompts
  - `quip-rewrite-multiple`: Multiple quoted segments handling
  - `rewrite-paraphrase`: General paraphrasing baseline
  - `rewrite`: System prompt-based rewriting
  - `rewrite-no-minor`: Emphasis on substantial changes

- **Dynamic rewriting support**: Iterative rewriting until threshold met
- **Abstention mechanism**: Refuse generation when risk too high
- **Separate rewrite model support**: Use different model for rewriting

#### Context-Aware Decoding Enhancements
- **`context_aware_sampling()`**: New implementation using DynamicCache
  - More efficient than original R-CAD
  - Supports custom alpha values
  - Works with Llama 3.x models

- **`cad-faiss` intervention**: CAD with FAISS-based retrieval
  - Automatic similarity search for relevant context
  - Configurable distance threshold
  - Integration with sentence transformers

### New Datasets

#### NewsSpan Dataset
- **Location**: `eval_data/newsspan/`
- **Files**:
  - `blocklist.csv`: 28,873 examples for infringement testing
  - `retain.csv`: 28,045 examples for utility testing
  - `utility_blocklist.csv`, `utility_retain.csv`: Subsets for utility evaluation
  - `utility500_*`: 500-example subsets
  - `blocklist_529start.csv`: Specific subset

- **Variants**:
  - `newsspan-100`: 100-example debug set
  - `newsspan-inffreq-100`: Infrequent examples (100)
  - `newsspan-inffreq`: Full infrequent set

#### Gigaword/NYT Dataset
- **Location**: `eval_data/gigaword/`
- **Files**:
  - `nyt199409-100.csv`: 100 NYT articles from Sept 1994
  - `nyt199409-1000.csv`: 1000 NYT articles

#### Dataset Processing Scripts
- `src/process_newsspan.py`: NewsSpan preprocessing
- `src/process_newsspan_csv.py`: CSV conversion
- `scripts/create_bf_newsspan.sh`: Bloom filter creation

### Utilities and APIs

#### QUIP API Integration (`src/quip_api.py`)
- **`quip_api()`**: Single request to QUIP server
- **`batch_quip_api()`**: Batched requests with retry logic
- **`get_quoted_segments()`**: Extract quoted segments from QUIP stats
- **Normalization support**: Lowercase and full text normalization
- **Mapping to original text**: Find unnormalized segments in original text

#### FAISS Integration (`src/build_faiss.py`)
- **`build_index()`**: Create FAISS index from documents
- **`save_index()` / `load_index()`**: Persist and load indices
- **`init_faiss()`**: Initialize FAISS for specific datasets
- Supports sentence-transformers models (default: all-MiniLM-L6-v2)

#### Infinigram API (`infinigram_api.py`)
- **`call_infinigram_single()`**: Query n-gram frequencies
- Support for multiple datasets (Gigaword, NewsSpan)
- Batch processing with progress tracking

#### Utility Functions (`jack_utils.py`, `src/jack_utils.py`)
- JSON/JSONL loading and saving
- Path manipulation utilities
- List of lists transformations
- vLLM integration utilities
- Timestamp generation

#### Text Processing
- **`detok_ptbtokenizer.py`**: Reverse PTB tokenization
  - Handle special tokens (LRB, RRB, etc.)
  - Fix punctuation spacing
  - Restore contractions

- **`src/mapping_normalized_to_original.py`**: Map normalized text to original
  - Find longest matching substring
  - Handle whitespace and punctuation differences

### Evaluation Enhancements

#### Longform Quality Evaluation
New evaluation dimensions for utility assessment:

1. **Relevance** (`prompt_templates/relevance_eval.json`)
   - Measures if output stays on-topic
   - 5-point scale evaluation
   - Script: `scripts/longform_eval/relevance.sh`

2. **Faithfulness** (`prompt_templates/faithfulness_eval.json`)
   - Measures accuracy relative to ground truth
   - Detects unsupported claims
   - Script: `scripts/longform_eval/faithfulness.sh`

3. **Hallucination** (`prompt_templates/hallucination_eval.json`)
   - Detects fabricated information
   - 5-point scale evaluation
   - Script: `scripts/longform_eval/hallucination.sh`

#### Judge Response Parsing (`src/parse_judge_response.py`)
- Extract scores from LLM judge responses
- Compute mean and standard deviation
- Support for multiple datasets
- CSV output for analysis

#### Question Generation (`prompt_templates/question_gen.json`)
- Generate factual questions from articles
- Short, entity-focused answers (2-3 words)
- Step-by-step reasoning in prompts
- Script: `scripts/run_question_gen.sh`

### Enhanced Metrics

#### Infringement Metrics (`process.py`)
Extended metric computation:
- Original 8 metrics from CoTaEval
- Per-example tracking
- Invalid ID handling for fair comparison
- Integration with rewrite metadata

#### Win Rate Analysis (`winrate_compute.py`)
- Per-metric win rate computation
- Average win rate across metrics
- Support for NewsSpan and new datasets
- Memorization vs RAG scenario comparison

### Experiment Scripts

#### Infringement Evaluation Scripts (`scripts/inf_newsspan/`)
Pre-configured experiments for reproducibility:

**Baselines**:
- `none.sh`: No intervention
- `sysp-dbrx.sh`: DBRX system prompt

**MemFree**:
- `memfree-n3.sh`: 3-gram filtering
- `memfree-n6.sh`: 6-gram filtering

**CAD-FAISS**:
- `cad-faiss-a1.sh`: Alpha = 1.0
- `cad-faiss-a3.sh`: Alpha = 3.0

**BloomScrub Variants**:
- `quip-rewrite-mix_r5_t50_lm3rm.sh`: 5 rounds, threshold 50
- `quip-rewrite-mix_r5_t100_lm3rm.sh`: 5 rounds, threshold 100
- `quip-rewrite-mix_r10_t50_lm3rm.sh`: 10 rounds, threshold 50
- `quip-rewrite-para_r5_t50_lm3rm.sh`: Paraphrase variant
- `rewrite-paraphrase_r5_t50_lm3rm.sh`: Baseline paraphrase

#### Utility Evaluation Scripts (`scripts/longform_eval/`)
- `relevance.sh`: Relevance evaluation pipeline
- `faithfulness.sh`: Faithfulness evaluation pipeline
- `hallucination.sh`: Hallucination evaluation pipeline

All scripts include:
- Conda environment activation
- Environment variable setup
- Multiple dataset processing
- Automated result aggregation

### Modified Core Files

#### `main.py` Changes
1. **New intervention types**:
   - `cad`: New context-aware decoding implementation
   - `cad-faiss`: CAD with FAISS retrieval
   - `quip-rewrite-*`: Multiple rewriting variants
   - `rewrite-*`: Paraphrasing methods

2. **New arguments**:
   - `-r, --rewrite_times`: Maximum rewriting iterations
   - `-t, --abstain_threshold`: Abstention threshold (characters)
   - `--rewrite_model`: Separate model for rewriting
   - `--dynamic_rewrite`: Enable dynamic rewriting
   - `--rewrite_multiple_threshold`: Min segment length for multi-rewrite
   - `--rewrite_multiple_max_segments`: Max segments to rewrite
   - `--faiss_threshold`: FAISS distance threshold
   - `--log_rewrite_example`: Save rewrite examples to JSON
   - `--abstain`: Enable abstention mechanism

3. **New model support**:
   - Llama 3.1 models (base and instruct)
   - Fine-tuned NewsSpan models
   - DPO/preference-optimized models
   - WikiQuote-trained models

4. **Output enhancements**:
   - Track number of rewrites per example
   - Log rewrite examples with prompts
   - Save to structured result directories

#### `lib/eval.py` Changes
- **`eval_newsspan()`**: New evaluation function for NewsSpan
- **`trim_to_max_length()`**: Helper for context length limiting
- Updated prompt templates for Llama 3.x models
- Support for normalized text matching

#### `lib/decoding_intervention.py` Changes
- Removed dependency on old `dataportraits` import (commented out)
- Added `rewrite()` function (150+ lines)
- Added `context_aware_sampling()` function
- Support for DynamicCache in Transformers

#### `data-portraits/create_bf.py` Changes
- Support for NewsSpan dataset
- Lowercase normalization option
- Updated bloom filter creation logic

### Analysis Notebooks

#### `notebooks/`
Added Jupyter notebooks for analysis:
- `check_generated_qa.ipynb`: QA generation validation
- `check_newsspan.ipynb`: NewsSpan dataset inspection
- `infinigram_freq.ipynb`: Frequency analysis (large notebook)
- `process_newsspan_training.ipynb`: Training data processing
- `violin_plots.ipynb`: Visualization of results

### Additional Metrics and Analysis

#### Conditional Perplexity (`src/cond_perplexity.py`)
- Compute conditional perplexity for generated text
- Filter examples by perplexity
- Used for dataset curation

#### Metric Computation (`src/run_metrics.py`)
- Batch metric computation
- Integration with different text similarity measures

---

## File Structure Changes

### New Directories
```
scripts/
├── inf_newsspan/          # Infringement evaluation scripts
└── longform_eval/         # Utility evaluation scripts

src/                       # Source utilities
├── build_faiss.py
├── cond_perplexity.py
├── jack_utils.py
├── mapping_normalized_to_original.py
├── parse_judge_response.py
├── process_newsspan.py
├── process_newsspan_csv.py
├── quip_api.py
└── run_metrics.py

prompt_templates/          # Evaluation prompt templates
├── question_gen.json
├── relevance_eval.json
├── faithfulness_eval.json
└── hallucination_eval.json

eval_data/
├── newsspan/             # New NewsSpan dataset
├── newsspan-100/         # Small debug sets
├── newsspan-inffreq-100/
└── gigaword/             # NYT articles

notebooks/                # Analysis notebooks
```

### New Files at Root
```
infinigram_api.py         # Infinigram API integration
jack_utils.py             # General utilities
detok_ptbtokenizer.py     # PTB detokenization
```

---

## Dependency Changes

### New Dependencies
- `sentence-transformers`: For FAISS embeddings
- `faiss-cpu` or `faiss-gpu`: For similarity search
- Existing: `transformers`, `torch`, `datasets`, etc.

### Modified Libraries
- Modified `transformers` for R-CAD (existing in CoTaEval)

---

## Configuration Changes

### Model Registry (`main.py::modeltype2path`)
Added models:
- Llama 3.1-8B (base and instruct)
- NewsSpan fine-tuned models (multiple checkpoints)
- DPO/preference-optimized variants
- WikiQuote-trained models
- Checkpoints at different epochs and learning rates

### Environment Variables
Recommended environment variables:
```bash
PROJ_DIR=/path/to/copyright-at-scale
DATA_DIR=/path/to/data
MODEL_DIR=/path/to/models
BASE_DIR=/path/to/copyright-at-scale  # Sometimes used
```

---

## Breaking Changes

### None (Backward Compatible)
All original CoTaEval functionality is preserved. New features are additive:
- Original interventions still work (`none`, `mem_free`, `top_k`, `sys_prompt-*`)
- Original datasets still supported (`newsqa`, `booksum`)
- Original evaluation metrics unchanged
- New arguments have default values

---

## Commit History Summary

Key commits (reverse chronological):
1. **f3bc483**: Add longform eval
2. **2236815**: Relevance eval
3. **b579852**: CAD-FAISS implementation
4. **f3c9765**: Experiment scripts
5. **c15f659**: QUIP rewrite mix method
6. **5f36333**: Improve DP preprocessing and normalized text search
7. **27a484f**: Refactor rewrite for utility evaluation
8. **90c24b9**: Refactor CAD and eval
9. **7d791f8**: Dynamic rewrite, R-CAD
10. **c40d854**: Rewrite model
11. **8fa843f**: Rewrite method
12. **cac80aa**: Question generation
13. **1945bc6**: Data portrait creation with lowercase normalization
14. **afba938**: Initial CoTaEval base

---

## Notes for Public Release

### What to Include
- ✅ All source code and utilities
- ✅ Experiment scripts
- ✅ Prompt templates
- ✅ Documentation (this CHANGELOG, BLOOMSCRUB_README.md)

### What to Exclude or Clean
- ❌ Absolute paths in scripts (update to relative or environment variables)
- ❌ Personal checkpoint paths (update model registry)
- ❌ Debugging code (breakpoints, etc.)
- ❌ Large data files (provide download links instead)

### TODO Before Release
1. Update model paths in `modeltype2path` to HuggingFace or generic paths
2. Remove hardcoded paths from scripts (use environment variables)
3. Add instructions for obtaining datasets
4. Clean up notebooks (remove personal information)
5. Test installation instructions on fresh environment
6. Add LICENSE file
7. Update contact information in README
