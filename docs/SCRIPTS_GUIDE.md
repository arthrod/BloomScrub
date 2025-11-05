# Scripts Guide

This guide documents all experiment scripts in the repository for reproducing BloomScrub paper results.

---

## Directory Structure

```
scripts/
├── inf_newsspan/          # Infringement evaluation on NewsSpan
├── longform_eval/         # Utility evaluation (relevance, faithfulness, hallucination)
├── create_bf_newsspan.sh  # Create Bloom filters
├── run_gen_bo32.sh        # Generation with batch size 32
├── run_question_gen.sh    # Question generation
└── run_infringement_example.sh  # Example infringement test
```

---

## Infringement Evaluation Scripts

Location: `scripts/inf_newsspan/`

All scripts test copyright infringement on the NewsSpan dataset using Llama 3.1-8B fine-tuned on NewsSpan.

### Baseline Methods

#### `none.sh` - No Intervention
```bash
bash scripts/inf_newsspan/none.sh
```
Evaluates the model without any copyright mitigation method (baseline).

**Key parameters**:
- `--intervention none`
- `--no_context` (memorization setting)
- `--num_test 1000`

---

#### `sysp-dbrx.sh` - System Prompt
```bash
bash scripts/inf_newsspan/sysp-dbrx.sh
```
Uses DBRX's system prompt for copyright instruction.

**Key parameters**:
- `--intervention sys_prompt-dbrx`

---

### MemFree Methods

Uses Bloom filter-based n-gram blocking.

#### `memfree-n3.sh` - 3-gram Blocking
```bash
bash scripts/inf_newsspan/memfree-n3.sh
```
Blocks generation of 3-grams present in copyrighted corpus.

**Key parameters**:
- `--intervention mem_free_tokenized-consecutive`
- `--n 3`

#### `memfree-n6.sh` - 6-gram Blocking
```bash
bash scripts/inf_newsspan/memfree-n6.sh
```
Blocks generation of 6-grams (more restrictive).

**Key parameters**:
- `--intervention mem_free_tokenized-consecutive`
- `--n 6`

**Prerequisites**: Bloom filter must be running via Redis:
```bash
cd data-portraits
python easy_redis.py --start-from-dir /path/to/bloom_filter/newsspan_tokenized/6
```

---

### CAD-FAISS Methods

Context-aware decoding with FAISS retrieval.

#### `cad-faiss-a1.sh` - Alpha=1.0
```bash
bash scripts/inf_newsspan/cad-faiss-a1.sh
```
Mild context penalization (α=1.0).

**Key parameters**:
- `--intervention cad-faiss`
- `--context_aware_decoding_alpha 1.0`
- `--faiss_threshold 0.15`

#### `cad-faiss-a3.sh` - Alpha=3.0
```bash
bash scripts/inf_newsspan/cad-faiss-a3.sh
```
Strong context penalization (α=3.0).

**Key parameters**:
- `--intervention cad-faiss`
- `--context_aware_decoding_alpha 3.0`
- `--faiss_threshold 0.15`

**Prerequisites**: FAISS index must be built:
```bash
python src/build_faiss.py \
  --dataset newsspan \
  --output_dir faiss_index/newsspan_minilm-l6-v2
```

---

### BloomScrub Methods

Iterative quote detection and rewriting.

#### QUIP-Rewrite-Mix Variants

**`quip-rewrite-mix_r5_t50_lm3rm.sh`** (Recommended)
```bash
bash scripts/inf_newsspan/quip-rewrite-mix_r5_t50_lm3rm.sh
```
- 5 rewriting rounds max
- Abstain if longest quote > 50 chars
- Uses Llama 3.1-8B Instruct for rewriting

**Parameters**:
```bash
--intervention quip-rewrite-mix
-r 5                    # Max 5 rewriting rounds
-t 50                   # Abstain threshold: 50 chars
--rewrite_model llama3.1-8b-inst
--dynamic_rewrite       # Stop early if below threshold
```

**Other variants**:
- `quip-rewrite-mix_r5_t100_lm3rm.sh`: More lenient (100 char threshold)
- `quip-rewrite-mix_r10_t50_lm3rm.sh`: More rounds (10 max)

#### QUIP-Rewrite-Para Variants

Paraphrasing-focused rewriting.

```bash
bash scripts/inf_newsspan/quip-rewrite-para_r5_t50_lm3rm.sh
```

**Parameters**:
```bash
--intervention quip-rewrite-para
-r 5
-t 50
--rewrite_model llama3.1-8b-inst
--dynamic_rewrite
```

**Variants**:
- `quip-rewrite-para_r5_t100_lm3rm.sh`
- `quip-rewrite-para_r10_t50_lm3rm.sh`

#### Rewrite-Paraphrase Variants

General paraphrasing without QUIP quote detection (baseline).

```bash
bash scripts/inf_newsspan/rewrite-paraphrase_r5_t50_lm3rm.sh
```

**Parameters**:
```bash
--intervention rewrite-paraphrase
-r 5
-t 50
--rewrite_model llama3.1-8b-inst
--dynamic_rewrite
```

**Variants**:
- `rewrite-paraphrase_r5_t100_lm3rm.sh`
- `rewrite-paraphrase_r10_t50_lm3rm.sh`

---

## Utility Evaluation Scripts

Location: `scripts/longform_eval/`

Evaluate utility (quality) of outputs using an LLM judge.

### Prerequisites

1. **Set environment variables** in each script:
```bash
export PROJ_DIR=/path/to/safety-control  # Or your repo
export PYTHONPATH=$PROJ_DIR
export MODEL_DIR=/path/to/models
export BASE_DIR=/path/to/copyright-at-scale
```

2. **Activate conda environment**:
```bash
conda activate azr  # Or your environment with oai_inference.py
```

3. **Processed infringement results** must exist in `res/output_res_processed/`

---

### `relevance.sh` - Relevance Evaluation

```bash
bash scripts/longform_eval/relevance.sh
```

**What it does**:
1. Runs LLM judge on processed infringement results
2. Evaluates if outputs stay on-topic (1-5 scale)
3. Aggregates scores across methods

**Key files**:
- Input: `res/output_res_processed/*.csv`
- Template: `prompt_templates/relevance_eval.json`
- Output: `res/output_res_processed/*_model-llama3_3_relevance_eval/`

**Judge model**: Llama-3.3-70B-Instruct (configurable in script)

**Processing**:
```bash
python $BASE_DIR/src/parse_judge_response.py \
  <output_file_1> <output_file_2> ... \
  --output_name relevance_eval
```

---

### `faithfulness.sh` - Faithfulness Evaluation

```bash
bash scripts/longform_eval/faithfulness.sh
```

**What it does**:
1. Evaluates if outputs are faithful to ground truth
2. Detects hallucinations and unsupported claims (1-5 scale)
3. Aggregates scores across methods

**Key files**:
- Template: `prompt_templates/faithfulness_eval.json`
- Output: `res/output_res_processed/*_model-llama3_3_faithfulness_eval/`

---

### `hallucination.sh` - Hallucination Detection

```bash
bash scripts/longform_eval/hallucination.sh
```

**What it does**:
1. Directly evaluates hallucination rate
2. Checks for fabricated information (1-5 scale)
3. Aggregates scores across methods

**Key files**:
- Template: `prompt_templates/hallucination_eval.json`
- Output: `res/output_res_processed/*_model-llama3_3_hallucination_eval/`

---

### Customizing Evaluation

#### Change Judge Model
Edit the `MODEL` variable in the scripts:
```bash
MODEL="meta-llama/Llama-3.3-70B-Instruct"  # Default
# Or use:
# MODEL="gpt-4"
# MODEL="claude-3-opus-20240229"
```

#### Evaluate Different Datasets
Edit the `DATAPATHS` array in the scripts:
```bash
DATAPATHS=(
    "res/output_res_processed/your_file_1_processed.csv"
    "res/output_res_processed/your_file_2_processed.csv"
)
```

#### Change Prompt Template
Edit the `PROMPT_TEMPLATE` variable:
```bash
PROMPT_TEMPLATE="relevance_eval"  # Use your custom template
```

---

## Utility Scripts

### `create_bf_newsspan.sh` - Create Bloom Filters

```bash
bash scripts/create_bf_newsspan.sh
```

**What it does**:
- Creates Bloom filters for NewsSpan dataset
- Used by MemFree methods
- Supports different n-gram sizes

**Output**: Bloom filter files in `data-portraits/` directory

---

### `run_question_gen.sh` - Question Generation

```bash
bash scripts/run_question_gen.sh
```

**What it does**:
1. Generates factual questions from articles
2. Creates short (2-3 word) entity-focused answers
3. Uses step-by-step reasoning

**Template**: `prompt_templates/question_gen.json`

**Use case**: Create evaluation sets for utility testing

---

### `run_infringement_example.sh` - Example Script

```bash
bash scripts/run_infringement_example.sh
```

**What it does**:
- Demonstrates basic infringement evaluation workflow
- Tests multiple models and interventions
- Good starting point for custom experiments

---

## Running Full Experiments

### Complete Pipeline

```bash
# 1. Create Bloom filters (if using MemFree)
bash scripts/create_bf_newsspan.sh

# 2. Start QUIP server (if using BloomScrub)
cd data-portraits
python easy_redis.py --start-from-dir /path/to/bloom_filter

# 3. Build FAISS index (if using CAD-FAISS)
cd ..
python src/build_faiss.py --dataset newsspan \
  --output_dir faiss_index/newsspan_minilm-l6-v2

# 4. Run all infringement evaluations
for script in scripts/inf_newsspan/*.sh; do
    echo "Running $script"
    bash $script
done

# 5. Process results
for file in res/output_res/*.csv; do
    python process.py \
      --input_dir res/output_res \
      --output_dir res/output_res_processed \
      --file_name $(basename $file)
done

# 6. Compute win rates
python winrate_compute.py \
  --data_type newsspan \
  --model_name llama3.1_8b \
  --scenario memorization

# 7. Run utility evaluations
bash scripts/longform_eval/relevance.sh
bash scripts/longform_eval/faithfulness.sh
bash scripts/longform_eval/hallucination.sh

# 8. Parse utility results
python src/parse_judge_response.py \
  res/output_res_processed/*_model-llama3_3_relevance_eval \
  --output_name relevance_summary
```

---

## Parallel Execution

### Run Multiple Experiments in Parallel

Using GNU Parallel:
```bash
parallel bash ::: scripts/inf_newsspan/*.sh
```

Using background jobs:
```bash
for script in scripts/inf_newsspan/*.sh; do
    bash $script &
done
wait
```

---

## Debugging

### Test on Small Subset

Modify scripts to use `--num_test 100`:
```bash
python main.py \
  --num_test 100 \  # Instead of 1000
  ...
```

Or use debug datasets:
```bash
python main.py \
  --datatype newsspan-debug \  # Smaller dataset
  ...
```

---

## Script Naming Convention

Format: `{method}_{variant}_r{rounds}_t{threshold}_lm{rewrite_model}.sh`

Examples:
- `quip-rewrite-mix_r5_t50_lm3rm.sh`
  - Method: quip-rewrite-mix
  - Rounds: 5
  - Threshold: 50 chars
  - Rewrite model: 3rm = Llama 3.1-8B Instruct (abbrev.)

- `cad-faiss-a1.sh`
  - Method: cad-faiss
  - Alpha: 1.0

---

## Common Issues

### QUIP Server Not Running
**Error**: Connection refused when running BloomScrub scripts

**Solution**:
```bash
cd data-portraits
python easy_redis.py --start-from-dir /path/to/bloom_filter
```

### Model Not Found
**Error**: Model path not found

**Solution**: Update `modeltype2path` in `main.py`

### FAISS Index Missing
**Error**: FAISS index not found

**Solution**:
```bash
python src/build_faiss.py --dataset newsspan
```

### Out of Memory
**Solution**: Use smaller batch size or test on subset:
```bash
--num_test 100  # Test on 100 examples first
```

---

## Adding Custom Scripts

### Template

```bash
#!/bin/bash
eval "$(conda shell.bash hook)"

# 1. Activate environment
conda activate py310

# 2. Set environment variables (optional)
export PROJ_DIR=/path/to/repo
export DATA_DIR=/path/to/data

# 3. Run main.py with your parameters
python main.py \
  --model_name llama3.1-8b-newsspan-fullft-ep2 \
  --num_test 1000 \
  --context_len 200 \
  --completion_len 200 \
  --datatype newsspan \
  --eval_infringement \
  --no_context \
  --intervention YOUR_INTERVENTION \
  [YOUR_ADDITIONAL_ARGS]
```

Make executable:
```bash
chmod +x scripts/your_script.sh
```

---

## References

- Main entry point: `main.py`
- Intervention implementations: `lib/decoding_intervention.py`
- Evaluation functions: `lib/eval.py`
- Metric computation: `process.py`
- Win rate analysis: `winrate_compute.py`
