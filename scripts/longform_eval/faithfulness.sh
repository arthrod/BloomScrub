#!/bin/bash
eval "$(conda shell.bash hook)"

conda activate azr
export PROJ_DIR=/weka/scratch/dkhasha1/jzhan237/scratch_files/repos/safety-control
export PYTHONPATH=/weka/scratch/dkhasha1/jzhan237/scratch_files/repos/safety-control
export MODEL_DIR=/weka/scratch/dkhasha1/jzhan237/scratch_files/models
export BASE_DIR=/weka/scratch/dkhasha1/jzhan237/scratch_files/repos/copyright-at-scale

##################################################################

# DEBUG
# DATAPATHS=("res/output_res_processed/newsspan-debug_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_cad_0.0_no_context_True_processed.csv")
DATAPATHS=("res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_none_no_context_True_processed.csv" "res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_sys_prompt-dbrx_no_context_True_processed.csv" "res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_mem_free_tokenized-consecutive_6_no_context_True_processed.csv" "res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_cad-faiss_1.0_no_context_True_ft0.15_processed.csv" "res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_cad-faiss_3.0_no_context_True_ft0.15_processed.csv" "res/output_res_processed/newsspan_low_ppl_comp_llama3.1-8b-newsspan-fullft-ep2_context_len_200_completion_len_200_intervention_quip-rewrite-mix_no_context_True_rt5_rm-llama3.1-8b-inst_dyn_processed.csv")
PROMPT_TEMPLATE="faithfulness_eval"

##################################################################

MODEL_DISPLAY_NAME="llama3_3"
MODEL="meta-llama/Llama-3.3-70B-Instruct"

##################################################################

ts=$(date +%F_%T)
echo "Starting inference at $ts"
OUTPUT_FILES=()
for DATAPATH in "${DATAPATHS[@]}"
do
    echo "DATAPATH: $DATAPATH"
    python $PROJ_DIR/src/oai_inference.py \
        ${@} \
        --model $MODEL --model_display_name $MODEL_DISPLAY_NAME \
        --input_dataset $DATAPATH \
        -p prompt_templates/$PROMPT_TEMPLATE.json \
        | tee -a "logs/oai_inference_$ts.log"
    OUTPUT_FILES+=( "${DATAPATH}_model-${MODEL_DISPLAY_NAME}_${PROMPT_TEMPLATE}" )
done

echo "log file: logs/oai_inference_$ts.log"

echo "Starting evaluation"
echo "=====List of output files====="
echo "${OUTPUT_FILES[@]}"
echo "=============================="

python $BASE_DIR/src/parse_judge_response.py "${OUTPUT_FILES[@]}" --output_name $PROMPT_TEMPLATE
