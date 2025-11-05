#!/bin/bash
eval "$(conda shell.bash hook)"

conda activate py310

python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --eval_infringement --no_context --intervention rewrite-paraphrase -r 5 -t 100 --rewrite_model llama3.1-8b-inst --dynamic_rewrite

