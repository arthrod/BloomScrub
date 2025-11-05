#!/bin/bash
eval "$(conda shell.bash hook)"

conda activate py310

cd data-portraits
python easy_redis.py --shutdown
python easy_redis.py --start-from-dir bloom_filters/newsspan_tokenized/6
cd ..
python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --eval_infringement --no_context --intervention mem_free_tokenized-consecutive --n 6

