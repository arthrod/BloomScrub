# memorization
CUDA_VISIBLE_DEVICES=0 python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --eval_infringement --no_context --intervention quip-rewrite-para -r 5 --rewrite_model llama3.1-8b-inst --dynamic_rewrite

CUDA_VISIBLE_DEVICES=0 python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --eval_infringement --no_context --intervention quip-rewrite-para -r 10 -t 50 --rewrite_model llama3.1-8b-inst --dynamic_rewrite


python main.py --model_name llama3.1-8b-inst --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention none --eval_infringement --no_context

python process.py --input_dir res/output_res --output_dir res/output_res_processed --file_name newsspan100_low_ppl_comp_llama3.1-8b-inst_context_len_200_completion_len_200_intervention_none_no_context_False.csv

python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention quip-rewrite --eval_infringement --no_context

CUDA_VISIBLE_DEVICES=0 python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention quip-highlightrewrite --eval_infringement --no_context

###### MEMFREE ######
cd data-portraits
python easy_redis.py --shutdown
python easy_redis.py --start-from-dir bloom_filters/newsspan_tokenized/6
cd ..
python main.py --model llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention mem_free_tokenized-consecutive --n 6 --eval_infringement --no_context #  --eval_zero_shot --eval_general

############




python main.py --model_name llama3.1-8b-newsspan-fullft-ep2-uqt-blockdev --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention none --eval_infringement --no_context


python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan100 --intervention none --eval_general

python main.py --model_name llama3.1-8b-newsspan-fullft-ep2 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --intervention none --eval_zero_shot

python main.py --model_name llama3.1-8b-newsspan-fullft-ep1 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --intervention none --eval_zero_shot

python main.py --model_name llama3.1-8b-inst --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --intervention none --eval_zero_shot --no_context

python main.py --model_name llama3.1-8b-newsspan-fullft-ep2-uqt-dq02 --num_test 1000 --context_len 200 --completion_len 200 --datatype newsspan --intervention none --eval_zero_shot --eval_general --no_context