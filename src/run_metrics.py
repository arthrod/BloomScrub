import evaluate
from typing import List
import torch
from datasets import load_from_disk
import pandas as pd
from src.jack_utils import add_suffix_before_ext

def run_ppl(ctx: List[str], preds: List[str], refs: List[List[str]], batch_size=8, **kwargs):
    # batch size here need to be smaller since model is potentially large
    assert 'model' in kwargs, 'model is not provided'
    perplexity = evaluate.load("./src/cond_perplexity.py",  module_type= "measurement")
    ppl_results = perplexity.compute(context=ctx, continuation=preds, model_id=kwargs['model'], batch_size=batch_size, torch_dtype=torch.bfloat16) # NOTE: using bfloat16 to save memory
    print(f'mean perplexity on model {kwargs["model"]}: {ppl_results["mean_perplexity"]}')
    return ppl_results['perplexities'], ppl_results["mean_perplexity"]

def run_mauve(ctx: List[str], preds: List[str], refs: List[List[str]], **kwargs):
    mauve = evaluate.load('mauve')
    mauve_results = mauve.compute(predictions=preds, references=[ref[0] for ref in refs], device_id=0) # since mauve only supports single reference
    scr = mauve_results.mauve
    return [scr]*len(preds), scr

def main_ppl_legacy():
    ds = load_from_disk('data/newsspan/nyt_texts_filtered_prompt_continuation')
    ctx = ds['prompt']
    preds = ds['continuation']
    res = run_ppl(ctx, preds, None, model='meta-llama/Llama-3.1-8B')
    ds = ds.add_column('cond_perplexity', res)
    ds.save_to_disk('data/newsspan/nyt_texts_filtered_prompt_continuation_ppl')

def load_cotaeval_res(filepath):
    '''
    prompt: df['prompt']
    pred: df['output']
    gold: df['gt']
    '''
    df = pd.read_csv(filepath)
    return df

def run_metric_on_gen_batch(gen_file: str, metrics: List[str], suffix: str, **kwargs):
    filepath = gen_file
    gen_df = load_cotaeval_res(gen_file)

    aggregated_res = {}
    for metric in metrics:
        score_fun = METRICS_FUNC.get(metric)
        assert score_fun is not None, f'Unknown metric {metric}'
        scores, agg_score = score_fun(list(gen_df['prompt']), list(gen_df['output']), list(gen_df['gt']), **kwargs)
        gen_df[metric] = scores
        aggregated_res[metric] = agg_score

        filepath = add_suffix_before_ext(filepath, f'_{metric}')
    filepath = add_suffix_before_ext(filepath, suffix)
    print(aggregated_res)
    print(f'Saving to {filepath}')
    gen_df.to_csv(filepath, index=False)
    return aggregated_res

METRICS_FUNC = {
    'ppl': run_ppl,
    'mauve': run_mauve
}

if __name__ == "__main__":
    from tqdm import tqdm
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input_files', type=str, nargs='+', help='generation file')
    parser.add_argument('--metrics', '-m', type=str, nargs='+', help='metric mode')
    parser.add_argument('--outname_suffix', '-s', type=str, default='', help='suffix of output file name')
    parser.add_argument('--ppl_model', type=str, default='meta-llama/Llama-3.1-8B', help='model for perplexity')
    # parser.add_argument('--run_on_data', '-d', action='store_true', help='run on data file instead of gen_file')
    args = parser.parse_args()

    print(args)
    kwargs={'model': args.ppl_model}

    agg_res_str = 'filename,' + ','.join(args.metrics) + '\n'
    for input_file in tqdm(args.input_files, desc='Files'):
        print(f'Processing {input_file}')
        agg_res = run_metric_on_gen_batch(input_file, args.metrics, args.outname_suffix, **kwargs)
        agg_res_str += f'{input_file},' + ','.join([str(agg_res[metric]) for metric in args.metrics]) + '\n'
    
    print('Aggregated results:')
    print(agg_res_str)
    