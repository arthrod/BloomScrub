'''treat first 200 tokens as prompt, 200 to 400 as continuation. '''

from datasets import load_from_disk, Dataset
from transformers import AutoTokenizer
from tqdm import tqdm
CUTOFF = 200

if __name__ == '__main__':
    ds = load_from_disk('data/newsspan/nyt_texts_filtered')
    tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')

    new_ds = []
    for ex in tqdm(ds):
        tokenized = tokenizer(ex['raw'])['input_ids']
        if len(tokenized) < 2*CUTOFF:
            continue
        ex['prompt'] = tokenizer.decode(tokenized[:CUTOFF])
        ex['continuation'] = tokenizer.decode(tokenized[CUTOFF:2*CUTOFF])

        new_ds.append(ex)
    new_ds = Dataset.from_list(new_ds)
    new_ds.save_to_disk('data/newsspan/nyt_texts_filtered_prompt_continuation')

