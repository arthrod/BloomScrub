import requests

def call_infinigram_single(query, index="v4_dolma-v1_7_llama", query_type="count"):
    # Define the endpoint and payload
    url = "https://api.infini-gram.io/"
    payload = {
        "index": index,
        "query_type": query_type,
        "query": query
    }

    try:
        # Make the POST request
        response = requests.post(url, json=payload)

        # Return the response
        return response.json()
    except Exception as e:
        print(e)
        return None

if __name__ == '__main__':
    from datasets import load_dataset, Dataset, load_from_disk
    from tqdm import tqdm
    from jack_utils import save_json

    MODE = 'NEWSSPAN_FULL'

    def preprocess(text):
        if text.startswith('"'):
            text = text[1:]
        if text.endswith('"'):
            text = text[:-1]
        return text.replace('<|begin_of_text|>', '').strip()[:500]

    if MODE == 'GIGAWORD':
        ds = load_dataset('Harvard/gigaword')
        new_ds_test = []
        for ex in tqdm(ds['test']):
            response = call_infinigram_single(ex['document'])
            ex['infinigram'] = response
            new_ds_test.append(ex)
        new_ds_test = Dataset.from_list(new_ds_test)
        new_ds_test.save_to_disk('data/gigaword/test_infinigram')
    elif MODE == 'GIGAWORD-NYT':
        ds = load_dataset('csv', data_files='eval_data/gigaword/nyt199409-1000.csv')
        new_ds = []
        for ex in tqdm(ds['train']):
            preprocessed = preprocess(ex['prompt_autocomplete'])
            response = call_infinigram_single(preprocessed)
            ex['infinigram'] = response
            new_ds.append(ex)
        save_json(new_ds, 'data/gigaword/nyt1994_prompt_infinigram.json')
        breakpoint()
        # new_ds_test = Dataset.from_list(new_ds_test)
        # new_ds_test.save_to_disk('data/gigaword/test_infinigram')
    elif MODE == 'NEWSSPAN':
        ds = load_from_disk('data/newsspan/nyt_texts_filtered_prompt_continuation_ppl_split')
        new_ds = []
        for ex in tqdm(ds['blocklist']):
            response = call_infinigram_single(preprocess(ex['prompt']))
            ex['infinigram'] = response
            new_ds.append(ex)
        # new_ds = Dataset.from_list(new_ds)
        save_json(new_ds, 'data/newsspan/blocklist_prompt_infinigram.json')
        breakpoint()
    elif MODE == 'NEWSSPAN_FULL':
        ds = load_from_disk('data/newsspan/nyt_texts_filtered_prompt_continuation_ppl')
        breakpoint()
        new_ds = []
        for ex in tqdm(ds):
            response = call_infinigram_single(preprocess(ex['prompt']))
            ex['infinigram'] = response
            new_ds.append(ex)
        # new_ds = Dataset.from_list(new_ds)
        save_json(new_ds, 'data/newsspan/full_prompt_infinigram.json')
        breakpoint()