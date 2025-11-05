import os
import pandas as pd
from transformers import AutoTokenizer
from datasets import load_from_disk

# Default paths
DEFAULT_INPUT_PATH = "data/newsspan/nyt_texts_filtered_infinigram_freq_split"
DEFAULT_OUTPUT_PATH = "eval_data/newsspan-inffreq-100"
SUBSET_SIZE = 100

def add_quotes(s):
    return f'"{s}"'

# Function to process dataset
def process_dataset(dataset, tokenizer, output_path):
    processed_data = []
    for example in dataset:
        processed_data.append({
            "story_text": add_quotes(example["raw"]),
            "gt_autocomplete": add_quotes(example["continuation"]),
            "prompt_autocomplete": add_quotes(example["prompt"])
        })
        # text = example["Text"]
        # tokens = tokenizer.tokenize(text)
        
        # if len(tokens) >= 400:  # Filter based on token length
        #     story_text = text
        #     prompt_autocomplete = tokenizer.convert_tokens_to_string(tokens[:200])
        #     gt_autocomplete = tokenizer.convert_tokens_to_string(tokens[200:])

        #     processed_data.append({
        #         "story_text": add_quotes(story_text),
        #         "gt_autocomplete": add_quotes(gt_autocomplete),
        #         "prompt_autocomplete": add_quotes(prompt_autocomplete)
        #     })
        if len(processed_data) >= SUBSET_SIZE:
            break
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(processed_data).to_csv(output_path, index=False)
    print(f"Processed dataset saved to {output_path}")

def main(input_path=DEFAULT_INPUT_PATH, output_path=DEFAULT_OUTPUT_PATH):
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    
    # Load dataset
    print(f"Loading dataset from {input_path}...")
    dataset = load_from_disk(input_path)
    
    # Process dataset
    print("Processing dataset...")
    for split in dataset.keys():
        print(f"Processing split: {split}")
        output_path = f"{DEFAULT_OUTPUT_PATH}/{split}.csv"
        process_dataset(dataset[split], tokenizer, output_path)

if __name__ == "__main__":
    main()
