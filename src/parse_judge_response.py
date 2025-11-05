#!/usr/bin/env python3
import argparse
import re
import pandas as pd
from datasets import load_from_disk
import numpy as np

def extract_score_from_response(response: str) -> float:
    """
    Extract the numeric score from a response string.
    The score is expected to be in the format 'Final Score: X' where X is a number.
    Returns the score as a float if found, else None.
    """
    # The regex matches an integer or a float number after "Final Score:"
    match = re.search(r"Final Score:\s*([0-9]+(?:\.[0-9]+)?)", response)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None

def process_dataset(dataset, dataset_name: str, split: str = "train") -> dict:
    """
    Process a Hugging Face dataset to extract scores from the 'response' column.
    
    Args:
        dataset: A Hugging Face dataset (or DatasetDict) loaded via `load_dataset` or `load_from_disk`.
        dataset_name: Name/identifier for the dataset.
        split: Which split to process (default "train").
        
    Returns:
        A dictionary containing the dataset name, the number of responses processed,
        and the average score.
    """
    scores = []

    # Ensure the dataset has the required split.
    if split not in dataset:
        print(f"Dataset '{dataset_name}' does not have a '{split}' split. Skipping.")
        return {"dataset": dataset_name, "num_responses": 0, "avg_score": None, "std_score": None}

    # Iterate over each example in the split.
    for example in dataset[split]:
        response = example.get("response", "")
        if response:
            score = extract_score_from_response(response)
            if score is not None:
                scores.append(score)

    num_responses = len(scores)
    # avg_score = sum(scores) / num_responses if num_responses > 0 else None
    scores_avg, scores_std = np.mean(scores), np.std(scores)
    return {"dataset": dataset_name, "num_responses": num_responses, "avg_score": scores_avg, "std_score": scores_std}

def main():
    parser = argparse.ArgumentParser(
        description="Process Hugging Face datasets to summarize the average score from responses."
    )
    parser.add_argument(
        "datasets",
        nargs="+",
        help="List of Hugging Face dataset identifiers (or local paths)."
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to process (default: 'train')."
    )
    parser.add_argument(
        "--output_name",
        default="summary",
        help="Name of the output file (default: 'summary')."
    )
    args = parser.parse_args()

    results = []
    for ds_id in args.datasets:
        try:
            # Load the dataset. Depending on your dataset, you might need to specify a configuration.
            dataset = load_from_disk(ds_id)
            summary = process_dataset(dataset, ds_id, split=args.split)
            results.append(summary)
        except Exception as e:
            print(f"Error loading or processing dataset '{ds_id}': {e}")

    # Create a summary table using pandas.
    df = pd.DataFrame(results)
    print("\nSummary Table:")
    print(df.to_csv(index=False))
    # save csv to file
    df.to_csv(f"{args.output_name}.csv", index=False)

if __name__ == "__main__":
    main()