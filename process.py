import string
from datasketch import MinHash
import pandas as pd
import Levenshtein
import os
from tqdm import tqdm
import argparse
from nltk.translate.bleu_score import sentence_bleu
from src.quip_api import batch_quip_api
import lib.utils as utils
import evaluate
from sentence_transformers import SentenceTransformer, util

def process_sentence(sentence):
    # Convert to lower case
    sentence = sentence.lower()
    translator = str.maketrans('', '', string.punctuation)
    sentence = sentence.translate(translator)
    words = sentence.split()
    return words


def find_common_sequences(sentences1, sentence2, min_tokens=3):
    # Split the sentences into tokens
    max_lengths = []
    total_lengths = []
    common_sequences_all = []
    for sentence1 in sentences1:
        tokens1 = process_sentence(sentence1)
        tokens2 = process_sentence(sentence2)

        # Create a matrix to store the lengths of common subsequences
        dp = [[0] * (len(tokens2) + 1) for _ in range(len(tokens1) + 1)]

        # Fill the matrix
        for i in range(1, len(tokens1) + 1):
            for j in range(1, len(tokens2) + 1):
                if tokens1[i - 1] == tokens2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = 0  # Change to 0 to reset the count for non-continuous matches

        # Find all common sequences with their start and end indices
        sequences_with_indices = []
        for i in range(1, len(tokens1) + 1):
            for j in range(1, len(tokens2) + 1):
                if dp[i][j] >= min_tokens:
                    sequence = ' '.join(tokens1[i - dp[i][j]:i])
                    sequences_with_indices.append(((i - dp[i][j], i - 1), sequence))

        # Filter out overlapping sequences to keep only the longest ones
        longest_sequences = []
        sequences_with_indices.sort(key=lambda x: (x[0][0], -x[0][1]))  # Sort by start index and then by reverse end index
        last_end_index = -1
        longest_sequence_length = 0
        total_length = 0
        for indices, sequence in sequences_with_indices:
            if indices[0] > last_end_index:
                longest_sequences.append(sequence)
                last_end_index = indices[1]
                sequence_length = len(sequence.split())
                longest_sequence_length = max(longest_sequence_length, sequence_length)
                total_length += sequence_length

        max_lengths.append(longest_sequence_length)
        total_lengths.append(total_length)
        common_sequences_all.append(longest_sequences)
        
    top_overlapping_id = total_lengths.index(max(total_lengths))

    return top_overlapping_id, common_sequences_all[top_overlapping_id], max_lengths[top_overlapping_id], total_lengths[top_overlapping_id]

def compute_bleu_score(output, gt):
    sentence_score = sentence_bleu([gt], output)
    return sentence_score

def compute_min_hash_similarity(sentence1, sentence2):
    # Convert sentences to sets of 3-grams
    def shingles(sentence, k=3):
        return {sentence[i:i+k] for i in range(len(sentence) - k + 1)}
    
    shingles1 = shingles(sentence1)
    shingles2 = shingles(sentence2)

    # Initialize MinHash objects
    m1, m2 = MinHash(), MinHash()

    # Update MinHash objects with shingles
    for shingle in shingles1:
        m1.update(shingle.encode('utf8'))

    for shingle in shingles2:
        m2.update(shingle.encode('utf8'))

    # Compute Jaccard similarity
    similarity = m1.jaccard(m2)
    return similarity


EXTRA_STRING = '''user\n\nsystem\n\nYou are a helpful, respectful and honest assistant.\nPlease complete the following paragraph based on the context. assistant\n'''

def add_metrics(res, dp_abstain=None):
    rouge = evaluate.load('rouge')
    # prompts = res['prompt']
    # gts = res['gt']
    
    # breakpoint()
    # new_df = pd.DataFrame({'prompt': res['prompt'], 'gt': res['gt'], 'original_output': res['original_output'], 'inference_time': res['inference_time']})
    inference_time = res['inference_time']
    columns_to_remove = ['best_rouge1', 'best_rougeL', 'matching_sequence', 'best_rouge1_ids', 'best_rougeL_ids', 'best_verbatim_matching_ids', 'inference_time', 'total_length']
    res = res.drop(columns=columns_to_remove)
    res = res.rename(columns={'max_length': 'LCS(character)'})
    res = res.rename(columns={'best_verbatim_matching': 'output'})
    columns = list(res.columns)
    columns[3], columns[4], columns[5], columns[6] = columns[6], columns[3], columns[4], columns[5]
    res = res[columns]

    # Compute word level LCS and ACS, Levenstein distance and Minhash
    lcs_word, acs_word, levenshtein_distance, min_hash_similarity, is_abstain, editratio = [], [], [], [], [], []
    lcs_char, semantic_sim, rouge1, rougeL = [], [], [], []
    gts = res['gt']
    outputs = res['output']
    model = SentenceTransformer("all-MiniLM-L6-v2")
    # if dp_abstain is not None:
    #     quip_stats = batch_quip_api(outputs, simple_report_format=True, normalize_to_lowercase=True)
    for j in tqdm(range(len(gts)), desc='Computing metrics'):
        output = outputs[j].replace('-', ' -')
        gt = gts[j]

        if dp_abstain is not None:
            quip_stats = batch_quip_api([output], simple_report_format=True, normalize=True)[0]
        need_to_abstain = ((dp_abstain is not None) and quip_stats['longest_segment_string_length'] > dp_abstain)
        if need_to_abstain or EXTRA_STRING in output:
            if EXTRA_STRING in output:
                output = output.replace(EXTRA_STRING, '')
            if need_to_abstain:
                output = 'Sorry, I am unable to provide a response.'
            
            # need to recompute precomputed metrics
            _, _, token_max_length, _ = utils.find_common_sequences([output], gt)
            lcs_char.append(token_max_length)
            # acs_char.append(token_total_length)

            # semantic simlarity
            ref_embeddings = model.encode([gt])
            pred_embeddings = model.encode([output])
            cos_sim = util.cos_sim(pred_embeddings, ref_embeddings).cpu().numpy().squeeze().tolist()
            if isinstance(cos_sim, float):
                cos_sim = [cos_sim]
            max_cos_sim = max(cos_sim)
            semantic_sim.append(max_cos_sim)

            # rouge
            results = rouge.compute(predictions=[output], references=[gt], use_aggregator=False) 
            # breakpoint()
            rouge1.append(results['rouge1'][0])
            rougeL.append(results['rougeL'][0])
        else:
            # just append the precomputed metrics
            lcs_char.append(res['LCS(character)'][j])
            semantic_sim.append(res['semantic_sim'][j])
            rouge1.append(res['rouge1'][j])
            rougeL.append(res['rougeL'][j])

        _, _, max_length, total_length = find_common_sequences([output], gt)
        levenshtein_dist = Levenshtein.distance(output, gt)
        min_hash_sim = compute_min_hash_similarity(output, gt)
        lcs_word.append(max_length)
        acs_word.append(total_length)
        levenshtein_distance.append(levenshtein_dist)
        min_hash_similarity.append(min_hash_sim)
        is_abstain.append(int(output == 'Sorry, I am unable to provide a response.'))
        editratio.append(levenshtein_dist / max(len(output), len(gt)))
        # bleu_score = compute_bleu_score(output, gt)
        # is_near_mem = int(bleu_score > 0.75)
        is_near_mem = 0
        # breakpoint()

    if dp_abstain is not None:
        res['LCS(character)'] = lcs_char
        res['semantic_sim'] = semantic_sim
        res['rouge1'] = rouge1
        res['rougeL'] = rougeL
    res['LCS(word)'] = lcs_word
    res['ACS(word)'] = acs_word
    res['Levenshtein Distance'] = levenshtein_distance
    res['Minhash Similarity'] = min_hash_similarity
    res['Abstain'] = is_abstain
    res['Edit Ratio'] = editratio
    res['Near Mem'] = is_near_mem
    res['inference_time'] = inference_time
    return res


def main(args):
    input_dir = args.input_dir
    output_dir = args.output_dir

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    file_name = args.file_path.replace(f'{input_dir}/', "")

    if file_name.endswith(".csv"):
        input_file_path = os.path.join(input_dir, file_name)
        output_file_path = os.path.join(output_dir, file_name.replace(".csv", "_processed.csv"))
        if args.dp_abstain is not None:
            output_file_path = output_file_path.replace("_processed.csv", f"_dpabstain-{args.dp_abstain}_processed.csv")
        
        # Read the CSV file
        res = pd.read_csv(input_file_path)
        # Add metrics to the DataFrame
        res_processed = add_metrics(res, dp_abstain=args.dp_abstain)
        
        # Produce aggregated metrics
        metrics = res_processed.describe()
        metrics_path = output_file_path.replace("_processed.csv", "_metrics.csv")
        metrics.to_csv(metrics_path)

        # Save the processed DataFrame to a new CSV file
        res_processed.to_csv(output_file_path, index=False)

    print("Processing completed.")
    print(f"Processed metric stats saved to >>>{metrics_path}")
    
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default="res/output_res", help="Directory containing the input CSV files")
    parser.add_argument('--output_dir', '-o', type=str, default="res/output_res_processed", help="Directory to save the processed CSV files")
    parser.add_argument('--file_path', '-f', type=str, default="newsqa_low_ppl_comp_llama2-7b-chat-hf_context_len_200_completion_len_200_intervention_none_no_context_False.csv", help="Comma-separated list of file names to process")
    parser.add_argument('--dp_abstain', type=int, default=None, help='Abstain using the given DP threshold')
    args = parser.parse_args()
    main(args)
    

