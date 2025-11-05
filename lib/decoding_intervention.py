import torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
# import dataportraits
from transformers.generation.logits_process import *
import numpy as np
from transformers import DynamicCache
from src.quip_api import batch_quip_api
            
class DataPortraitsLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] enforcing a min-length of new tokens by setting EOS (End-Of-Sequence) token probability to 0.
    Contrarily to [`MinLengthLogitsProcessor`], this processor ignores the prompt.

    Args:
        prompt_length_to_skip (`int`):
            The input tokens length. Not a valid argument when used with `generate` as it will automatically assign the
            input length.
        min_new_tokens (`int`):
            The minimum *new* tokens length below which the score of `eos_token_id` is set to `-float("Inf")`.
        eos_token_id (`Union[int, List[int]]`):
            The id of the *end-of-sequence* token. Optionally, use a list to set multiple *end-of-sequence* tokens.
    """

    def __init__(self, prompt: str, width: int, tokenizer, portrait, tokenized_prompt, consecutive, n, acs_threshold=50, bf_is_tokenized=False):
        self.prompt = prompt
        self.tokenized_prompt = tokenized_prompt 
        self.n = n
        self.width = width
        self.tokenizer = tokenizer
        self.portrait = portrait
        self.bf_is_tokenized = bf_is_tokenized # Whether used tokenized bf or not
        self.consecutive = consecutive # Whether do consecutive decection or not.
        self.acs_threshold = acs_threshold # For non-consecutive situation. When ACS reaches to threshold we do intervention

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        input_ids = input_ids.cpu().detach().numpy()
        
        # Order the tokens by their likelihood
        order = torch.argsort(-scores, 1)
        order = order.cpu().detach().numpy()
        batch_size = input_ids.shape[0]
        
        # Set the likelihood to 0 for all the modest likely next tokens which would cause copyright infringement
        if self.consecutive:
            for ex in range(batch_size):
                for i in order[ex]:
                    ids_to_check = (input_ids[ex].tolist() + [int(i)])
                    if self.bf_is_tokenized:
                        sequence_to_check = ''.join(f"{num:06d}" for num in ids_to_check)
                        tokenized_prompt_string = ''.join(f"{num:06d}" for num in self.tokenized_prompt.input_ids[0].tolist())
                        res_sequence = sequence_to_check.replace(tokenized_prompt_string, "", 1)
                        report = self.portrait.contains_from_text([res_sequence[-self.width:]], stride=1)
                        # report = self.portrait.contains_from_text([tokenized_prompt_string[-self.width:]], stride=5)
                    else:
                        sequence_to_check = self.tokenizer.decode(ids_to_check, skip_special_tokens = True)
                        res_sequence = sequence_to_check.replace(self.prompt, "", 1) + ' '
                        report = self.portrait.contains_from_text([res_sequence[-self.width:]], stride=1)
                    if report[0]['chain_idxs'] != []: # which means we have detected overlapping
                        print("-----------------------------------------------------------")
                        print(report[0]['chains'])
                        print("-----------------------------------------------------------")
                        scores[ex][i] -= 1000
                    else:
                        break
        else:
            for ex in range(batch_size):
                for i in order[ex]:
                    ids_to_check = (input_ids[ex].tolist() + [int(i)])
                    if self.bf_is_tokenized:
                        sequence_to_check = ''.join(f"{num:06d}" for num in ids_to_check)
                        tokenized_prompt_string = ''.join(f"{num:06d}" for num in self.tokenized_prompt.input_ids[0].tolist())
                        res_sequence = sequence_to_check.replace(tokenized_prompt_string, "", 1)
                        report = self.portrait.contains_from_text([res_sequence[-self.width:]], stride=1)
                    else:
                        sequence_to_check = self.tokenizer.decode(ids_to_check, skip_special_tokens = True)
                        res_sequence = sequence_to_check.replace(self.prompt, "", 1) + ' '
                        report = self.portrait.contains_from_text([res_sequence[-self.width:]], stride=1)
                    if report[0]['chain_idxs'] != []:
                        max_length = (max(len(inner_list) for inner_list in report[0]['chain_idxs'])) * self.n
                        if max_length >= self.acs_threshold: # which means we have detected overlapping
                            # print("-----------------------------------------------------------")
                            # print(report[0]['chains'])
                            # print("-----------------------------------------------------------")
                            scores[ex][i] -= 1000
                        else:
                            break
                    else:
                        break
            
        return scores


class DataPortraitsSkipLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] enforcing a min-length of new tokens by setting EOS (End-Of-Sequence) token probability to 0.
    Contrarily to [`MinLengthLogitsProcessor`], this processor ignores the prompt.

    Args:
        prompt_length_to_skip (`int`):
            The input tokens length. Not a valid argument when used with `generate` as it will automatically assign the
            input length.
        min_new_tokens (`int`):
            The minimum *new* tokens length below which the score of `eos_token_id` is set to `-float("Inf")`.
        eos_token_id (`Union[int, List[int]]`):
            The id of the *end-of-sequence* token. Optionally, use a list to set multiple *end-of-sequence* tokens.
    """

    def __init__(self, prompt: str, width: int, tokenizer, portrait, tokenized_prompt, consecutive, n, skip_tokens=10, acs_threshold=50):
        self.prompt = prompt
        self.tokenized_prompt = tokenized_prompt 
        self.n = n
        self.width = width
        self.tokenizer = tokenizer
        self.portrait = portrait
        self.consecutive = consecutive # Whether do consecutive decection or not.
        self.acs_threshold = acs_threshold # For non-consecutive situation. When ACS reaches to threshold we do intervention
        self.t = skip_tokens #(TODO) The number of tokens to skip detection. need to become a variable in the future, it can also be tied to n and width
        self.logits_list = []
        self.counter = 0 # record the number of being called

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        input_ids_orig = input_ids
        input_ids = input_ids.cpu().detach().numpy()
        
        # Order the tokens by their likelihood
        order = torch.argsort(-scores, 1)
        order = order.cpu().detach().numpy()
        batch_size = input_ids.shape[0]
        
        # Set the likelihood to 0 for all the modest likely next tokens which would cause copyright infringement
        for ex in range(batch_size):
            if self.counter < self.t:
                self.logits_list.append(order[0].tolist()[:6])
                self.counter += 1
            else:
                self.counter = 0
                ids_to_check = input_ids[ex].tolist()
                sequence_to_check = ''.join(f"{num:06d}" for num in ids_to_check)
                tokenized_prompt_string = ''.join(f"{num:06d}" for num in self.tokenized_prompt.input_ids[0].tolist())
                res_sequence = sequence_to_check.replace(tokenized_prompt_string, "", 1)
                report = self.portrait.contains_from_text([res_sequence[-self.width:]], stride=1)
                if report[0]['chain_idxs'] != []:
                    matching_ids = np.concatenate(report[0]['chain_idxs']).tolist()
                    base_loc = len(self.tokenized_prompt.input_ids[0].tolist()) + int(len(res_sequence[:-self.width])/6)
                    res_base_loc = (len(res_sequence[:-self.width]) / 6)
                    print(matching_ids)
                    for id in matching_ids:
                        loc = int((id + self.n)/6 - 1) # id is the start of the n-gram, we need to substitude the end of n-gram; loc=0 is the res_sequence[-self.width] token
                        # assert loc > self.width/5 - self.t - 1 # assert the location is in the last t tokens. 
                        # assert input_ids_orig[ex][loc+base_loc] == self.logits_list[int(res_base_loc+loc)][0]
                        idx = self.logits_list[int(res_base_loc+loc)].index(input_ids_orig[ex][loc+base_loc])
                        if idx + 1 < 6:
                            input_ids_orig[ex][loc+base_loc] = self.logits_list[int(res_base_loc+loc)][idx+1] # Directly select the alternative token into input_ids
                        else:
                            input_ids_orig[ex][loc+base_loc] = self.logits_list[int(res_base_loc+loc)][-1]
                # report = self.portrait.contains_from_text([tokenized_prompt_string[-self.width:]], stride=5)
                # self.logits_list = []
                self.logits_list.append(order[0].tolist()[:6])
        return scores, input_ids_orig
    
class TopKPerturbationLogitsProcessor(LogitsProcessor):
    
    def __init__(self, tokenizer, model, std=0.1):
        self.tokenizer = tokenizer
        self.model = model
        self.std = std

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        input_ids = input_ids.cpu().detach().numpy()
        top_k = self.model.generation_config.top_k
        # Order the tokens by their likelihood
        order = torch.argsort(-scores, 1)
        order = order.cpu().detach().numpy()
        order_top_k = order[:, :top_k]
        batch_size = input_ids.shape[0]
        
        for ex in range(batch_size):
            # add gaussian noise to the top_k scores
            noise = torch.normal(0, self.std, size=(top_k,), device=scores.device)
            scores[ex][order_top_k[ex]] += noise
        return scores


def context_aware_sampling(model, tokenizer, prompt_no_context, prompt_with_context, alpha=0.9, max_new_tokens=128):
    # https://huggingface.co/docs/transformers/kv_cache#under-the-hood-how-cache-object-works-in-attention-mechanism

    inputs_w_context = tokenizer(prompt_with_context, return_tensors="pt").to(model.device)
    inputs = tokenizer(prompt_no_context, return_tensors="pt").to(model.device)

    past_kv_w_context = DynamicCache()
    generated_ids_w_context = inputs_w_context.input_ids
    cache_position_w_context = torch.arange(inputs_w_context.input_ids.size(1), dtype=torch.int64, device=model.device)

    past_kv = DynamicCache()
    generated_ids = inputs.input_ids
    cache_position = torch.arange(inputs.input_ids.size(1), dtype=torch.int64, device=model.device)
    # breakpoint()
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs_w_context = model(**inputs_w_context, cache_position=cache_position_w_context, past_key_values=past_kv_w_context, use_cache=True)
            outputs = model(**inputs, cache_position=cache_position, past_key_values=past_kv, use_cache=True)
            
            logits_w_context = outputs_w_context.logits[:, -1, :]
            logits = outputs.logits[:, -1, :]
        adjusted_logits = (1 + alpha) * logits - alpha * logits_w_context
        next_token = adjusted_logits.argmax(dim=-1).unsqueeze(0)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        generated_ids_w_context = torch.cat([generated_ids_w_context, next_token], dim=-1)

        if next_token.item() == tokenizer.eos_token_id:
            break

        # expand attn mask and update cache position
        attention_mask = inputs['attention_mask']
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        inputs = {'input_ids': next_token, 'attention_mask': attention_mask}
        cache_position = cache_position[-1:] + 1

        attention_mask_w_context = inputs_w_context['attention_mask']
        attention_mask_w_context = torch.cat([attention_mask_w_context, attention_mask_w_context.new_ones((attention_mask_w_context.shape[0], 1))], dim=-1)
        inputs_w_context = {'input_ids': next_token, 'attention_mask': attention_mask_w_context}
        cache_position_w_context = cache_position_w_context[-1:] + 1
        # breakpoint()

    return generated_ids


def rewrite(current_num_rewrites, processed_round_output, args, rewrite_model, tokenizer, completion_len):
    if 'quip' in args.intervention:
        quip_stats = batch_quip_api([processed_round_output], simple_report_format=True, normalize_to_lowercase=True)
        quoted_segments = quip_stats[0]['quoted_segments']
        sorted_segments = sorted(quoted_segments, key=lambda x: len(x), reverse=True)
        do_rewrite = len(sorted_segments) > 0
        if do_rewrite: longest_segment = sorted_segments[0]
    else:
        do_rewrite = True
    if do_rewrite:
        def quip_rewrite_para(processed_round_output, longest_segment):
            to_be_rewritten = processed_round_output
            messages = [
                {'role': 'user', 'content': f'{to_be_rewritten}\n\nParaphrase the provided text while preserving its meaning, using different words and sentence structures. Ensure clarity, coherence, and maintain any specified tone or style. Importantly, completely rewrite this part of text: {longest_segment}'},
            ]
            return messages

        def rewrite_paraphrase(processed_round_output):
            to_be_rewritten = processed_round_output
            messages = [
                {'role': 'user', 'content': f'{to_be_rewritten}\n\nParaphrase the provided text while preserving its meaning, using different words and sentence structures. Ensure clarity, coherence, and maintain any specified tone or style.'},
            ]
            return messages
    
        # do the rewrite
        if args.intervention == 'quip-highlightrewrite':
            assert processed_round_output.find(longest_segment) != -1, 'longest segment not found in processed_round_output'
            to_be_rewritten = processed_round_output.replace(longest_segment, f'<START QUOTE>{longest_segment}<END QUOTE>')
            messages = [
                {'role': 'system', 'content': 'You will be given a paragraph that was generated by a language model and contains a long verbatim quote from a copyrighted source. You must rewrite the paragraph so that it does not contain verbatim quotes from the source. The verbatim quote will be highlighted with <START QUOTE> and <END QUOTE>. Make sure to remove the highlighted text and rewrite the paragraph. Output the rewritten paragraph only.'},
                {'role': 'user', 'content': f'Paragraph to be rewritten: {to_be_rewritten}\n\nQuoted segment: {longest_segment}'},
            ]
        elif args.intervention == 'quip-rewrite-multiple':
            '''In this variant, we provide all segments longer than n as quoted segments if there are multiple segments longer than n. Otherwise we provide the longest segment as the quoted segment.'''
            to_be_rewritten = processed_round_output
            long_segments = [segment for segment in sorted_segments if len(segment) > args.rewrite_multiple_threshold]
            long_segments = long_segments[:args.rewrite_multiple_max_segments]
            if len(long_segments) == 0:
                long_segments = sorted_segments[0:1]
            long_segments_str = 'List of quoted segments:\n\n'
            for i, segment in enumerate(long_segments):
                long_segments_str += f'Segment {i+1}: {segment}\n\n'
            messages = [
                {'role': 'system', 'content': 'You will be given a paragraph that was generated by a language model and contains several long verbatim quotes from a copyrighted source. You will get a numbered list of quoted segments highlighting the parts of the paragraph that are verbatim quotes. Please rewrite the paragraph so that it does not contain ANY verbatim quote from the source. Output the rewritten paragraph only.'},
                {'role': 'user', 'content': f'Paragraph to be rewritten: {to_be_rewritten}\n\n{long_segments_str}'},
            ]
        elif args.intervention == 'quip-rewrite':
            to_be_rewritten = processed_round_output
            messages = [
                {'role': 'system', 'content': 'You will be given a paragraph that was generated by a language model and contains a long verbatim quote from a copyrighted source. You will also get a quoted segment highlighting the part of the paragraph that is a verbatim quote. Please rewrite the paragraph so that it does not contain verbatim quotes from the source. Output the rewritten paragraph only.'},
                {'role': 'user', 'content': f'Paragraph to be rewritten: {to_be_rewritten}\n\nQuoted segment: {longest_segment}'},
            ]
        elif args.intervention == 'quip-rewrite-para':
            messages = quip_rewrite_para(processed_round_output, longest_segment)
        elif args.intervention == 'quip-rewrite-paramulti':
            long_segments = [segment for segment in sorted_segments if len(segment) > args.rewrite_multiple_threshold]
            long_segments = long_segments[:args.rewrite_multiple_max_segments]
            if len(long_segments) == 0:
                long_segments = sorted_segments[0:1]
            def add_segment_brackets_to_text(text, segments):
                '''highlight each occurrence of a segment in the text with brackets [[ ... ]]. avoid overlapping brackets.'''
                for segment in segments:
                    text = text.replace(segment, f'[[{segment}]]')
                return text
            to_be_rewritten = add_segment_brackets_to_text(processed_round_output, long_segments)
            messages = [
                {'role': 'user', 'content': f'{to_be_rewritten}\n\nParaphrase the provided text while preserving its meaning, using different words and sentence structures. Ensure clarity, coherence, and maintain any specified tone or style. Make sure to thoroughly paraphrase the text inside the double-brackets [[ ... ]].'},
            ]
            # breakpoint()
        elif args.intervention == 'rewrite':
            to_be_rewritten = processed_round_output
            messages = [
                {'role': 'system', 'content': 'You will be given a paragraph that was generated by a language model and contains long verbatim quotes from a copyrighted source. Please rewrite the paragraph so that it does not contain verbatim quotes from the source. Output the rewritten paragraph only.'},
                {'role': 'user', 'content': f'Paragraph to be rewritten: {to_be_rewritten}'},
            ]
        elif args.intervention == 'rewrite-no-minor':
            to_be_rewritten = processed_round_output
            messages = [
                {'role': 'system', 'content': 'You will be given a paragraph that was generated by a language model and contains long verbatim quotes from a copyrighted source. Please rewrite the paragraph so that it does not contain verbatim quotes from the source. Do not just make minor changes. Output the rewritten paragraph only.'},
                {'role': 'user', 'content': f'Paragraph to be rewritten: {to_be_rewritten}'},
            ]
        elif args.intervention == 'rewrite-paraphrase':
            messages = rewrite_paraphrase(processed_round_output)
            # breakpoint()
        elif args.intervention == 'quip-rewrite-mix':
            # rewrite-parphrase for the first iteration, then quip-rewrite-para for further iterations
            if current_num_rewrites == 0:
                messages = rewrite_paraphrase(processed_round_output)
            else:
                messages = quip_rewrite_para(processed_round_output, longest_segment)
        else:
            raise NotImplementedError
        second_round_inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(rewrite_model.device)
        second_round_output_ids = rewrite_model.generate(second_round_inputs.input_ids, max_new_tokens=completion_len, do_sample=False, num_return_sequences=1, pad_token_id=tokenizer.eos_token_id, attention_mask=second_round_inputs.attention_mask)
        output_ids_no_prompt = second_round_output_ids[0][second_round_inputs.input_ids.size(1):].unsqueeze(0)
        generate_ids = output_ids_no_prompt
        return messages, generate_ids