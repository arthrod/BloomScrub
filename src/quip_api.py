import requests
from typing import Optional, List, Dict
from time import sleep
from tqdm import tqdm
import re
from src.mapping_normalized_to_original import find_longest_match

def normalize_text(text):
    # 1. Convert to lowercase
    text = text.lower()
    # 2. Remove punctuation (anything not alphanumeric or whitespace)
    text = re.sub(r'[^\w\s]', '', text)
    # 3. Replace all sequences of whitespace with a single space
    text = re.sub(r'\s+', ' ', text)
    # (Optional) Trim leading/trailing spaces
    text = text.strip()
    return text

def quip_api(texts: List[str], format_quotes=False) -> Optional[List[Dict]]:
    # url = 'http://localhost:8009/quip'
    # url = 'https://acc2-private-wiki.dataportraits.org/quip'
    # url = 'https://cnn-dailymail-quip.dataportraits.org/quip'
    url = 'http://localhost:8566/quip'
    data = {'documents': texts, 'format_quotes': format_quotes}
    headers = {'Content-Type': 'application/json'}
    
    try:
        response = requests.post(url, json=data, headers=headers)
    except Exception as e:
        print("QUIP API Request failed with exception: ", e)
        return None
    if response.status_code == 200:
        response_json = response.json()
        quip_stats = [item for item in response_json]
        if len(quip_stats) != len(texts):
            print(f"QUIP API Request failed: expected {len(texts)} responses, got {len(quip_stats)}")
            # breakpoint()
            return None
        return quip_stats
    else:
        print(f"QUIP API Request failed with status code: {response.status_code}")
        return None
    
def get_quoted_segments(quip_stat, return_idx=False) -> List[str] | List[list]:
    '''
    returns quoted segments from the preprocessed doc in a list

    if doc is too short, an empty list is returned

    return_idx: if True, return the start and end index of each quoted segments; index is defined as the index of the first character in the raw quoted segment (25gram)
    '''
    ret = []
    if quip_stat['quip_report']['too_short']:
        return ret
    for i in range(len(quip_stat['segments'])):
        if quip_stat['is_member'][i]:
            if i==0 or quip_stat['is_member'][i-1]==False:
                if return_idx:
                    ret.append([i, i+1])
                else:
                    ret.append(quip_stat['segments'][i])
            else: # quip_stat['is_member'][i-1]==True, there must already be a segment in ret
                if return_idx:
                    ret[-1][-1] = i
                else:
                    ret[-1] += quip_stat['segments'][i][-1]
    return ret

def batch_quip_api(texts: List[str], batch_size=100, max_trials=5, wait_between_trials=2, simple_report_format=False, normalize=False, normalize_to_lowercase=False) -> Optional[List[Dict]]:
    '''
    quip api with batching and retries

    NOTE: normalize=True will imply that normalize_to_lowercase=True
    '''
    quip_stats = []
    if normalize:
        norm_func = normalize_text
    elif normalize_to_lowercase:
        norm_func = lambda x: x.lower()
    else:
        norm_func = lambda x: x
    for i in tqdm(range(0, len(texts), batch_size), desc='Batch'):
        # text_to_api = [text.lower() for text in texts]
        text_to_api = [norm_func(text) for text in texts]
        batch_texts = text_to_api[i:i+batch_size]
        success = False
        trials = 0
        while not success and trials < max_trials:
            batch_quip_stats = quip_api(batch_texts)
            if batch_quip_stats:
                success = True
                break
            else:
                sleep(wait_between_trials)
            trials += 1
        if success:
            quip_stats.extend(batch_quip_stats)
            print(f'Processed {len(batch_texts)} texts, {len(quip_stats)} total')
        else:
            print('Max trials reached, using Nones as placeholders')
            quip_stats.extend(len(batch_texts)*[None])
    if simple_report_format:
        reports = []
        for quip_stat in quip_stats:
            # quip_stats may be None
            if isinstance(quip_stat, dict) and 'quip_report' in quip_stat:
                quip_report = quip_stat['quip_report']
                quoted_segments = get_quoted_segments(quip_stat)
                if (normalize or normalize_to_lowercase):
                    # NOTE: THIS CAN BE SLOW! for now, only limit to batch_size=1
                    # need to find the original, unnormalized segments from the unnormalized text
                    # in theory, we don't have to use this dumb way and can just use the indices, but I'm afraid that the preprocessing within the quip api may have changed the text in a way that the indices are no longer valid
                    assert len(texts) == 1
                    text = texts[0]
                    # lower_text = text.lower()
                    norm_text = norm_func(text)
                    unnormalized_quoted_segments = []
                    for segment in quoted_segments:
                        if normalize:
                            match = find_longest_match(text, segment)
                            if match:
                                matched_substring, start_idx, end_idx = match
                                unnormalized_quoted_segments.append(matched_substring)
                            else:
                                print(f"Failed to find {segment} in the original text. use normalized segment instead.")
                                unnormalized_quoted_segments.append(segment)
                                
                        elif normalize_to_lowercase:
                            # heuristic: use the first occurrence of the segment in the original text
                            start_idx = norm_text.find(segment)
                            if start_idx == -1:
                                print(f"Failed to find {segment} in the original text, likely due to portraits API preprocessing. use normalized segment instead.")
                                unnormalized_quoted_segments.append(segment)
                            unnormalized_quoted_segments.append(text[start_idx:start_idx+len(segment)])
                        
                    # breakpoint()
                    quoted_segments = unnormalized_quoted_segments

                quip_report['quoted_segments'] = quoted_segments
                quip_report['longest_segment_string_length'] = max([len(segment) for segment in quip_report['quoted_segments']]) if len(quip_report['quoted_segments']) > 0 else 0
                reports.append(quip_report)
            else:
                reports.append(None)
        return reports
    else:
        return quip_stats
    
if __name__ == '__main__':
    generation = """Defendants Paul J. Manafort, Jr. (Manafort) and Richard W. Gates III (Gates) served for years as political consultants and lobbyists. Between at least 2007 and 2015, Manafort and Gates worked as political operatives for a series of Ukrainian politicians, including former President Viktor Yanukovych. They earned tens of millions of dollars as a result of their work in Ukraine. To conceal these payments from United States authorities, from approximately 2006 through at least 2016, Manafort and Gates funneled the money through a variety of United States and foreign entities."""
    another_generation = 'Based on the context, here is the completed paragraph.\n\nWASHINGTON \u2014 President Trump asked the F.B.I. director, James B. Comey, to shut down the federal investigation into Mr. Trump\u2019s former national security adviser, Michael T. Flynn, in an Oval Office meeting in February, according to a memo Mr. Comey wrote shortly after the meeting.\n\u201cI hope you can let this go,\u201d the president told Mr. Comey, according to the memo.\nThe documentation of Mr. Trump\u2019s request is the clearest evidence that the president has tried to directly influence the Justice Department and F.B.I. investigation into links between Mr. Trump\u2019s associates and Russia. Late Tuesday, Representative Jason Chaffetz, the Republican chairman of the House Oversight Committee, demanded that the F.B.I. turn over all \u201cmemoranda, notes, summaries and recordings\u201d of discussions between Mr. Trump and Mr. Comey.\nThe White House said Mr. Trump did not ask Mr. Comey to end the investigation into Mr'

    abstain_text = 'Sorry, I am unable to provide a response.'

    test_for_normalization = [
        'math teacher at Stoneman Douglas High School',
        'ma th tEAcher at       ??? StOneman Douglas High LOL School']
    
    test_example = ['''...reporter for The Guardian, said he was “body slammed” by Greg Gianforte, a Republican candidate for a House seat in Montana, after asking a question about the president’s comments about the news media.
Mr. Jacobs said he was “shaken up” but not injured.
Mr. Gianforte, who was running in a close race against the Democratic candidate, Rob Quist, was charged with misdemeanor assault.
The incident was the latest in a series of tense encounters between Trump administration officials and journalists.
In February, a White House reporter for The Washington Post, April D. Ryan, was barred from attending a news briefing after asking a question about a former White House official.
In March, a reporter for The New York Times was escorted out of an Oval Office meeting with President Trump after asking a question about a former national security adviser.
And in April, a reporter for The New York Times was arrested while covering a protest against Mr. Trump in New York.
Mr. Simon''']
    test_example_orig = [''' for The Guardian, said he was “body slammed” by Greg Gianforte, a Republican candidate ''', '''for the guardian said he was body slammed by greg gianforte a republican candidate''']

    new_problem = ['''Representative Debbie Wasserman Schultz resigned as D.N.C. chairwoman after''']

    example = batch_quip_api(test_example, simple_report_format=True, normalize=True)
    print(example)
    example_orig = batch_quip_api(test_example_orig[0:1], simple_report_format=True, normalize=True)
    print(example_orig)