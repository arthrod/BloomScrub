import re

def build_normalized_mapping(text):
    """
    Build a normalized version of `text` (lowercase, remove punctuation, collapse whitespace)
    while keeping track of where each character in `text` lands in the normalized string.

    Returns:
      normalized_text (str): the fully normalized text (spaces not stripped at ends).
      norm_map (list of int or None): norm_map[i] is the index in `normalized_text`
        that character i in `text` contributed to, or None if that character
        was removed or merged (e.g., punctuation or extra whitespace).
    """
    norm_map = [None] * len(text)
    normalized_chars = []
    
    last_was_space = False  # track whether the last output character was a space
    current_norm_index = 0  # position in the normalized string

    for i, ch in enumerate(text):
        if ch.isalnum():
            # Keep alphanumeric (lowercased)
            normalized_chars.append(ch.lower())
            norm_map[i] = current_norm_index
            current_norm_index += 1
            last_was_space = False
        elif ch.isspace():
            # Collapse sequences of whitespace to a single space
            if not last_was_space and len(normalized_chars) > 0:
                normalized_chars.append(' ')
                norm_map[i] = current_norm_index
                current_norm_index += 1
                last_was_space = True
            else:
                norm_map[i] = None
        else:
            # Punctuation (or anything else) is removed
            norm_map[i] = None

    # Turn the list of characters into a single string
    normalized_text = "".join(normalized_chars)
    # Not stripping to avoid complicating the index mapping at ends
    return normalized_text, norm_map

def map_back_to_original(norm_map, norm_start, norm_end):
    """
    Given a segment [norm_start..norm_end) in the normalized text,
    find which slice of the original text maps to that segment.
    
    Returns (orig_start, orig_end) as inclusive bounds, or (None, None) if not found.
    """
    orig_start = None
    orig_end = None
    
    for i, mapped_idx in enumerate(norm_map):
        # If we haven't set orig_start yet, check if this is the beginning
        if mapped_idx == norm_start and orig_start is None:
            orig_start = i
        # For the end, we want the character that mapped to norm_end - 1
        if mapped_idx == (norm_end - 1):
            orig_end = i
    
    if orig_start is not None and orig_end is not None:
        return orig_start, orig_end
    return None, None

def find_longest_match(original_text, snippet):
    """
    Find a single, longest match in `original_text` for the given normalized `snippet`.
    If there are multiple matches, the one with the largest character span in the original
    text is returned.
    
    Returns:
       (matched_substring, start_index, end_index)
    or:
       None
    if no match is found.
    """
    # 1. Build the normalized text and mapping
    normalized_text, norm_map = build_normalized_mapping(original_text)
    
    # 2. Search for the snippet in the normalized text
    pattern = re.escape(snippet)
    all_matches = list(re.finditer(pattern, normalized_text))

    if not all_matches:
        return None  # No occurrence found in normalized text

    # 3. Find the longest original-text span among all matches
    longest_span = -1
    best_result = None

    for match in all_matches:
        norm_start, norm_end = match.span()  # [norm_start, norm_end)

        orig_start, orig_end = map_back_to_original(norm_map, norm_start, norm_end)
        if orig_start is not None and orig_end is not None:
            length = (orig_end - orig_start + 1)
            if length > longest_span:
                longest_span = length
                matched_substring = original_text[orig_start:orig_end+1]
                best_result = (matched_substring, orig_start, orig_end)

    return best_result

# -------------- EXAMPLE USAGE --------------
if __name__ == "__main__":
    text = "Hello,   world!   This is an example..."
    snippet = "world this"  # normalized snippet

    text = '''Jim Gard, a math teacher at Stoneman Douglas High School, said in an interview that Mr. Cruz was a student in his class during the first semester of the 2016-17 school year. In the class, he was quiet and not disruptive, Mr. Gard said.'''
    snippet = '617 school year i'

    result = find_longest_match(text, snippet)
    if result is None:
        print(f"No match found for snippet '{snippet}'")
    else:
        matched_substring, start_idx, end_idx = result
        print(f"Found longest snippet '{snippet}' in original text:")
        print(f"  Original substring: '{matched_substring}'")
        print(f"  At indices: [{start_idx}..{end_idx}]")
        print(f"  Verifying: original_text[{start_idx}:{end_idx+1}] = '{text[start_idx:end_idx+1]}'")

# # -------------- EXAMPLE USAGE --------------
# if __name__ == "__main__":
#     # text = "Hello,   world!   This is an example..."
#     # Suppose we have a normalized snippet
#     # snippet = "world this"  # this snippet should appear as "world!   This" in the original text

#     text = '''Jim Gard, a math teacher at Stoneman Douglas High School, said in an interview that Mr. Cruz was a student in his class during the first semester of the 2016-17 school year. In the class, he was quiet and not disruptive, Mr. Gard said.'''
#     snippet = '201617 school year in'

#     matches = find_normalized_snippet_in_original(text, snippet)
#     for (matched_substring, start_idx, end_idx) in matches:
#         print(f"Found snippet '{snippet}' in original text:")
#         print(f"  Original substring: '{matched_substring}'")
#         print(f"  At indices: [{start_idx}..{end_idx}]")
#         print(f"  Verifying: original_text[{start_idx}:{end_idx+1}] = '{text[start_idx:end_idx+1]}'")