import re

def reverse_ptb_tokenizer(tokens):
    # Unescape special tokens
    replacements = {
        "-LRB-": "(",
        "-RRB-": ")",
        "-LCB-": "{",
        "-RCB-": "}",
        "-LSB-": "[",
        "-RSB-": "]",
        "``": "\"",
        "''": "\"",
        "`": "'"
    }
    text = " ".join(tokens)
    
    # Replace escaped sequences
    for escaped, original in replacements.items():
        text = text.replace(escaped, original)
    
    # Fix spaces before punctuation
    text = re.sub(r" \.", ".", text)
    text = re.sub(r" \,", ",", text)
    text = re.sub(r" \!", "!", text)
    text = re.sub(r" \?", "?", text)
    text = re.sub(r" :", ":", text)
    text = re.sub(r" ;", ";", text)
    
    # Fix contractions (e.g., "n 't" -> "n't")
    text = re.sub(r" n't", "n't", text)
    text = re.sub(r" 're", "'re", text)
    text = re.sub(r" 's", "'s", text)
    text = re.sub(r" 'd", "'d", text)
    text = re.sub(r" 'll", "'ll", text)
    text = re.sub(r" 've", "'ve", text)
    text = re.sub(r" 'm", "'m", text)
    
    # Remove double spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

# Example usage
tokens = ["-LRB-", "This", "is", "an", "example", ".", "-RRB-", "It", "'s", "fine", "."]
reversed_text = reverse_ptb_tokenizer(tokens)
print(reversed_text)
