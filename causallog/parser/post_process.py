"""
Template post-processing functions.
"""

import regex as re


def correct_single_template(template, user_strings=None):
    """
    Apply post-processing rules to template.
    
    Rules:
    - DS (Double Space): Remove extra spaces
    - DG (Digit): Replace pure digits with <*>
    - WV (Word concatenated with Variable): Merge word+variable
    - DV (Dot-separated Variables): Merge consecutive variables with dots
    - CV (Consecutive Variables): Merge consecutive variables
    
    Args:
        template: Template string to process
        user_strings: Optional user-defined strings to replace
        
    Returns:
        Processed template string
    """
    path_delimiters = {
        r'\s', r'\,', r'\!', r'\;', r'\:',
        r'\=', r'\|', r'\"', r'\'',
        r'\[', r'\]', r'\(', r'\)', r'\{', r'\}'
    }
    token_delimiters = path_delimiters.union({
        r'\.', r'\-', r'\+', r'\@', r'\#', r'\$', r'\%', r'\&',
    })

    # Apply DS: remove extra spaces
    template = template.strip()
    template = re.sub(r'\s+', ' ', template)

    # Tokenize for remaining rules
    tokens = re.split('(' + '|'.join(token_delimiters) + ')', template)
    new_tokens = []
    
    for token in tokens:
        # Apply DG: replace pure digits
        if re.match(r'^\d+$', token):
            token = '<*>'

        # Apply WV: merge word+variable
        if re.match(r'^[^\s\/]*<\*>[^\s\/]*$', token):
            if token != '<*>/<*>':
                token = '<*>'

        new_tokens.append(token)

    template = ''.join(new_tokens)

    # Apply DV: merge dot-separated variables
    while True:
        prev = template
        template = re.sub(r'<\*>\.<\*>', '<*>', template)
        if prev == template:
            break

    # Apply CV: merge consecutive variables (must be done last)
    while True:
        prev = template
        template = re.sub(r'<\*><\*>', '<*>', template)
        if prev == template:
            break

    # Additional cleanup patterns
    cleanup_patterns = [
        (" #<*># ", " <*> "),
        (" #<*> ", " <*> "),
        ("<*>:<*>", "<*>"),
        ("<*>#<*>", "<*>"),
        ("<*>/<*>", "<*>"),
        ("<*>@<*>", "<*>"),
        ("<*>.<*>", "<*>"),
        (' "<*>" ', ' <*> '),
        (" '<*>' ", " <*> "),
        ("<*><*>", "<*>")
    ]
    
    for old, new in cleanup_patterns:
        while old in template:
            template = template.replace(old, new)
    
    return template

