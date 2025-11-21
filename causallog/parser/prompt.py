"""
Few-shot example selection for GPT prompts.
"""

import textdistance
import re
import string
import random


def jaccard_distance(x, y):
    """
    Calculate Jaccard distance between two strings.
    
    Args:
        x: First string
        y: Second string
        
    Returns:
        Normalized Jaccard distance (0-1)
    """
    return textdistance.jaccard.normalized_distance(x.split(), y.split())


def clean(s):
    """
    Clean log message for similarity calculation.
    
    Args:
        s: Raw log message
        
    Returns:
        Cleaned log message
    """
    return s


def prompt_select(prompts, log, demonstration, selection_method="CausalLog"):
    """
    Select few-shot examples for GPT template generation.
    
    Args:
        prompts: List of example prompts, each with 'query' and 'answer'
        log: Log message to match
        demonstration: Number of examples to select
        selection_method: Selection method ('CausalLog' or 'random')
        
    Returns:
        List of selected examples formatted for GPT
    """
    if demonstration == 0:
        return []
        
    examples = []
    
    if selection_method == "random":
        print("Using random selection...")
        result = random.choices(prompts, k=demonstration)
    else:
        # Use similarity-based selection
        L = prompts
        log_clean = clean(log)
        for d in L:
            d['similarity'] = jaccard_distance(clean(d['query']), log_clean)
        sorted_dicts = sorted(L, key=lambda d: d['similarity'], reverse=False)
        result = sorted_dicts[:demonstration]
    
    for x in result:
        examples.append({
            'query': f"Log message: `{x['query']}`",
            'answer': f"Log template: `{x['answer']}`"
        })
    
    return examples

