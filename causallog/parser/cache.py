"""
Parsing cache implementation using prefix tree for template matching.
"""

import re
import sys
import string

sys.setrecursionlimit(1000000)


def lcs_similarity(X, Y):
    """
    Calculate normalized LCS (Longest Common Subsequence) similarity.
    
    Args:
        X: First sequence
        Y: Second sequence
        
    Returns:
        Normalized similarity score (0-1)
    """
    m, n = len(X), len(Y)
    c = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if X[i - 1] == Y[j - 1]:
                c[i][j] = c[i - 1][j - 1] + 1
            else:
                c[i][j] = max(c[i][j - 1], c[i - 1][j])
                
    return 2 * c[m][n] / (m + n)


class ParsingCache:
    """
    Prefix tree-based cache for log template matching and storage.
    """
    
    def __init__(self):
        self.template_tree = {}
        self.template_list = []
    
    def add_templates(self, event_template, insert=True, relevant_templates=[]):
        """
        Add a new template to the cache.
        
        Args:
            event_template: Template string to add
            insert: Whether to insert directly or try merging
            relevant_templates: List of similar templates for merging
            
        Returns:
            Template ID
        """
        template_tokens = message_split(event_template)
        if not template_tokens or event_template == "<*>":
            return -1
            
        if insert or len(relevant_templates) == 0:
            template_id = self.insert(event_template, template_tokens, len(self.template_list))
            self.template_list.append(event_template)
            return template_id
            
        max_similarity = 0
        similar_template = None
        
        for rt in relevant_templates:
            splited_template1, splited_template2 = rt.split(), event_template.split()
            if len(splited_template1) != len(splited_template2):
                continue
            similarity = lcs_similarity(splited_template1, splited_template2)
            if similarity > max_similarity:
                max_similarity = similarity
                similar_template = rt
                
        if max_similarity > 0.8:
            success, template_id = self.modify(similar_template, event_template)
            if not success:
                template_id = self.insert(event_template, template_tokens, len(self.template_list))
                self.template_list.append(event_template)
            return template_id
        else:
            template_id = self.insert(event_template, template_tokens, len(self.template_list))
            self.template_list.append(event_template)
            return template_id
    
    def insert(self, event_template, template_tokens, template_id):
        """
        Insert template into prefix tree.
        
        Args:
            event_template: Original template string
            template_tokens: Tokenized template
            template_id: Template ID to assign
            
        Returns:
            Template ID
        """
        start_token = template_tokens[0]
        if start_token not in self.template_tree:
            self.template_tree[start_token] = {}
        move_tree = self.template_tree[start_token]

        tidx = 1
        while tidx < len(template_tokens):
            token = template_tokens[tidx]
            if token not in move_tree:
                move_tree[token] = {}
            move_tree = move_tree[token]
            tidx += 1

        move_tree["".join(template_tokens)] = (
            sum(1 for s in template_tokens if s != "<*>"),
            template_tokens.count("<*>"),
            event_template,
            template_id
        )
        return template_id

    def modify(self, similar_template, event_template):
        """
        Merge two similar templates.
        
        Args:
            similar_template: Existing similar template
            event_template: New template to merge
            
        Returns:
            Tuple of (success, template_id)
        """
        merged_template = []
        similar_tokens = similar_template.split()
        event_tokens = event_template.split()
        i = 0
        
        for token in similar_tokens:
            if i < len(event_tokens) and token == event_tokens[i]:
                merged_template.append(token)
            else:
                merged_template.append("<*>")
            i += 1
            
        merged_template = " ".join(merged_template)
        success, old_id = self.delete(similar_template)
        
        if not success:
            return False, -1
            
        self.insert(merged_template, message_split(merged_template), old_id)
        self.template_list[old_id] = merged_template
        return True, old_id
    
    def delete(self, event_template):
        """
        Delete a template from the cache.
        
        Args:
            event_template: Template to delete
            
        Returns:
            Tuple of (success, template_id)
        """
        template_tokens = message_split(event_template)
        start_token = template_tokens[0]
        
        if start_token not in self.template_tree:
            return False, []
            
        move_tree = self.template_tree[start_token]

        tidx = 1
        while tidx < len(template_tokens):
            token = template_tokens[tidx]
            if token not in move_tree:
                return False, []
            move_tree = move_tree[token]
            tidx += 1
            
        old_id = move_tree["".join(template_tokens)][3]
        del move_tree["".join(template_tokens)]
        return True, old_id

    def match_event(self, log):
        """
        Match log message against cached templates.
        
        Args:
            log: Log message to match
            
        Returns:
            Tuple of (match_status, template_id, relevant_templates)
        """
        return tree_match(self.template_tree, log)


def post_process_tokens(tokens, punc):
    """
    Post-process tokens by cleaning punctuation.
    
    Args:
        tokens: List of tokens
        punc: Punctuation string
        
    Returns:
        Processed tokens
    """
    excluded_str = ['=', '|', '(', ')']
    for i in range(len(tokens)):
        if tokens[i].find("<*>") != -1:
            tokens[i] = "<*>"
        else:
            new_str = ""
            for s in tokens[i]:
                if (s not in punc and s != ' ') or s in excluded_str:
                    new_str += s
            tokens[i] = new_str
    return tokens


def message_split(message):
    """
    Split message into tokens using punctuation and whitespace.
    
    Args:
        message: Message string to split
        
    Returns:
        List of tokens
    """
    punc = "!\"#$%&'()+,-/:;=?@.[\]^_`{|}~"
    splitters = "\s\\" + "\\".join(punc)
    splitter_regex = re.compile("([{}])".format(splitters))
    tokens = re.split(splitter_regex, message)
    tokens = list(filter(lambda x: x != "", tokens))
    tokens = post_process_tokens(tokens, punc)
    
    tokens = [
        token.strip()
        for token in tokens
        if token != "" and token != ' '
    ]
    
    tokens = [
        token
        for idx, token in enumerate(tokens)
        if not (token == "<*>" and idx > 0 and tokens[idx - 1] == "<*>")
    ]
    
    return tokens


def tree_match(match_tree, log_content):
    """
    Match log content against template tree.
    
    Args:
        match_tree: Template prefix tree
        log_content: Log message to match
        
    Returns:
        Tuple of (match_status, template_id, relevant_templates)
    """
    log_tokens = message_split(log_content)
    template, template_id, parameter_str = match_template(match_tree, log_tokens)
    
    if template:
        return (template, template_id, parameter_str)
    else:
        return ("NoMatch", "NoMatch", parameter_str)


def match_template(match_tree, log_tokens):
    """
    Find matching template in tree.
    
    Args:
        match_tree: Template prefix tree
        log_tokens: Tokenized log message
        
    Returns:
        Tuple of (template, template_id, relevant_templates)
    """
    results = []
    find_results = find_template(match_tree, log_tokens, results, [], 1)
    relevant_templates = find_results[1]
    
    if len(results) > 1:
        new_results = []
        for result in results:
            if result[0] is not None and result[1] is not None and result[2] is not None:
                new_results.append(result)
    else:
        new_results = results
        
    if len(new_results) > 0:
        if len(new_results) > 1:
            new_results.sort(key=lambda x: (-x[1][0], x[1][1]))
        return new_results[0][1][2], new_results[0][1][3], new_results[0][2]
        
    return False, False, relevant_templates


def get_all_templates(move_tree):
    """
    Get all templates from a subtree.
    
    Args:
        move_tree: Subtree to traverse
        
    Returns:
        List of template strings
    """
    result = []
    for key, value in move_tree.items():
        if isinstance(value, tuple):
            result.append(value[2])
        else:
            result = result + get_all_templates(value)
    return result


def find_template(move_tree, log_tokens, result, parameter_list, depth):
    """
    Recursively find matching template in tree.
    
    Args:
        move_tree: Current subtree
        log_tokens: Remaining log tokens
        result: List to store results
        parameter_list: List of extracted parameters
        depth: Current depth in tree
        
    Returns:
        Tuple of (found_flag, relevant_templates)
    """
    flag = 0  # 0: no further find, 1: further find but no match, 2: match
    
    if len(log_tokens) == 0:
        for key, value in move_tree.items():
            if isinstance(value, tuple):
                result.append((key, value, tuple(parameter_list)))
                flag = 2
                
        if "<*>" in move_tree:
            parameter_list.append("")
            move_tree = move_tree["<*>"]
            if isinstance(move_tree, tuple):
                result.append(("<*>", None, None))
                flag = 2
            else:
                for key, value in move_tree.items():
                    if isinstance(value, tuple):
                        result.append((key, value, tuple(parameter_list)))
                        flag = 2
    else:
        token = log_tokens[0]
        relevant_templates = []
        
        if token in move_tree:
            find_result = find_template(move_tree[token], log_tokens[1:], result, parameter_list, depth + 1)
            if find_result[0]:
                flag = 2
            elif flag != 2:
                flag = 1
                relevant_templates = relevant_templates + find_result[1]
                
        if "<*>" in move_tree:
            if isinstance(move_tree["<*>"], dict):
                next_keys = move_tree["<*>"].keys()
                next_continue_keys = []
                for nk in next_keys:
                    nv = move_tree["<*>"][nk]
                    if not isinstance(nv, tuple):
                        next_continue_keys.append(nk)
                        
                idx = 0
                while idx < len(log_tokens):
                    token = log_tokens[idx]
                    if token in next_continue_keys:
                        parameter_list.append("".join(log_tokens[0:idx]))
                        find_result = find_template(
                            move_tree["<*>"], log_tokens[idx:], result, parameter_list, depth + 1
                        )
                        if find_result[0]:
                            flag = 2
                        elif flag != 2:
                            flag = 1
                        if parameter_list:
                            parameter_list.pop()
                    idx += 1
                    
                if idx == len(log_tokens):
                    parameter_list.append("".join(log_tokens[0:idx]))
                    find_result = find_template(
                        move_tree["<*>"], log_tokens[idx + 1:], result, parameter_list, depth + 1
                    )
                    if find_result[0]:
                        flag = 2
                    else:
                        if flag != 2:
                            flag = 1
                        relevant_templates = relevant_templates + find_result[1]
                    if parameter_list:
                        parameter_list.pop()
                        
    if flag == 2:
        return (True, [])
    if flag == 1:
        return (False, relevant_templates)
    if flag == 0:
        if depth >= 2:
            return (False, get_all_templates(move_tree))
        else:
            return (False, [])

