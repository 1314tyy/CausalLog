"""
GPT query functions for log template extraction.
"""

import openai
import os
import re
import string
from .cache import ParsingCache
from .post_process import correct_single_template


def get_openai_key(file_path):
    """
    Read OpenAI API Base URL and API Key from file.
    
    Args:
        file_path: Path to file containing API credentials
        
    Returns:
        Tuple of (api_base, api_key)
    """
    with open(file_path, 'r') as file:
        api_base = file.readline().strip()
        key_str = file.readline().strip()
    return api_base, key_str


# Initialize OpenAI API (will be set when module is imported)
_openai_initialized = False


def _init_openai(api_key_path='openai_key.txt'):
    """
    Initialize OpenAI API with credentials.
    
    Args:
        api_key_path: Path to API key file
    """
    global _openai_initialized
    if not _openai_initialized:
        try:
            openai.api_base, openai.api_key = get_openai_key(api_key_path)
            _openai_initialized = True
        except Exception as e:
            print(f"Warning: Could not initialize OpenAI API: {e}")


def infer_llm(instruction, exemplars, query, log_message, model='gpt-3.5-turbo-1106', 
              temperature=0.0, max_tokens=2048):
    """
    Call OpenAI GPT for log parsing.
    
    Args:
        instruction: Task instruction
        exemplars: Few-shot examples
        query: Log message to parse
        log_message: Original log content
        model: GPT model name
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        
    Returns:
        Parsed log template
    """
    _init_openai()
    
    if "turbo" in model:
        messages = [
            {"role": "system", "content": "You are an expert of log parsing, and now you will help to do log parsing."},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": "Sure, I can help you with log parsing."},
        ]

        if exemplars is not None:
            for i, exemplar in enumerate(exemplars):
                messages.append({"role": "user", "content": exemplar['query']})
                messages.append({"role": "assistant", "content": exemplar['answer']})
                
        messages.append({"role": "user", "content": query})
    else:
        messages = f"{instruction}\n"
        if exemplars is not None:
            messages += "Here are some examples:\n"
            for i, exemplar in enumerate(exemplars):
                messages += f"{exemplar['query']}\n{exemplar['answer']}\n"
        messages += f"Please parse the following log message:\n{query}\n"
    
    retry_times = 0
    print("Model: ", model)

    if "turbo" in model:
        while retry_times < 3:
            try:
                answers = openai.ChatCompletion.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    stream=False,
                )
                return [response["message"]["content"] for response in answers["choices"] 
                       if response['finish_reason'] != 'length'][0]
            except Exception as e:
                print("Exception:", e)
                if "list index out of range" in str(e):
                    break
                retry_times += 1
    else:
        while retry_times < 3:
            try:
                response = openai.Completion.create(
                    model=model,
                    prompt=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response['choices'][0]['text'].strip()
            except Exception as e:
                print("Exception:", e)
                retry_times += 1
    
    print(f"Failed to get response from OpenAI after {retry_times} retries.")

    # Fallback: use default example if available
    if exemplars is not None and len(exemplars) > 0:
        default_example = {
            'query': 'Log message: `try to connected to host: 172.16.254.1, finished.`',
            'answer': 'Log template: `try to connected to host: {ip_address}, finished.`'
        }
        if exemplars[0] != default_example:
            examples = [default_example]
            return infer_llm(instruction, examples, query, log_message, model, temperature, max_tokens)

    return 'Log message: `{}`'.format(log_message)


def get_response_from_openai_key(dataset_name, query, examples=[], 
                                 model='gpt-3.5-turbo-0125', temperature=0.0):
    """
    Get log parsing result from OpenAI GPT.
    
    Args:
        dataset_name: Name of the dataset
        query: Log message to parse
        examples: Few-shot examples
        model: GPT model name
        temperature: Sampling temperature
        
    Returns:
        GPT-parsed log template
    """
    instruction = (
        "I want you to act like an expert of log parsing. "
        "I will give you a log message delimited by backticks. "
        "You must identify and abstract all the dynamic variables in logs with {placeholder} "
        "and output a static log template. "
        "Print the input log's template delimited by backticks."
    )
    
    if examples is None or len(examples) == 0:
        examples = [{
            'query': 'Log message: `try to connected to host: 172.16.254.1, finished.`',
            'answer': 'Log template: `try to connected to host: {ip_address}, finished.`'
        }]
    
    question = 'Log message: `{}`'.format(query)
    responses = infer_llm(instruction, examples, question, query, model, temperature, max_tokens=2048)
    return responses


def query_template_from_gpt(dataset_name, log_message, examples=[], 
                            model='gpt-3.5-turbo-0125'):
    """
    Get log template from OpenAI GPT.
    
    Args:
        dataset_name: Name of the dataset
        log_message: Log message to parse
        examples: Few-shot examples (default empty list)
        
    Returns:
        Tuple of (template, success_flag)
    """
    if len(log_message.split()) == 1:
        return log_message, False

    response = get_response_from_openai_key(dataset_name, log_message, examples, model)

    lines = response.split('\n')
    log_template = None
    
    for line in lines:
        if line.find("Log template:") != -1:
            log_template = line
            break
    
    if log_template is None:
        for line in lines:
            if line.find("`") != -1:
                log_template = line
                break
    
    if log_template is not None:
        start_index = log_template.find('`') + 1
        end_index = log_template.rfind('`')

        if start_index == 0 or end_index == -1:
            start_index = log_template.find('"') + 1
            end_index = log_template.rfind('"')

        if start_index != 0 and end_index != -1 and start_index < end_index:
            template = log_template[start_index:end_index]
            return template, True

    print("======================================")
    print("ChatGPT response format error: ")
    print(response)
    print("======================================")
    return log_message, False


def post_process_template(template, regs_common):
    """
    Post-process GPT-generated log template.
    
    Args:
        template: GPT-generated template
        regs_common: Common regex patterns
        
    Returns:
        Tuple of (processed_template, success_flag)
    """
    pattern = r'\{(\w+)\}'
    template = re.sub(pattern, "<*>", template)
    
    for reg in regs_common:
        template = reg.sub("<*>", template)
    
    template = correct_single_template(template)
    static_part = template.replace("<*>", "")
    punc = string.punctuation
    
    for s in static_part:
        if s != ' ' and s not in punc:
            return template, True
    
    print("Get a too general template. Error.")
    return "", False


def query_template_from_gpt_with_check(dataset_name, gram_dict, log_message, 
                                       regs_common=[], examples=[], 
                                       model='gpt-3.5-turbo-0125'):
    """
    Query template from GPT with validation.
    
    Args:
        dataset_name: Name of the dataset
        gram_dict: Dictionary for n-gram statistics
        log_message: Log message to parse
        regs_common: Common regex patterns
        examples: Few-shot examples
        model: GPT model name
        
    Returns:
        Tuple of (template, success_flag)
    """
    template, flag = query_template_from_gpt(dataset_name, log_message, examples, model)
    
    if len(template) == 0 or flag == False:
        print(f"ChatGPT error")
    else:
        tree = ParsingCache()
        template, flag = post_process_template(template, regs_common)
        if flag:
            tree.add_templates(template)
            if tree.match_event(log_message)[0] == "NoMatch":
                print("==========================================================")
                print(log_message)
                print("ChatGPT template wrong: cannot match itself! And the wrong template is:")
                print(template)
                print("==========================================================")
            else:
                return template, True
    
    return post_process_template(log_message, regs_common)

