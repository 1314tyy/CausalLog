"""
Main log parser implementation for CausalLog.
"""

import regex as re
import os
import pandas as pd
from datetime import datetime
import json
from .gpt import query_template_from_gpt_with_check
from .cache import ParsingCache
from .prompt import prompt_select
from .post_process import correct_single_template
from .utils import (
    load_pickle, save_pickle, load_tuple_list, 
    cache_to_file, read_json_file
)
from tqdm import tqdm


def save_results_to_csv(log_file, template_file, cache_file, output_file, output_template_file):
    """
    Save parsed log data to CSV files.
    
    Args:
        log_file: Parsed log file path
        template_file: Event template file path
        cache_file: Parsing cache file path
        output_file: Output structured log CSV file path
        output_template_file: Output template CSV file path
    """
    with open(log_file, 'r') as f:
        lines_a = f.readlines()
    with open(template_file, 'r') as f:
        lines_b = f.readlines()

    cache = load_pickle(cache_file)
    total_len = len(lines_a)
    
    lineids = range(1, total_len + 1)
    eventids = [''] * total_len
    contents = [''] * total_len
    event_templates = [''] * total_len
    templates_set = []
    
    print("Writing log structured CSV...")
    for (line_a, line_b) in zip(lines_a, lines_b):
        idx_a, str_a = line_a.strip().split(' ', 1)
        idx_b, str_b = line_b.strip().split(' ', 1)
        idx_a, idx_b = int(idx_a), int(idx_b)
        str_b = cache.template_list[int(str_b)]
        
        if idx_a != idx_b:
            print(f"Error in line: {idx_a} {idx_b}")
            return
            
        if str_b in templates_set:
            template_id = templates_set.index(str_b) + 1
        else:
            templates_set.append(str_b)
            template_id = len(templates_set)
            
        contents[idx_a] = str_a
        event_templates[idx_a] = str_b
        eventids[idx_a] = f"E{template_id}"
    
    print("Finished writing log structured CSV.")
    
    df = pd.DataFrame({
        'LineId': lineids, 
        'EventId': eventids, 
        'Content': contents, 
        'EventTemplate': event_templates
    })
    df.to_csv(output_file, index=False)
    
    template_ids = [f"E{i+1}" for i in range(len(templates_set))]
    df = pd.DataFrame({
        'EventId': template_ids, 
        'EventTemplate': templates_set
    })
    df.to_csv(output_template_file, index=False)


def load_regs(config_path):
    """
    Load common regex patterns for log parsing.
    
    Args:
        config_path: Path to common.json config file
        
    Returns:
        List of compiled regex patterns for:
        - MAC addresses
        - IPv4 addresses
        - Hexadecimal strings
        - 0x-prefixed hex numbers
        - Pure numbers (with +/-)
        - Quoted strings after "executed cmd"
    """
    regs_common = []
    with open(config_path, "r") as fr:
        dic = json.load(fr)
    patterns = dic['COMMON']['regex']
    for pattern in patterns:
        regs_common.append(re.compile(pattern))
    return regs_common


class LogParser:
    """
    Main log parser class using LLM for template extraction.
    
    Args:
        log_format: Log format string (e.g., '<Date> <Time> <Level> <Content>')
        indir: Input directory path
        outdir: Output directory path
        rex: List of regex patterns (deprecated, kept for compatibility)
        data_type: Dataset type ('2k' or 'full')
        shot: Number of few-shot examples to use
        example_size: Size of example pool for selection
        model: GPT model name (e.g., 'gpt-3.5-turbo-0613')
        selection_method: Example selection method ('CausalLog' or 'random')
        config_dir: Directory containing configuration files
        data_dir: Directory containing dataset files
        dict_dir: Directory containing dictionary files
    """
    
    def __init__(self, log_format, indir='./', outdir='./results/', rex=[],
                 data_type='2k', shot=0, example_size=0, 
                 model="gpt-3.5-turbo-0613", selection_method="CausalLog",
                 config_dir='./config', data_dir='./data', dict_dir='./data/dictionary',
                 tempdir='./temp'):
        self.path = indir
        self.df_log = None
        self.log_format = log_format
        self.data_type = data_type
        self.shot = shot
        self.example_size = example_size
        self.selection_method = selection_method
        self.model = model
        self.config_dir = config_dir
        self.data_dir = data_dir
        self.dict_dir = dict_dir
        self.outdir = outdir
        self.tempdir = tempdir

    def parse(self, logName):
        """
        Parse log file and extract templates.
        
        Args:
            logName: Name of the log file to parse
        """
        print('Parsing file: ' + os.path.join(self.path, logName))
        start_time = datetime.now()
        self.logName = logName
        dataset_name = logName.split('_')[0]
        
        # Use configurable paths instead of hardcoded ones
        output_path = os.path.join(
            self.tempdir,
            f"causallog_{self.data_type}_{self.shot}_{self.example_size}_{self.model}",
            dataset_name
        )
        evaluation_path = os.path.join(
            self.outdir,
            f"causallog_{self.data_type}_{self.shot}_{self.example_size}_{self.model}"
        )
        
        # Ensure directories exist
        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
        if not os.path.exists(evaluation_path):
            os.makedirs(evaluation_path, exist_ok=True)
            
        if os.path.exists(os.path.join(evaluation_path, f"{dataset_name}_{self.data_type}.log_structured.csv")):
            print(f"{dataset_name} already exists.")
            return
            
        self.load_data()
        
        # Load regex patterns from config
        config_path = os.path.join(self.config_dir, 'common.json')
        if not os.path.exists(config_path):
            # Try alternative path
            config_path = os.path.join('config', 'common.json')
        regs_common = load_regs(config_path)
        
        cached_tree = os.path.join(output_path, "cached_tree.pkl")
        cached_log = os.path.join(output_path, "cached_log.txt")
        cached_template = os.path.join(output_path, "cached_template.txt")
        
        if os.path.exists(cached_tree) and os.path.exists(cached_log) and os.path.exists(cached_template):
            print("Loading existing cache...")
            cache = load_pickle(cached_tree)
            log_messages = load_tuple_list(cached_log)
            log_templates = load_tuple_list(cached_template)
            idx = log_messages[-1][1] if log_messages else 0
        else:
            print("Initializing new cache...")
            log_messages = []
            log_templates = []
            cache = ParsingCache()
            idx = 0

        print("Loading dictionary...")
        dict_path = os.path.join(self.dict_dir, dataset_name, 'dictionary.json')
        with open(dict_path, "r") as f:
            gram_dict = json.load(f)

        prompt_cases = None
        if self.shot > 0:
            examples_path = os.path.join(
                self.data_dir, 'sampled_examples', dataset_name, f'{self.shot}shot.json'
            )
            if os.path.exists(examples_path):
                prompt_cases = read_json_file(examples_path)

        num_query = 0
        total_line = len(self.df_log)
        cache_step = total_line // 5
        
        if idx + 1 < total_line:
            for log in list(self.df_log[idx:]['Content']):
                flag = self.process_log(
                    dataset_name, gram_dict, cache, [log], 
                    log_messages, log_templates, idx, prompt_cases, 
                    regs_common, total_line
                )
                idx += 1
                if flag:
                    num_query += 1
                    print("Query times: ", num_query)
                if idx % cache_step == 0:
                    print("Finished processing line: ", idx)
                    cache_to_file(log_messages, cached_log)
                    cache_to_file(log_templates, cached_template)
                    save_pickle(cache, cached_tree)
                    
        if num_query > 0:
            print("Total query: ", num_query)

        cache_to_file(log_messages, cached_log)
        cache_to_file(log_templates, cached_template)
        save_pickle(cache, cached_tree)
        
        save_results_to_csv(
            cached_log, cached_template, cached_tree,
            os.path.join(evaluation_path, f"{dataset_name}_{self.data_type}.log_structured.csv"),
            os.path.join(evaluation_path, f"{dataset_name}_{self.data_type}.log_templates.csv")
        )

        print('Parsing done. [Time taken: {!s}]'.format(datetime.now() - start_time))

    def process_log(self, dataset_name, gram_dict, cache, logs, log_messages, 
                   log_templates, idx, prompt_cases, regs_common, total_line):
        """
        Process a single log message: match existing template or generate new one.
        
        Args:
            dataset_name: Name of the dataset
            gram_dict: Dictionary for n-gram statistics
            cache: Parsing cache object
            logs: List of log messages to process
            log_messages: List to store log contents
            log_templates: List to store template IDs
            idx: Current log line index
            prompt_cases: Few-shot examples for GPT
            regs_common: Common regex patterns
            total_line: Total number of log lines
            
        Returns:
            True if GPT query is needed, False if matched existing template
        """
        for log in logs:
            results = cache.match_event(log)

            if results[0] == "NoMatch":
                print("===========================================")
                print(f"Line-{idx}/{total_line}: No match. {log}")
                
                if prompt_cases is not None:
                    examples = prompt_select(
                        prompt_cases, log, self.example_size, self.selection_method
                    )
                else:
                    examples = []
                    
                new_template, normal = query_template_from_gpt_with_check(
                    dataset_name, gram_dict, log, regs_common, examples, self.model
                )
                print("Queried new template: ", new_template)

                template_id = cache.add_templates(new_template, normal, results[2])
                log_messages.append((log, idx))
                log_templates.append((template_id, idx))
                print("===========================================")
                return True
            else:
                log_messages.append((log, idx))
                log_templates.append((results[1], idx))
                return False

    def load_data(self):
        """
        Load log data. If structured CSV exists, read it directly.
        Otherwise, parse raw log file and convert to DataFrame.
        """
        csv_path = os.path.join(self.path, self.logName + '_structured.csv')
        if os.path.exists(csv_path):
            self.df_log = pd.read_csv(csv_path)
        else:
            headers, regex = self.generate_logformat_regex(self.log_format)
            self.df_log = self.log_to_dataframe(
                os.path.join(self.path, self.logName), regex, headers, self.log_format
            )

    def log_to_dataframe(self, log_file, regex, headers, logformat):
        """
        Transform log file to DataFrame.
        
        Args:
            log_file: Path to log file
            regex: Compiled regex pattern for parsing
            headers: List of field names
            logformat: Log format string
            
        Returns:
            DataFrame with parsed log messages
        """
        log_messages = []
        linecount = 0
        
        with open(log_file, 'r') as fin:
            for line in fin.readlines():
                try:
                    match = regex.search(line.strip())
                    message = [match.group(header) for header in headers]
                    log_messages.append(message)
                    linecount += 1
                except Exception as e:
                    pass

        logdf = pd.DataFrame(log_messages, columns=headers)
        logdf.insert(0, 'LineId', None)
        logdf['LineId'] = [i + 1 for i in range(linecount)]
        return logdf

    def generate_logformat_regex(self, logformat):
        """
        Generate regex pattern from log format string.
        
        Args:
            logformat: Log format string (e.g., '<Date> <Time> <Level> <Content>')
            
        Returns:
            Tuple of (headers, compiled_regex)
        """
        headers = []
        splitters = re.split(r'(<[^<>]+>)', logformat)
        regex = ''
        
        for k in range(len(splitters)):
            if k % 2 == 0:
                splitter = re.sub(' +', '\\\s+', splitters[k])
                regex += splitter
            else:
                header = splitters[k].strip('<').strip('>')
                regex += '(?P<%s>.*?)' % header
                headers.append(header)
                
        regex = re.compile('^' + regex + '$')
        return headers, regex

