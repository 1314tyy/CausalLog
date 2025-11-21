"""
Evaluation functions for CausalLog.
"""

import os
import time
import csv
from multiprocessing import Process
import pandas as pd
from .metrics import (
    calculate_grouping_accuracy,
    calculate_parsing_accuracy,
    evaluate_template_level
)

# Timeout for parsing (48 hours)
TIMEOUT = 3600 * 48


def prepare_results(output_dir, otc, complex, frequent):
    """
    Create result directory and initialize CSV result file.
    
    Args:
        output_dir: Output directory path
        otc: Whether to use corrected oracle templates
        complex: Complexity filter mode
        frequent: Frequency filter mode
        
    Returns:
        Result filename
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    result_file = f'summary_[otc={otc},complex={complex},frequent={frequent}].csv'
    with open(os.path.join(output_dir, result_file), 'w') as csv_file:
        fw = csv.writer(csv_file, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
        fw.writerow([
            'Dataset', 'parse_time', 'identified_templates',
            'ground_templates', 'GA', 'PA', 'FGA', 'PTA', 'RTA', 'FTA'
        ])

    return result_file


def is_file_empty(file_path):
    """Check if file is empty."""
    with open(file_path, 'r') as file:
        content = file.read()
        return len(content) == 0


def evaluator(
    dataset,
    input_dir,
    output_dir,
    log_file,
    LogParser,
    param_dict,
    otc,
    complex,
    frequent,
    result_file,
    lstm=False
):
    """
    Evaluate log parser performance.
    
    Args:
        dataset: Dataset name
        input_dir: Input directory
        output_dir: Output directory
        log_file: Log file to parse
        LogParser: Parser class
        param_dict: Parser parameters
        otc: Use corrected templates
        complex: Complexity filter
        frequent: Frequency filter
        result_file: Result filename
        lstm: Whether using LSTM (deprecated)
    """
    print(f'\n=== Evaluation on {dataset} ===')
    indir = os.path.join(input_dir, os.path.dirname(log_file))
    log_file_basename = os.path.basename(log_file)
    
    if otc:
        groundtruth = os.path.join(indir, log_file_basename + '_structured_corrected.csv')
    else:
        groundtruth = os.path.join(indir, log_file_basename + '_structured.csv')

    parsedresult = os.path.join(output_dir, log_file_basename + '_structured.csv')
    
    # Run parser
    start_time = time.time()
    if LogParser is not None:
        print("Starting parsing...")
        parser = LogParser(**param_dict)
        p = Process(target=parser.parse, args=(log_file_basename,))
        p.start()
        p.join(timeout=TIMEOUT)
        if p.is_alive():
            print('*** TIMEOUT for Template Identification')
            p.terminate()
            with open(parsedresult, 'w') as fw:
                pass
            return
        print("Parsing completed.")
        parse_time = time.time() - start_time
    else:
        parse_time = -1
    
    print(f"Parsing time: {parse_time:.2f}s")

    # Check if result exists
    if not os.path.exists(parsedresult) or is_file_empty(parsedresult):
        print("No output file generated.")
        result = dataset + ',' + ','.join(['None'] * 9) + '\n'
        with open(os.path.join(output_dir, result_file), 'a') as summary_file:
            summary_file.write(result)
        return

    # Read results
    parsedresult_df = pd.read_csv(parsedresult, dtype=str)
    parsedresult_df.fillna("", inplace=True)
    groundtruth_df = pd.read_csv(groundtruth, dtype=str)

    # Apply filters if needed
    filter_templates = None
    if complex != 0:
        print(f"Evaluating on complex mode: {complex}")
        template_file = os.path.join(indir, log_file_basename + '_templates.csv')
        if os.path.exists(template_file):
            df = pd.read_csv(template_file)
            if complex == 1:
                df = df[df['EventTemplate'].str.count('<*>') == 0]
            elif complex == 2:
                df = df[(df['EventTemplate'].str.count('<*>') >= 1) & 
                        (df['EventTemplate'].str.count('<*>') <= 4)]
            elif complex == 3:
                df = df[df['EventTemplate'].str.count('<*>') >= 5]
            filter_templates = df['EventTemplate'].tolist()

    if frequent != 0:
        print(f"Evaluating on frequent mode: {frequent}")
        template_file = os.path.join(indir, log_file_basename + '_templates.csv')
        if os.path.exists(template_file):
            df = pd.read_csv(template_file)
            if 'Occurrences' in df.columns:
                df_sorted = df.sort_values('Occurrences')
                if frequent > 0:
                    n = int(len(df_sorted) / 100.0 * frequent)
                    filter_templates = df_sorted['EventTemplate'].tolist()[:n]
                else:
                    n = len(df_sorted) - int(len(df_sorted) / 100.0 * -frequent)
                    filter_templates = df_sorted['EventTemplate'].tolist()[n:]

    if filter_templates is not None and len(filter_templates) == 0:
        result = dataset + ',' + ','.join(['None'] * 9) + '\n'
        with open(os.path.join(output_dir, result_file), 'a') as summary_file:
            summary_file.write(result)
        return

    # Calculate evaluation metrics
    print("Starting metric calculation...")
    
    # Calculate grouping accuracy
    start_time = time.time()
    GA, FGA = calculate_grouping_accuracy(groundtruth_df, parsedresult_df, filter_templates)
    ga_time = time.time() - start_time
    print('Grouping Accuracy calculation done. [Time taken: {:.3f}s]'.format(ga_time))
    
    # Calculate parsing accuracy
    start_time = time.time()
    PA = calculate_parsing_accuracy(groundtruth_df, parsedresult_df, filter_templates)
    pa_time = time.time() - start_time
    print('Parsing Accuracy calculation done. [Time taken: {:.3f}s]'.format(pa_time))
    
    # Calculate template-level accuracy
    start_time = time.time()
    tool_templates, ground_templates, FTA, PTA, RTA = evaluate_template_level(
        groundtruth_df, parsedresult_df, filter_templates
    )
    ta_time = time.time() - start_time
    print('Template-level accuracy calculation done. [Time taken: {:.3f}s]'.format(ta_time))

    result = dataset + ',' + \
             f"{parse_time:.2f}," + \
             f"{tool_templates}," + \
             f"{ground_templates}," + \
             f"{GA:.3f}," + \
             f"{PA:.3f}," + \
             f"{FGA:.3f}," + \
             f"{PTA:.3f}," + \
             f"{RTA:.3f}," + \
             f"{FTA:.3f}\n"

    with open(os.path.join(output_dir, result_file), 'a') as summary_file:
        summary_file.write(result)

