"""
Main evaluation script for CausalLog.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from causallog.parser import LogParser
from causallog.config.settings import benchmark_settings
from causallog.evaluation.evaluator import evaluator, prepare_results
import argparse


def common_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='CausalLog Evaluation')
    parser.add_argument('-otc', '--oracle_template_correction',
                        help="Use corrected oracle templates",
                        default=False, action='store_true')
    parser.add_argument('-full', '--full_data',
                        help="Use full dataset instead of 2k",
                        default=False, action='store_true')
    parser.add_argument('--complex', type=int,
                        help="Evaluate on complex templates (0=all, 1=simple, 2=medium, 3=complex)",
                        default=0)
    parser.add_argument('--frequent', type=int,
                        help="Evaluate on frequent templates (percentage)",
                        default=0)
    parser.add_argument('--shot', type=int,
                        help="Number of few-shot examples",
                        default=8)
    parser.add_argument('--example_size', type=int,
                        help="Size of example pool for selection",
                        default=0)
    parser.add_argument('--model', type=str,
                        help="GPT model name",
                        default="gpt-3.5-turbo-0613")
    parser.add_argument('--selection_method', type=str,
                        help="Example selection method (CausalLog or random)",
                        default="CausalLog")
    return parser.parse_args()


datasets_2k = [
    "BGL",
    # Add more datasets as needed
]

datasets_full = [
    # Add full datasets as needed
]


if __name__ == "__main__":
    args = common_args()

    data_type = "full" if args.full_data else "2k"
    input_dir = f"data/datasets/{data_type}_dataset/"
    output_dir = f"results/causallog_{data_type}_{args.shot}_{args.example_size}_{args.model}"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    result_file = prepare_results(
        output_dir=output_dir,
        otc=args.oracle_template_correction,
        complex=args.complex,
        frequent=args.frequent
    )

    if args.full_data:
        datasets = datasets_full
        print("Using full dataset")
    else:
        datasets = datasets_2k
        
    for dataset in datasets:
        if dataset not in benchmark_settings:
            print(f"Warning: {dataset} not in benchmark_settings, skipping...")
            continue
            
        setting = benchmark_settings[dataset]
        log_file = setting['log_file'].replace("_2k", f"_{data_type}")
        indir = os.path.join(input_dir, os.path.dirname(log_file))
        
        if os.path.exists(os.path.join(output_dir, f"{dataset}_{data_type}.log_structured.csv")):
            parser = None
            print("Parsing result already exists.")
        else:
            parser = LogParser
            
        evaluator(
            dataset=dataset,
            input_dir=input_dir,
            output_dir=output_dir,
            log_file=log_file,
            LogParser=parser,
            param_dict={
                'log_format': setting['log_format'],
                'indir': indir,
                'outdir': output_dir,
                'rex': setting.get('regex', []),
                'data_type': data_type,
                'shot': args.shot,
                'example_size': args.example_size,
                'model': args.model,
                'selection_method': args.selection_method,
                'config_dir': 'config',
                'data_dir': 'data',
                'dict_dir': 'data/dictionary',
                'tempdir': 'temp',
            },
            otc=args.oracle_template_correction,
            complex=args.complex,
            frequent=args.frequent,
            result_file=result_file,
        )

