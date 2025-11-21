# CausalLog: A Causal-Inspired Debiasing Framework for Robust LLM-Based Log Parsing

CausalLog is the official open-source implementation of the framework presented in:

> **"CausalLog: Causal Knowledge-Guided Debiasing for LLM-Based Log Parsing" (2025)**

This project provides a **causal-inspired, bias-resistant, and generalizable log parser** built upon Large Language Models (LLMs).  
CausalLog systematically reduces two dominant shortcut biases in LLM-based log parsing:

- **Format Bias** — Stable structural fields mistakenly extracted as parameters  
- **Abstraction Bias** — Semantically distinct fields incorrectly merged into one template  

Through **counterfactual rewriting**, **mediator-based decomposition**, and **n-gram statistical grounding**, CausalLog significantly improves parsing robustness across diverse log datasets.


## 🚀 Features

- **Hybrid Architecture**: Combines fast prefix tree matching with LLM-based template generation
- **Intelligent Caching**: Reduces API calls by caching and reusing extracted templates
- **Few-shot Learning**: Similarity-based example selection for improved accuracy
- **Multiple GPT Models**: Supports various OpenAI models (gpt-3.5-turbo, gpt-4, etc.)
- **Comprehensive Evaluation**: Multiple metrics including GA, PA, FTA, PTA, and RTA
- **Extensible Design**: Easy to add new datasets and customize parsing strategies

## 🏗️ Architecture


![CausalLog Architecture](./images/arch.png)


### System Overview

The following diagram illustrates the CausalLog parsing workflow:

```
┌─────────────────┐
│   Log Message   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Parsing Cache  │◄─── Template Storage
│  (Prefix Tree)  │
└────────┬────────┘
         │
    ┌────┴────┐
    │ Matched?│
    └────┬────┘
         │
    ┌────┴────┐
    │         │
   Yes       No
    │         │
    │         ▼
    │  ┌──────────────┐
    │  │  GPT Query   │
    │  │  (Few-shot)  │
    │  └──────┬───────┘
    │         │
    │         ▼
    │  ┌──────────────┐
    │  │ Post-process │
    │  └──────┬───────┘
    │         │
    └─────────┴─────────┐
                        │
                        ▼
              ┌─────────────────┐
              │  Template Cache  │
              └─────────────────┘
```

*Figure: CausalLog system architecture showing the hybrid parsing approach combining prefix tree matching with LLM-based template generation.*

## 📦 Installation

### Prerequisites

- Python 3.7 or higher
- OpenAI API key

### Install from Source

```bash
# Clone the repository
git clone https://github.com/1314tyy/CausalLog.git
cd CausalLog

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Setup OpenAI API

Create a file named `openai_key.txt` in the project root with the following format:

```
https://api.openai.com/v1
your-api-key-here
```

## 🎯 Quick Start

### Basic Usage

```python
from causallog import LogParser

# Initialize parser
parser = LogParser(
    log_format='<Date> <Time> <Level> <Content>',
    indir='./data/datasets/2k_dataset/BGL',
    data_type='2k',
    shot=8,
    example_size=3,
    model='gpt-3.5-turbo-0613',
    selection_method='CausalLog'
)

# Parse log file
parser.parse('BGL_2k.log')
```

### Command Line Usage

```bash
cd causallog/evaluation
python main.py --shot 8 --example_size 3 --model gpt-3.5-turbo-0613
```

## 📖 Usage

### LogParser Class

The main entry point for log parsing is the `LogParser` class.

#### Initialization Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `log_format` | str | Required | Log format string (e.g., `<Date> <Time> <Level> <Content>`) |
| `indir` | str | `'./'` | Input directory containing log files |
| `outdir` | str | `'./results/'` | Output directory for results |
| `tempdir` | str | `'./temp'` | Temporary directory for cache files |
| `rex` | list | `[]` | List of regex patterns (deprecated, kept for compatibility) |
| `data_type` | str | `'2k'` | Dataset type: `'2k'` or `'full'` |
| `shot` | int | `0` | Number of few-shot examples to use |
| `example_size` | int | `0` | Size of example pool for selection |
| `model` | str | `'gpt-3.5-turbo-0613'` | GPT model name |
| `selection_method` | str | `'CausalLog'` | Example selection method: `'CausalLog'` or `'random'` |
| `config_dir` | str | `'./config'` | Directory containing configuration files |
| `data_dir` | str | `'./data'` | Directory containing dataset files |
| `dict_dir` | str | `'./data/dictionary'` | Directory containing dictionary files |

#### Methods

##### `parse(logName)`

Parse a log file and extract templates.

**Parameters:**
- `logName` (str): Name of the log file to parse

**Example:**
```python
parser.parse('BGL_2k.log')
```

**Output:**
- Creates structured log CSV file: `{dataset}_{data_type}.log_structured.csv`
- Creates template CSV file: `{dataset}_{data_type}.log_templates.csv`
- Saves parsing cache for resuming interrupted parsing

### Example Selection Methods

#### CausalLog (Default)
Uses Jaccard distance to select the most similar examples from the example pool. This method typically provides better accuracy.

```python
parser = LogParser(
    selection_method='CausalLog',
    shot=8,
    example_size=32
)
```



## ⚙️ Configuration

### Log Format Specification

The log format string uses angle brackets to define fields:

```
<Date> <Time> <Level> <Component>: <Content>
```

Common fields:
- `<Date>`, `<Time>`: Timestamp components
- `<Level>`: Log level (INFO, ERROR, etc.)
- `<Component>`: Component name
- `<Content>`: Main log message

### Dataset Configuration

Dataset settings are defined in `causallog/config/settings.py`. Each dataset entry includes:

```python
'BGL': {
    'log_file': 'BGL/BGL_2k.log',
    'log_format': '<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>',
    'regex': [r'core\.\d+'],
    'st': 0.5,
    'depth': 4
}
```

### Common Regex Patterns

Common regex patterns for parameter extraction are defined in `config/common.json`:

- MAC addresses
- IPv4 addresses
- Hexadecimal strings
- 0x-prefixed hex numbers
- Pure numbers
- Quoted strings

## 📁 Project Structure

The CausalLog project follows a clean, modular structure:

```
CausalLog/
├── causallog/                    # Main package
│   ├── __init__.py
│   ├── parser/                   # Log parser module
│   │   ├── __init__.py
│   │   ├── parser.py            # Main parser class
│   │   ├── cache.py             # Prefix tree cache for templates
│   │   ├── gpt.py               # GPT API integration
│   │   ├── prompt.py            # Few-shot example selection
│   │   ├── post_process.py      # Template post-processing
│   │   └── utils.py             # Utility functions
│   ├── evaluation/              # Evaluation module
│   │   ├── __init__.py
│   │   ├── evaluator.py         # Evaluation orchestrator
│   │   ├── metrics.py           # Metric calculation functions
│   │   └── main.py              # Main evaluation script
│   └── config/                  # Configuration module
│       ├── __init__.py
│       └── settings.py          # Dataset configurations
├── config/                       # Global configuration
│   ├── common.json              # Common regex patterns
│   └── openai_key.txt           # OpenAI API credentials
├── data/                         # Data directory
│   ├── 2k_dataset/              # 2k sample datasets
│   │   └── {dataset}/          # Individual dataset folders
│   └── dictionary/              # N-gram dictionaries
│       ├── {dataset}/          # Dataset-specific dictionaries
│       └── N-gram_dictionary/  # N-gram frequency statistics
├── images/                       # Documentation images
│   ├── arch.png                 # Architecture diagram
│   └── arch.svg                 # Architecture diagram (SVG)
├── tools/                        # Utility scripts
│   └── online_parsing.sh        # Online parsing script
├── results/                      # Output results (generated)
├── temp/                         # Temporary files (generated)
├── setup.py                      # Package setup script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

### Key Components

1. **Parser (`causallog/parser/parser.py`)**
   - Main parsing logic and orchestration
   - Log format handling and parsing
   - Template extraction workflow management

2. **Cache (`causallog/parser/cache.py`)**
   - Prefix tree-based template storage
   - Fast template matching algorithm
   - Template merging for similar patterns

3. **GPT Module (`causallog/parser/gpt.py`)**
   - OpenAI API integration
   - Template extraction from unmatched logs
   - Response parsing and validation

4. **Prompt Selection (`causallog/parser/prompt.py`)**
   - Few-shot example selection
   - Similarity-based ranking (Jaccard distance)
   - Random selection option

5. **Post-processing (`causallog/parser/post_process.py`)**
   - Template normalization
   - Variable placeholder standardization (`<*>`)
   - Pattern cleanup and merging

6. **Evaluation (`causallog/evaluation/`)**
   - **evaluator.py**: Main evaluation orchestrator
   - **metrics.py**: Comprehensive metric calculations (GA, PA, FTA, PTA, RTA)
   - **main.py**: Command-line evaluation interface

7. **Configuration (`causallog/config/settings.py`)**
   - Dataset-specific configurations
   - Log format definitions
   - Regex pattern settings


## Requirements

- Python 3.7+
- openai==0.27.8
- pandas
- numpy
- regex==2023.6.3
- textdistance==4.5.0
- scikit-learn==1.2.2
- nltk==3.8.1

## 📊 Evaluation Metrics

CausalLog provides comprehensive evaluation metrics:

- **GA (Grouping Accuracy)**: Percentage of log messages correctly grouped
- **PA (Parsing Accuracy)**: Percentage of log messages correctly parsed
- **FGA (F-measure Grouping Accuracy)**: F1 score for grouping
- **PTA (Precision Template-level Accuracy)**: Precision at template level
- **RTA (Recall Template-level Accuracy)**: Recall at template level
- **FTA (F-measure Template-level Accuracy)**: F1 score at template level

### Running Evaluation

```bash
cd causallog/evaluation
python main.py \
    --shot 8 \
    --example_size 3 \
    --model gpt-3.5-turbo-0613 \
    --complex 0 \
    --frequent 0
```

### Evaluation Options

- `--otc`: Use corrected oracle templates
- `--full_data`: Use full dataset instead of 2k samples
- `--complex`: Filter by complexity (0=all, 1=simple, 2=medium, 3=complex)
- `--frequent`: Filter by frequency (percentage)
- `--shot`: Number of few-shot examples
- `--example_size`: Size of example pool
- `--model`: GPT model name
- `--selection_method`: Selection method (CausalLog or random)

## 📁 Supported Datasets

CausalLog supports the following log datasets:

- **BGL**: Blue Gene/L supercomputer logs
- **HDFS**: Hadoop Distributed File System logs
- **Hadoop**: Apache Hadoop logs
- **Spark**: Apache Spark logs
- **Zookeeper**: Apache Zookeeper logs
- **OpenStack**: OpenStack cloud platform logs
- **HPC**: High Performance Computing logs
- **Thunderbird**: Thunderbird email client logs
- **Linux**: Linux system logs
- **Mac**: macOS system logs
- **Android**: Android system logs
- **HealthApp**: Health application logs
- **Apache**: Apache web server logs
- **OpenSSH**: OpenSSH server logs
- **Proxifier**: Proxifier application logs

## 💡 Examples

### Example 1: Basic Parsing

```python
from causallog import LogParser

parser = LogParser(
    log_format='<Date> <Time> <Level> <Content>',
    indir='./data/datasets/2k_dataset/BGL',
    data_type='2k',
    model='gpt-3.5-turbo-0613'
)

parser.parse('BGL_2k.log')
```

### Example 2: With Few-shot Learning

```python
parser = LogParser(
    log_format='<Date> <Time> <Level> <Content>',
    indir='./data/datasets/2k_dataset/BGL',
    shot=16,  # Use 16 examples
    example_size=64,  # From pool of 64
    selection_method='CausalLog'
)

parser.parse('BGL_2k.log')
```

### Example 3: Custom Configuration

```python
parser = LogParser(
    log_format='<Date> <Time> <Level> <Content>',
    indir='./data/datasets/2k_dataset/BGL',
    config_dir='./my_config',
    data_dir='./my_data',
    dict_dir='./my_data/dictionaries',
    model='gpt-4'
)

parser.parse('BGL_2k.log')
```

### Example 4: Resuming Interrupted Parsing

CausalLog automatically saves parsing progress. If parsing is interrupted, simply run the same command again to resume from the last checkpoint.

```python
# First run (interrupted after 1000 lines)
parser.parse('BGL_2k.log')

# Second run (resumes from line 1000)
parser.parse('BGL_2k.log')
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/1314tyy/CausalLog.git
cd CausalLog

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"
```


## Citation

If you use CausalLog in your research, please cite:

```bibtex
@article{CausalLog2025,
  title={CausalLog: Causal Knowledge-Guided Debiasing for LLM-Based Log Parsing},
  author={Yuan Tian, Shi Ying},
  journal={Information Processing and Management},
  year={2025}
}
```


## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- OpenAI for providing GPT models
- LogPAI team for evaluation framework

## 📧 Contact

For questions, issues, or suggestions, please open an issue on GitHub.

## 🔗 Related Projects

- [LogPAI](https://github.com/logpai/logpai): Log parsing and analysis framework
- [Drain](https://github.com/logpai/logparser): Fast log parsing algorithm
- [LILAC](https://github.com/logpai/LILAC): Log parsing with LLMs



