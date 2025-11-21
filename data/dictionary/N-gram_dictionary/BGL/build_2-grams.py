import re
from collections import Counter
import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt

import os
import psutil
import tracemalloc


########################
# 解析日志文件并构建词频表
########################
def parse_log_content_and_build_ngrams(filepath):
    with open(filepath, 'r') as f:
        raw_logs = f.readlines()
    content_pattern = re.compile(r'RAS\s+\S+\s+\S+\s+(.*)')
    contents = [match.group(1).strip() for line in raw_logs if (match := content_pattern.search(line))]
    tokenized_logs = [['[S]'] + re.split(r'[ =]', content) + ['[E]'] for content in contents]
    token_counter = Counter()
    bigram_counter = Counter()
    for tokens in tokenized_logs:
        token_counter.update(tokens)
        bigram_counter.update(zip(tokens, tokens[1:]))
    return dict(token_counter), dict(bigram_counter)


########################
# 按频率裁剪字典
########################
def prune_dict_by_frequency(freq_dict, percentile=10):
    freqs = np.array(list(freq_dict.values()))
    threshold = np.percentile(freqs, percentile)
    pruned_dict = {k: v for k, v in freq_dict.items() if v >= threshold}
    return pruned_dict, threshold


########################
# 画频数分布图
########################
def plot_frequency_distribution(start,freqs, step=5, title="Frequency Distribution"):
    max_freq = max(freqs)
    bins = np.arange(start, max_freq + step, step)
    counts, bin_edges = np.histogram(freqs, bins=bins)
    plt.figure(figsize=(8,5))
    plt.bar(range(len(counts)), counts, width=0.8)
    plt.xticks(range(len(counts)), [f"{int(bin_edges[i])}-{int(bin_edges[i+1]-1)}" for i in range(len(counts))], rotation=45)
    plt.xlabel('Frequency Range')
    plt.ylabel('Count')
    plt.title(title)
    plt.tight_layout()
    plt.show()


########################
# 主流程
########################

# 启动内存追踪
# 获取当前进程
process = psutil.Process(os.getpid())
# 在运行代码前记录内存
mem_before = process.memory_info().rss / (1024 * 1024)  # 以MB为单位

tracemalloc.start()

filepath = '../../logs/BGL/BGL_2k.log'  # 替换为你自己的路径
token_dict, bigram_dict = parse_log_content_and_build_ngrams(filepath)

# Token 裁剪
pruned_token_dict, token_threshold = prune_dict_by_frequency(token_dict, percentile=10)
print(f"[Token] 使用阈值 {token_threshold:.2f}，裁剪后数量 {len(pruned_token_dict)} / {len(token_dict)}")

# Bigram 裁剪
pruned_bigram_dict, bigram_threshold = prune_dict_by_frequency(bigram_dict, percentile=10)
print(f"[Bigram] 使用阈值 {bigram_threshold:.2f}，裁剪后数量 {len(pruned_bigram_dict)} / {len(bigram_dict)}")

# 画 Token 分布
plot_frequency_distribution(10,list(token_dict.values()), step=10, title="Token Frequency Distribution")

# 画 Bigram 分布
plot_frequency_distribution(10,list(bigram_dict.values()), step=10, title="Bigram Frequency Distribution")

# 保存 Token 频率为CSV
token_df = pd.DataFrame(list(pruned_token_dict.items()), columns=['Token', 'Frequency'])
token_df.to_csv('./token_frequency.csv', index=False, encoding='utf-8-sig')

# 保存 Bigram 频率为CSV
bigram_df = pd.DataFrame(list(pruned_bigram_dict.items()), columns=['Bigram', 'Frequency'])
# bigram的key是元组，转换为字符串形式方便CSV保存
bigram_df['Bigram'] = bigram_df['Bigram'].apply(lambda x: f"{x[0]} {x[1]}")
bigram_df.to_csv('./bigram_frequency.csv', index=False, encoding='utf-8-sig')

# 在运行代码后记录内存
mem_after = process.memory_info().rss / (1024 * 1024)  # 以MB为单位

# 输出最大内存使用
print(f"Memory usage  {mem_after - mem_before} MB")

# 获取当前内存使用情况
current, peak = tracemalloc.get_traced_memory()

# 输出最大内存使用
print(f"Current memory usage: {current / (1024 * 1024)} MB")
print(f"Peak memory usage: {peak / (1024 * 1024)} MB")

# 停止内存追踪
tracemalloc.stop()

