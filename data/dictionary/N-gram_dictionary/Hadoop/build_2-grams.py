import re
from collections import Counter
import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt


def parse_log_content_and_build_ngrams_from_csv(filepath):
    # 读取CSV文件，提取Content列
    df = pd.read_csv(filepath)
    contents = df['Content'].astype(str).tolist()

    # 对每条Content进行分词，前后添加特殊符号[S]和[E]
    tokenized_logs = [['[S]'] + re.split(r'[ =]', content) + ['[E]'] for content in contents]

    # 统计token和bigram频次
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
def plot_frequency_distribution(start, freqs, step=5, title="Frequency Distribution"):
    max_freq = max(freqs)
    bins = np.arange(start, max_freq + step, step)
    counts, bin_edges = np.histogram(freqs, bins=bins)
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(counts)), counts, width=0.8)
    plt.xticks(range(len(counts)), [f"{int(bin_edges[i])}-{int(bin_edges[i + 1] - 1)}" for i in range(len(counts))], rotation=45)
    plt.xlabel('Frequency Range')
    plt.ylabel('Count')
    plt.title(title)
    plt.tight_layout()
    plt.show()


########################
# 主流程
########################
filepath = '../../logsrevised/Hadoop/Hadoop_2k.log_structured_rev.csv'  # 替换为你自己的路径
token_dict, bigram_dict = parse_log_content_and_build_ngrams_from_csv(filepath)

# Token 裁剪
pruned_token_dict, token_threshold = prune_dict_by_frequency(token_dict, percentile=10)
print(f"[Token] 使用阈值 {token_threshold:.2f}，裁剪后数量 {len(pruned_token_dict)} / {len(token_dict)}")

# Bigram 裁剪
pruned_bigram_dict, bigram_threshold = prune_dict_by_frequency(bigram_dict, percentile=10)
print(f"[Bigram] 使用阈值 {bigram_threshold:.2f}，裁剪后数量 {len(pruned_bigram_dict)} / {len(bigram_dict)}")


########################
# 保存裁剪后的结果为CSV格式
########################

# 保存 Token 频率为CSV
token_df = pd.DataFrame(list(pruned_token_dict.items()), columns=['Token', 'Frequency'])
token_df.to_csv('./token_frequency.csv', index=False, encoding='utf-8-sig')
print("保存陈工")

# 保存 Bigram 频率为CSV
bigram_df = pd.DataFrame(list(pruned_bigram_dict.items()), columns=['Bigram', 'Frequency'])
# bigram的key是元组，转换为字符串形式方便CSV保存
bigram_df['Bigram'] = bigram_df['Bigram'].apply(lambda x: f"{x[0]} {x[1]}")
bigram_df.to_csv('./bigram_frequency.csv', index=False, encoding='utf-8-sig')

# 画 Token 分布
plot_frequency_distribution(10, list(token_dict.values()), step=10, title="Token Frequency Distribution")

# 画 Bigram 分布
plot_frequency_distribution(10, list(bigram_dict.values()), step=10, title="Bigram Frequency Distribution")

