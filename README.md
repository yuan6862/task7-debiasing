# Task 7 — Orthogonal Projections for Debiasing

用几何方法（正交投影）去除词向量里的性别偏见，并把方法迁移到更大的 GloVe 和 Word2Vec 嵌入上对比。

## 去偏方法

性别轴、偏见度量、正交投影去偏：

```
g          = (v_woman - v_man) / |v_woman - v_man|      # 归一化性别轴
bias(word) = v_word · g                                  # 标量投影 (>0 偏女性, <0 偏男性)
v_debiased = v_word - (v_word · g) g                     # 正交投影去掉性别分量
```

## 完成的任务

- **Task 1**：换更大的 GloVe（wiki-gigaword 100d，40 万词），用**同一套去偏代码**跑。
- **Task 2**：换成 Word2Vec（Google News 300d）再做一次。
- **Task 3**：把 tiny_glove(50d) / GloVe(100d) / Word2Vec(300d) 三种嵌入的偏见放一起对比。

## 文件说明

| 文件 | 说明 |
|------|------|
| `Task 7 - Orthogonal Projections for Debiasing.ipynb` / `.md` | 原始任务（tiny_glove 基线） |
| `Task 7 - Extended Experiments.ipynb` | Task 1/2/3 扩展实验（notebook 版） |
| `Task 7 - Discussion.md` | 讨论与结论 |
| `task7_debias_experiments.py` | 扩展实验脚本（全量加载 word2vec，内存需求高） |
| `task7_debias_safe.py` | **内存安全版**（推荐）：word2vec 只加载前 50 万高频词，每步释放内存 |
| `task7_outputs/` | 结果图（去偏前后对比 + 三嵌入对比）与运行日志 |
| `datasets/tiny_glove.json` | 基线实验用的 50 维小词表 |

## 运行

```bash
pip install -r requirements.txt
python3 task7_debias_safe.py        # 推荐：内存安全版，约 7.6GB 内存机器也不会崩
```

GloVe-100 / Word2Vec-300 会通过 `gensim.downloader` 首次自动下载并缓存到 `~/gensim-data/`。

> ⚠️ **内存提示**：完整加载 `word2vec-google-news-300`（300 万词 × 300 维 ≈ 3.6GB）在小内存机器 / WSL2 上容易把系统内存吃满导致卡死。`task7_debias_safe.py` 用 `limit=500000` 把内存峰值压到 ~0.6GB，实测整机峰值仅约 1.3GB。

## 主要结论

1. **去偏对任何嵌入都有效**：去偏后职业词在性别轴上的投影都被压到 ~1e-16（数值零）。
2. **偏见本身随嵌入变化**：同一职业词在不同语料/算法训练出的偏见方向和强度不同（如 `secretary` 在 GloVe 偏男性、在 Word2Vec 偏女性），说明偏见来自**训练数据**而非去偏算法。
