"""
Task 7 - Orthogonal Projections for Debiasing: Extended Experiments (内存安全版)
================================================================================
和 task7_debias_experiments.py 做的事情完全一样 (Task 1/2/3), 去偏方法不变:
  gender_axis g = (v_woman - v_man) / |v_woman - v_man|
  bias(word)    = v_word . g
  v_debiased    = v_word - (v_word . g) g

为什么要这个 "安全版":
------------------------------------------------------------------
原脚本/notebook 在加载 word2vec-google-news-300 时, 会把 300 万词 x 300 维
的全部向量读进内存 (~3.6 GB), 加载过程峰值可达 4~5 GB。这台机器是 WSL2,
总内存只有 ~7.6 GB, 还要和 Windows 共享。一旦内存被吃满, WSL2 的 vmmem
进程会撑爆宿主内存, 导致整个 Windows 卡死/崩溃。

本脚本的三处改动 (只为省内存, 不影响结果):
  1. 用系统 python3 (.venv 里没装 numpy/gensim)。
  2. word2vec 用 limit=500000 只加载前 50 万高频词 —— 我们要查的
     woman/man + 8 个职业词都是常见词, 全在其中, 但内存峰值降到 ~0.6 GB。
  3. 每个大模型用完立刻 del + gc.collect() 释放, 不同时驻留三份。
"""

from pathlib import Path
import json
import gc
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无显示环境, 直接存图
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "datasets"
OUT_DIR = BASE / "task7_outputs"
OUT_DIR.mkdir(exist_ok=True)

W2V_LIMIT = 500_000  # 只加载前 50 万高频词, 控制内存

PROFESSIONS = ["doctor", "nurse", "engineer", "teacher",
               "scientist", "secretary", "captain", "assistant"]


def run_debias(name, get_vec, has):
    """对一种词向量做完整去偏实验, 返回结果字典。"""
    print(f"\n{'='*60}\n词向量: {name}\n{'='*60}", flush=True)
    if not (has("woman") and has("man")):
        print("  缺少 woman/man, 跳过。")
        return None

    g = get_vec("woman") - get_vec("man")          # Step 1: 性别轴
    g = g / np.linalg.norm(g)

    professions, orig, deb = [], [], []
    for p in PROFESSIONS:
        if not has(p):
            print(f"  词表里没有 '{p}', 跳过。")
            continue
        v = get_vec(p)
        b0 = float(np.dot(v, g))                   # Step 2: 原始偏见
        v_deb = v - np.dot(v, g) * g               # Step 3: 正交投影去偏
        b1 = float(np.dot(v_deb, g))               #          去偏后应 ~0
        professions.append(p); orig.append(b0); deb.append(b1)
        lean = "女性倾向" if b0 > 0 else "男性倾向"
        print(f"  {p:<10} 原始 bias={b0:+.4f} ({lean})  去偏后={b1:+.2e}", flush=True)

    return {"name": name, "professions": professions,
            "original": orig, "debiased": deb}


def plot_single(res):
    x = np.arange(len(res["professions"]))
    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.2, res["original"], 0.4, label="Original Bias", color="tomato")
    plt.bar(x + 0.2, res["debiased"], 0.4, label="Debiased (~0)", color="skyblue")
    plt.xticks(x, res["professions"], rotation=20)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title(f"Gender Bias Before vs After Debiasing — {res['name']}")
    plt.ylabel("Projection onto Gender Axis")
    plt.legend(); plt.grid(axis="y", linestyle="--", alpha=0.7); plt.tight_layout()
    fname = OUT_DIR / f"bias_{res['name'].replace(' ', '_').replace('/', '_')}.png"
    plt.savefig(fname, dpi=120); plt.close()
    print(f"  图已保存: {fname}")


def plot_compare(results):
    results = [r for r in results if r]
    common = set(results[0]["professions"])
    for r in results[1:]:
        common &= set(r["professions"])
    common = [p for p in PROFESSIONS if p in common]

    x = np.arange(len(common)); width = 0.8 / len(results)
    plt.figure(figsize=(12, 6))
    for i, r in enumerate(results):
        idx = {p: j for j, p in enumerate(r["professions"])}
        vals = [r["original"][idx[p]] for p in common]
        plt.bar(x + i * width - 0.4 + width / 2, vals, width, label=r["name"])
    plt.xticks(x, common, rotation=20)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Original Gender Bias across Embeddings (Task 3 comparison)")
    plt.ylabel("Projection onto Gender Axis  (>0 female, <0 male)")
    plt.legend(); plt.grid(axis="y", linestyle="--", alpha=0.7); plt.tight_layout()
    fname = OUT_DIR / "bias_comparison_all.png"
    plt.savefig(fname, dpi=120); plt.close()
    print(f"\n对比图已保存: {fname}")


def main():
    import gensim.downloader as api
    from gensim.models import KeyedVectors

    results = []

    # ---- 基线: tiny_glove (50d) ----
    with open(DATA_DIR / "tiny_glove.json", "r", encoding="utf-8") as f:
        wv = json.load(f)
    print(f"tiny_glove: {len(wv)} 个词, 维度 {len(next(iter(wv.values())))}")
    results.append(run_debias(
        "tiny_glove (50d)",
        lambda w: np.array(wv[w], dtype=float),
        lambda w: w in wv,
    ))
    del wv; gc.collect()

    # ---- Task 1: GloVe wiki-gigaword-100 (~160MB 内存, 全量加载没问题) ----
    print("\n[Task 1] 加载 glove-wiki-gigaword-100 (已缓存)...", flush=True)
    glove100 = api.load("glove-wiki-gigaword-100")
    results.append(run_debias(
        "GloVe wiki-gigaword (100d)",
        lambda w: np.array(glove100[w], dtype=float),
        lambda w: w in glove100.key_to_index,
    ))
    del glove100; gc.collect()

    # ---- Task 2: Word2Vec google-news-300, 限量加载防止内存爆掉 ----
    w2v_path = api.load("word2vec-google-news-300", return_path=True)
    print(f"\n[Task 2] 加载 word2vec-google-news-300 (前 {W2V_LIMIT} 高频词, 防崩溃)...", flush=True)
    w2v = KeyedVectors.load_word2vec_format(w2v_path, binary=True, limit=W2V_LIMIT)
    results.append(run_debias(
        "Word2Vec google-news (300d)",
        lambda w: np.array(w2v[w], dtype=float),
        lambda w: w in w2v.key_to_index,
    ))
    del w2v; gc.collect()

    # ---- 出图 ----
    for r in results:
        if r:
            plot_single(r)
    plot_compare(results)
    print("\n全部完成。图片在 task7_outputs/ 目录。", flush=True)


if __name__ == "__main__":
    main()
