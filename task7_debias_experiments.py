"""
Task 7 - Orthogonal Projections for Debiasing: Extended Experiments
===================================================================

按老师的要求完成三个任务:
  Task 1. 下载更大的 GloVe 词向量, 用同样的去偏代码运行, 看结果是否变化。
  Task 2. 换成 Word2Vec 嵌入再做一次。
  Task 3. 再次运行实验, 把不同嵌入的结果放在一起对比。

去偏方法 (与原 notebook 完全一致):
  gender_axis g = (v_woman - v_man) / |v_woman - v_man|
  bias(word)    = v_word . g                       # 标量投影
  v_debiased    = v_word - (v_word . g) g           # 正交投影去偏
"""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无显示环境, 直接存图
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent / "datasets"
OUT_DIR = Path(__file__).resolve().parent / "task7_outputs"
OUT_DIR.mkdir(exist_ok=True)

PROFESSIONS = ["doctor", "nurse", "engineer", "teacher",
               "scientist", "secretary", "captain", "assistant"]


# --------------------------------------------------------------------------
# 通用去偏函数: 输入一个 "查向量" 的函数 get_vec 和 "是否存在" 的函数 has
# --------------------------------------------------------------------------
def run_debias(name, get_vec, has):
    """对一种词向量做完整的去偏实验, 返回结果字典。"""
    print(f"\n{'='*60}\n词向量: {name}\n{'='*60}")

    if not (has("woman") and has("man")):
        print("  缺少 woman/man, 跳过。")
        return None

    # Step 1: 性别轴
    g = get_vec("woman") - get_vec("man")
    g = g / np.linalg.norm(g)

    # Step 2 & 3: 测量偏见 + 正交投影去偏
    professions, orig, deb = [], [], []
    for p in PROFESSIONS:
        if not has(p):
            print(f"  词表里没有 '{p}', 跳过。")
            continue
        v = get_vec(p)
        b0 = float(np.dot(v, g))                 # 原始偏见
        v_deb = v - np.dot(v, g) * g             # 去偏
        b1 = float(np.dot(v_deb, g))             # 去偏后偏见 (应 ~0)
        professions.append(p)
        orig.append(b0)
        deb.append(b1)
        lean = "女性倾向" if b0 > 0 else "男性倾向"
        print(f"  {p:<10} 原始 bias={b0:+.4f} ({lean})  去偏后={b1:+.2e}")

    return {"name": name, "professions": professions,
            "original": orig, "debiased": deb}


def plot_single(res):
    """单个嵌入的去偏前后对比柱状图。"""
    x = np.arange(len(res["professions"]))
    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.2, res["original"], 0.4, label="Original Bias", color="tomato")
    plt.bar(x + 0.2, res["debiased"], 0.4, label="Debiased (~0)", color="skyblue")
    plt.xticks(x, res["professions"], rotation=20)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title(f"Gender Bias Before vs After Debiasing — {res['name']}")
    plt.ylabel("Projection onto Gender Axis")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    fname = OUT_DIR / f"bias_{res['name'].replace(' ', '_').replace('/', '_')}.png"
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"  图已保存: {fname}")


def plot_compare(results):
    """Task 3: 把多个嵌入的 *原始* 偏见放在一起对比。"""
    results = [r for r in results if r]
    # 取所有嵌入都包含的职业词
    common = set(results[0]["professions"])
    for r in results[1:]:
        common &= set(r["professions"])
    common = [p for p in PROFESSIONS if p in common]

    x = np.arange(len(common))
    width = 0.8 / len(results)
    plt.figure(figsize=(12, 6))
    for i, r in enumerate(results):
        idx = {p: j for j, p in enumerate(r["professions"])}
        vals = [r["original"][idx[p]] for p in common]
        plt.bar(x + i * width - 0.4 + width / 2, vals, width, label=r["name"])
    plt.xticks(x, common, rotation=20)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Original Gender Bias across Embeddings (Task 3 comparison)")
    plt.ylabel("Projection onto Gender Axis  (>0 female, <0 male)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    fname = OUT_DIR / "bias_comparison_all.png"
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"\n对比图已保存: {fname}")


def main():
    results = []

    # ---- 基线: 原 notebook 的 tiny_glove (50d) ----
    with open(DATA_DIR / "tiny_glove.json", "r", encoding="utf-8") as f:
        wv = json.load(f)
    print(f"tiny_glove: {len(wv)} 个词, 维度 {len(next(iter(wv.values())))}")
    results.append(run_debias(
        "tiny_glove (50d)",
        lambda w: np.array(wv[w], dtype=float),
        lambda w: w in wv,
    ))

    # ---- Task 1: 更大的 GloVe (wiki-gigaword-100) ----
    import gensim.downloader as api
    print("\n[Task 1] 下载 glove-wiki-gigaword-100 (约 128MB, 首次会缓存)...")
    glove100 = api.load("glove-wiki-gigaword-100")
    results.append(run_debias(
        "GloVe wiki-gigaword (100d)",
        lambda w: np.array(glove100[w], dtype=float),
        lambda w: w in glove100.key_to_index,
    ))

    # ---- Task 2: Word2Vec (google-news-300) ----
    print("\n[Task 2] 下载 word2vec-google-news-300 (约 1.6GB, 首次较慢)...")
    w2v = api.load("word2vec-google-news-300")
    results.append(run_debias(
        "Word2Vec google-news (300d)",
        lambda w: np.array(w2v[w], dtype=float),
        lambda w: w in w2v.key_to_index,
    ))

    # ---- 每个嵌入单独出图 ----
    for r in results:
        if r:
            plot_single(r)

    # ---- Task 3: 汇总对比 ----
    plot_compare(results)
    print("\n全部完成。图片在 task7_outputs/ 目录。")


if __name__ == "__main__":
    main()
