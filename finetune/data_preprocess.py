from datasets import load_dataset, DatasetDict

# 加载数据，进行数据预处理
data = load_dataset("csv", data_files="./data/movie_10_utf8.csv")
print(data, data["train"].shape)
print(data["train"][1])

# ========== 第2步：统计电影类型及数量 ==========
types = data["train"]["类型"]
type_counts = {}
for t in types:
    type_counts[t] = type_counts.get(t, 0) + 1

print("=" * 40)
print("电影类型统计")
print("=" * 40)
for t, count in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"  {t}: {count} 条")
print(f"总计: {len(types)} 条")

# ========== 第3步：每个类型筛选评分>=7.5的，最多取200条（按评分从高到低） ==========
from collections import defaultdict

rows = data["train"].to_pandas()
rows["评分"] = rows["评分"].astype(float)

# 按"电影名+类型"去重，保留第一条
before_dedup = len(rows)
rows = rows.drop_duplicates(subset=["电影名", "类型"]).reset_index(drop=True)
print(f"去重: {before_dedup} → {len(rows)} 条（按 电影名+类型 去重）")

# 去除武侠、灾难、西部类型，筛选评分>=7.5，按评分降序取前200
exclude_types = ["武侠", "灾难", "西部", "情色", "歌舞", "同性", "恐怖", "音乐", "剧情", "喜剧", "历史", "冒险", "传记"]
selected = rows[(rows["评分"] >= 7.5) & (~rows["类型"].isin(exclude_types))].sort_values("评分", ascending=False)
result = selected.groupby("类型").head(500).reset_index(drop=True)

print("=" * 40)
print("筛选结果")
print("=" * 40)
for t, group in result.groupby("类型"):
    print(f"  {t}: {len(group)} 条 (评分范围 {group['评分'].min()} ~ {group['评分'].max()})")
print(f"筛选后总条数: {len(result)}")

# ========== 第4步：按电影名划分训练集和测试集 ==========
# 核心思路：先对唯一电影名做 train/test 划分，再把每部电影的所有行归入对应集合
import numpy as np

unique_movies = list(result["电影名"].unique())
np.random.seed(42)
np.random.shuffle(unique_movies)

split_idx = int(len(unique_movies) * 0.8)
train_movies = set(unique_movies[:split_idx])
test_movies = set(unique_movies[split_idx:])

train_data = result[result["电影名"].isin(train_movies)].reset_index(drop=True)
test_data = result[result["电影名"].isin(test_movies)].reset_index(drop=True)

print("=" * 40)
print("按电影名划分结果")
print("=" * 40)
print(f"唯一电影数: {len(unique_movies)}")
print(f"  训练集电影: {len(train_movies)} 部 → {len(train_data)} 条")
print(f"  测试集电影: {len(test_movies)} 部 → {len(test_data)} 条")

# 验证：确认训练集和测试集没有同一部电影
overlap = train_movies & test_movies
print(f"\n交集检查: {len(overlap)} 部重复（应为 0）")

# ========== 第5步：添加电影简介 ==========
# 从 data/movies.csv 中查找电影简介，匹配不到的留空后续手动补充
import pandas as pd

movies_ref = pd.read_csv("data/movies_utf8.csv", encoding="utf-8", header=None,
                         names=["电影别名", "电影名", "类型", "简介"])
print(f"\n简介数据集: {len(movies_ref)} 条")

# 用电影名和别名分别建查找字典
synopsis_map = dict(zip(movies_ref["电影名"], movies_ref["简介"]))
alias_map = dict(zip(movies_ref["电影别名"], movies_ref["简介"]))

def add_synopsis(df):
    synopses = []
    found = 0
    for name in df["电影名"]:
        if name in synopsis_map and pd.notna(synopsis_map[name]):
            synopses.append(synopsis_map[name])
            found += 1
        elif name in alias_map and pd.notna(alias_map[name]):
            synopses.append(alias_map[name])
            found += 1
        else:
            synopses.append("")
    df["电影简介"] = synopses
    return found

train_found = add_synopsis(train_data)
test_found = add_synopsis(test_data)
print(f"训练集匹配: {train_found}/{len(train_data)} 条找到简介")
print(f"测试集匹配: {test_found}/{len(test_data)} 条找到简介")

# 保存
train_data.to_csv("data/movies_train.csv", index=False, encoding="utf-8")
test_data.to_csv("data/movies_test.csv", index=False, encoding="utf-8")
print(f"\n已保存: data/movies_train.csv ({len(train_data)} 条)")
print(f"已保存: data/movies_test.csv ({len(test_data)} 条)")

import requests

# --- 配置信息 ---
API_KEY = "e308c23694f6da9c7bef47dedf3e7091"  # 请替换为你的真实 API Key

# ========== 第6步：通过 TMDB API 批量补充电影简介 ==========
import pandas as pd
import time
import urllib.parse

def get_synopsis_from_tmdb(movie_name, api_key=API_KEY):
    """通过 TMDB API 查询电影简介，返回简介字符串，查不到返回空字符串"""
    encoded_name = urllib.parse.quote(movie_name)
    url = f"https://api.tmdb.org/3/search/movie?api_key={api_key}&query={encoded_name}&language=zh-CN"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("results"):
            return data["results"][0].get("overview", "").strip()
    except Exception:
        pass
    return ""

def fill_synopsis(df, label):
    """填充 df 中"电影简介"为空的行，返回填充数量"""
    mask = df["电影简介"].fillna("").str.strip() == ""
    missing_idx = df[mask].index
    filled = 0
    for i, idx in enumerate(missing_idx):
        name = df.at[idx, "电影名"]
        synopsis = get_synopsis_from_tmdb(name)
        if synopsis:
            df.at[idx, "电影简介"] = synopsis
            filled += 1
            print(f"  [{label}] ✅ {i+1}/{len(missing_idx)} {name} -> 已填充")
        else:
            print(f"  [{label}] ⚠️  {i+1}/{len(missing_idx)} {name} -> 未找到")
        time.sleep(0.2)  # 控制请求频率，避免触发限流
    return filled

# 重新读取已保存的训练集和测试集
train_data = pd.read_csv("data/movies_train.csv", encoding="utf-8")
test_data = pd.read_csv("data/movies_test.csv", encoding="utf-8")

# 统计填充前缺失数量
before_train = (train_data["电影简介"].fillna("").str.strip() == "").sum()
before_test = (test_data["电影简介"].fillna("").str.strip() == "").sum()
print("=" * 50)
print(f"填充前缺失: 训练集 {before_train} 条, 测试集 {before_test} 条")
print("=" * 50)

# 批量查询
print("\n--- 开始查询训练集缺失简介 ---")
filled_train = fill_synopsis(train_data, "train")
print(f"\n训练集填充: {filled_train} 条")

print("\n--- 开始查询测试集缺失简介 ---")
filled_test = fill_synopsis(test_data, "test")
print(f"\n测试集填充: {filled_test} 条")

# 保存回 CSV
train_data.to_csv("data/movies_train.csv", index=False, encoding="utf-8")
test_data.to_csv("data/movies_test.csv", index=False, encoding="utf-8")

# 统计填充后剩余缺失
after_train = (train_data["电影简介"].fillna("").str.strip() == "").sum()
after_test = (test_data["电影简介"].fillna("").str.strip() == "").sum()
print("\n" + "=" * 50)
print(f"填充后剩余缺失: 训练集 {after_train} 条, 测试集 {after_test} 条")
print(f"共剩余: {after_train + after_test} 条仍无简介")
print("=" * 50)

# 导出仍缺失的电影列表
missing_remaining = pd.concat([
    train_data[train_data["电影简介"].fillna("").str.strip() == ""],
    test_data[test_data["电影简介"].fillna("").str.strip() == ""]
])[["电影名", "导演"]].drop_duplicates(subset=["电影名"]).reset_index(drop=True)
missing_remaining.to_csv("data/movies_still_missing.csv", index=False, encoding="utf-8")
print(f"已保存剩余缺失列表: data/movies_still_missing.csv ({len(missing_remaining)} 部)")





