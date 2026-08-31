import re
import pandas as pd

TRAIN_PATH = "data/movies_train.csv"
TEST_PATH  = "data/movies_test.csv"

SEGREGATOR_PATTERNS = [
    re.compile(r"^[^\w\u4e00-\u9fff]*剧情其实不复杂[^\w\u4e00-\u9fff]*$"),
    re.compile(r"^[^\w\u4e00-\u9fff]*最戳我的是[^\w\u4e00-\u9fff]*$"),
    re.compile(r"^[^\w\u4e00-\u9fff]*金句[^\w\u4e00-\u9fff]*$"),
    re.compile(r"^[^\w\u4e00-\u9fff]*结尾[^\w\u4e00-\u9fff]*$"),
    re.compile(r"^[^\w\u4e00-\u9fff]*结尾号召[^\w\u4e00-\u9fff]*$"),
    re.compile(r"^[^\w\u4e00-\u9fff]*如果.+一定要看.+$"),
]

def is_segregator(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if len(s) > 40:
        return False
    for p in SEGREGATOR_PATTERNS:
        if p.match(s):
            return True
    if re.match(r"^[\s\W]*[🎬💡✨📚🎨🔍📖💭][\s\W]*$", s):
        return True
    if s in {"B站/腾讯/优酷都有资源～", "B站/腾讯/优酷都有资源～ 准备二刷了✔️",
             "B站/腾讯/优酷都有资源～ 准备好纸巾🥲", "B站/腾讯/优酷都有资源～ 冲！",
             "准备二刷了✔️", "冲！！！", "必冲！"}:
        return True
    return False

def clean_text(text: str) -> str:
    """通用清洗：去换行、去#标签行、去分隔符、去元数据标题"""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    lines = text.split("\n")
    cleaned = []
    
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        if re.match(r"^\d+\.\s*《.+?》", s):
            continue
        if s.startswith("标题：") or s.startswith("标题:"):
            continue
        if is_segregator(s):
            continue
        cleaned.append(s)
    
    return " ".join(cleaned)

print("=" * 60)
print("清洗所有已填充的安利文案")
print("=" * 60)

for label, path in [("训练集", TRAIN_PATH), ("测试集", TEST_PATH)]:
    df = pd.read_csv(path, encoding="utf-8", dtype={"安利文案": str})
    df["安利文案"] = df["安利文案"].fillna("")
    
    rows_before = len(df)
    filled_before = (df["安利文案"].str.strip() != "").sum()
    
    cleaned_count = 0
    changed_count = 0
    
    for idx in df.index:
        original = df.at[idx, "安利文案"]
        if not original.strip():
            continue
        cleaned = clean_text(original)
        cleaned_count += 1
        if cleaned != original:
            df.at[idx, "安利文案"] = cleaned
            changed_count += 1
    
    df.to_csv(path, index=False, encoding="utf-8")
    
    df_check = pd.read_csv(path, encoding="utf-8", dtype={"安利文案": str})
    df_check["安利文案"] = df_check["安利文案"].fillna("")
    rows_after = len(df_check)
    filled_after = (df_check["安利文案"].str.strip() != "").sum()
    
    assert rows_before == rows_after, f"❌ {label} 行数变化 {rows_before}->{rows_after}"
    
    # 复查问题
    still_hash = 0
    still_seg  = 0
    still_nl   = 0
    for idx in df_check.index:
        t = df_check.at[idx, "安利文案"]
        if "\n" in t:
            still_nl += 1
        for line in t.split("\n"):
            if line.strip().startswith("#"):
                still_hash += 1
                break
        for seg in ["🎬 剧情", "🎬剧情", "💡 最戳", "💡最戳"]:
            if seg in t:
                still_seg += 1
                break
    
    print(f"\n  【{label}】")
    print(f"    逻辑行数: {rows_after} (写入前 {rows_before}) ✅")
    print(f"    已填充:   {filled_after} / {len(df_check)} (清洗 {cleaned_count} 条, 改动 {changed_count} 条)")
    print(f"    残留 \\n:  {still_nl} | 残留 #: {still_hash} | 残留分隔符: {still_seg}")

print("\n" + "=" * 60)
print("清洗完成!")
print("=" * 60)

# 抽样验证测试集之前有问题的条目
print("\n=== 抽样验证 (测试集手动文案) ===")
df = pd.read_csv(TEST_PATH, encoding="utf-8", dtype={"安利文案": str})
df["安利文案"] = df["安利文案"].fillna("")
for idx in [0, 1, 5]:
    text = df.at[idx, "安利文案"]
    print(f"\n--- #{idx} 《{df.at[idx, '电影名']}》 ---")
    print(f"  长度: {len(text)}, 有\\n: {'\\n' in text}, 有#标签: {'#' in text}")
    print(f"  前 250 字: {text[:250]}")
