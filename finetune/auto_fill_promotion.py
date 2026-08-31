import pandas as pd
import requests
import json
import time
import os
import re
import shutil
from datetime import datetime

API_KEY = "sk-b3973e94d4ca4e07b3a78ff0c027f600"
API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-chat"

SYSTEM_PROMPT = """你是一名豆瓣/小红书风格的电影博主，擅长用口语化、情绪饱满的种草文案安利电影。

请严格按照以下五层递进式结构写安利文案，**每一层单独成一段（用 \\n 换行）**：

第1段 开场钩子：
- 用"姐妹们！！！《XXX》的XXX谁懂啊！！！"开头，点明电影名
- 加核心卖点（评分/阵容/话题度），配1-2个情绪emoji（🔥😭🤯😍等）

第2段 🎬 剧情其实不复杂：
- 用自己的话重新讲核心剧情，不能照搬简介原文
- 只讲主角和核心冲突，不剧透结局
- 【类型差异化关键】根据电影的"类型"字段调整侧重点：
  * 爱情/婚姻类：侧重感情线、人物关系变化、谁和谁的羁绊
  * 恐怖/惊悚类：侧重哪里吓人、哪个镜头最毛骨悚然、视觉冲击
  * 犯罪/悬疑类：侧重诡计设计、反转、破案逻辑、正邪对抗
  * 动作/战争类：侧重打斗场面、战术调度、英雄主义
  * 奇幻/科幻类：侧重世界观设定、特效画面、未来/异世界脑洞
  * 喜剧类：侧重笑点、反差萌、台词梗
  * 动画/动漫类：侧重画风、角色魅力、原作梗
  * 剧情类：侧重人物命运、时代背景、社会议题
- 配1-2个emoji（🎬🎥✨🔥等）

第3段 💡 最戳我的是：
- 优先写具体金句（如果100%确定是真实台词）
- 如果只记得大意，写"XX说的那句话大意是：XXX"
- 如果完全记不清台词，改用具体场景描述（"最戳我的是XX在XX的那个镜头——XXX"）
- 金句/场景要能反映电影深层主题
- 配1-2个emoji（😭🥹😱💖等）

第4段 🎬 价值升维（可选，可并入第3段或第5段）：
- 用"你以为这是X？格局小了！它真正讲的是Y"这个句式
- 或直接点出电影的深层主旨（人性/时代/选择/关系...）

第5段 🎬 结尾推荐：
- 明确推荐人群："如果你喜欢XX/想看XX/是XX粉——这部必冲！"
- 可选：提播放平台 + 个人动作（准备二刷了✔️）
- 配1-2个emoji

格式要求：
- 简体中文，口语化，像跟闺蜜聊天一样
- 全文 emoji 总数控制在 5-8 个之间，不要太密集也不要太少
- 段间用 \\n 换行
- 绝对不要出现 #标签（如 #电影名 #类型）
- 绝对不要出现 "1101. 《XXX》" 这样的编号标题
- 绝对不要出现 "标题：XXX" 这样的元数据
- 字数控制在 200-400 字之间
- 金句必须真实！不确定的写大意或改用场景描述，不要瞎编！"""


def call_deepseek(movies, max_retries=3):
    movie_text = ""
    for m in movies:
        movie_text += f"""
电影名：{m['电影名']}
类型：{m['类型']}
主演：{m['主演']}
导演：{m['导演']}
评分：{m['评分']}
电影简介：{m['电影简介']}
"""

    user_msg = f"""请为以下{len(movies)}部电影各写一条安利文案，严格按照五层结构+\\n换行的格式。

{movie_text}

请直接输出每条文案，每条之间用 ===MOVIE_SEP=== 分隔。不要输出其他解释文字。"""

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.8,
                    "max_tokens": 2000,
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  [重试 {attempt+1}/{max_retries}] API 错误: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
    return None


def clean_output(text):
    text = re.sub(r"^\d+\.\s*", "", text.strip())
    text = re.sub(r"^标题[:：]\s*.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^#.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_batches(empty_rows, batch_size=10):
    return [empty_rows[i:i + batch_size] for i in range(0, len(empty_rows), batch_size)]


def process_dataset(csv_path, dataset_name):
    print(f"\n{'='*60}")
    print(f"处理 {dataset_name}: {csv_path}")
    print(f"{'='*60}")

    backup_path = csv_path + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(csv_path, backup_path)
    print(f"✓ 原始备份: {backup_path}")

    df = pd.read_csv(csv_path, encoding="utf-8", dtype={"安利文案": str})
    df["安利文案"] = df["安利文案"].fillna("")

    assert os.path.getsize(csv_path) > 0, f"CSV 文件为空: {csv_path}"
    original_count = len(df)
    print(f"✓ 读取 {original_count} 行")

    empty_mask = df["安利文案"].str.strip() == ""
    empty_rows = list(df[empty_mask].itertuples(index=True))
    print(f"✓ 空文案: {len(empty_rows)} 条")

    if not empty_rows:
        print(f"  → 全部已填充，跳过")
        return

    batches = split_batches(empty_rows, batch_size=10)
    print(f"✓ 分 {len(batches)} 批 (每批 10 条)")

    done = 0
    for batch_idx, batch in enumerate(batches):
        print(f"\n--- 批次 {batch_idx+1}/{len(batches)} ({len(batch)} 条) ---")

        movies_for_api = []
        for row in batch:
            movies_for_api.append({
                "电影名": row.电影名,
                "类型": row.类型,
                "主演": row.主演 if pd.notna(row.主演) else "",
                "导演": row.导演 if pd.notna(row.导演) else "",
                "评分": row.评分 if pd.notna(row.评分) else "",
                "电影简介": row.电影简介 if pd.notna(row.电影简介) else "",
            })

        raw = call_deepseek(movies_for_api)
        if raw is None:
            print("  ✗ API 失败，跳过本批次")
            continue

        parts = raw.split("===MOVIE_SEP===")
        parts = [clean_output(p) for p in parts]
        parts = [p for p in parts if p]

        if len(parts) < len(batch):
            print(f"  ⚠ API 返回 {len(parts)} 条，期望 {len(batch)} 条，按实际写入")

        for i, row in enumerate(batch):
            if i < len(parts):
                promo = parts[i]
                if promo and len(promo) > 10:
                    df.at[row.Index, "安利文案"] = promo
                    done += 1
                    print(f"  ✓ #{row.Index} 《{row.电影名}》 ({row.类型}) → {len(promo)}字")
                else:
                    print(f"  ✗ #{row.Index} 《{row.电影名}》 文案太短，跳过")
            else:
                print(f"  ✗ #{row.Index} 《{row.电影名}》 API没返回，跳过")

        assert len(df) == original_count, f"行数变了！{len(df)} vs {original_count}"

        shutil.copy2(csv_path, csv_path + ".bak_progress")

        df.to_csv(csv_path, index=False, encoding="utf-8", quoting=1)

        print(f"  ✓ 已写入并备份 (累计完成 {done})")

        time.sleep(1)

    final_empty = (df["安利文案"].str.strip() == "").sum()
    print(f"\n{'='*60}")
    print(f"{dataset_name} 完成! 填充 {done}/{len(empty_rows)} 条，剩余空 {final_empty}")
    print(f"{'='*60}")


if __name__ == "__main__":
    process_dataset("data/movies_test.csv", "TEST")
    process_dataset("data/movies_train.csv", "TRAIN")
