
import os
import json
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ============================================================
# 路径配置
# ============================================================
MODEL_PATH = "./models/Qwen2.5-0.5B-Instruct"
TRAIN_CSV = "./data/movies_train.csv"
TEST_CSV = "./data/movies_test.csv"
OUTPUT_DIR = "./output/qwen-movie-sft-lora"
FINAL_DIR = "./output/qwen-movie-sft-lora-final"

SYSTEM_PROMPT = "你是豆瓣/小红书风格的电影安利博主，根据用户提供的电影信息，按照五层递进式结构撰写安利文案：开场钩子、剧情简介、价值升维、金句感受、结尾推荐。要求口语化、有emoji、保留换行。"

# ============================================================
# 1. 数据准备：CSV → messages 格式
# ============================================================
def build_user_content(row):
    """把电影信息拼成 user 消息"""
    parts = []
    for col in ["电影名", "类型", "主演", "导演", "评分", "电影简介"]:
        val = str(row.get(col, "")).strip()
        if val and val != "nan":
            parts.append(f"{col}：{val}")
    return "\n".join(parts)

def csv_to_messages(csv_path):
    """读取 CSV，转为 messages 格式的 Dataset"""
    df = pd.read_csv(csv_path, encoding="utf-8", dtype={"安利文案": str})
    df["安利文案"] = df["安利文案"].fillna("")

    samples = []
    for _, row in df.iterrows():
        promotion = str(row["安利文案"]).strip()
        if not promotion or len(promotion) < 20:
            continue
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_content(row)},
            {"role": "assistant", "content": promotion},
        ]
        samples.append({"messages": messages})

    return Dataset.from_list(samples)


print("=" * 60)
print(" 数据准备")
print("=" * 60)

train_dataset = csv_to_messages(TRAIN_CSV)
eval_dataset = csv_to_messages(TEST_CSV)

print(f"  训练集: {len(train_dataset)} 条")
print(f"  测试集: {len(eval_dataset)} 条")

# 预览第一条
sample = train_dataset[0]
print(f"\n  样例 messages 结构:")
for msg in sample["messages"]:
    preview = msg["content"][:80].replace("\n", "\\n")
    print(f'    [{msg["role"]}] {preview}...')

# ============================================================
# 2. Tokenizer
# ============================================================
print("\n" + "=" * 60)
print("加载 Tokenizer")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"  vocab_size: {len(tokenizer)}")
print(f"  eos_token: {tokenizer.eos_token}")
print(f"  pad_token: {tokenizer.pad_token}")

# 验证 chat_template
msgs = sample["messages"]
formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
token_len = len(tokenizer(formatted, add_special_tokens=False)["input_ids"])
print(f"  样例 token 长度: {token_len}")

# 统计 token 长度分布
lengths = []
for i in range(min(200, len(train_dataset))):
    msgs = train_dataset[i]["messages"]
    txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    lengths.append(len(tokenizer(txt, add_special_tokens=False)["input_ids"]))

import numpy as np
lengths = np.array(lengths)
print(f"  Token 长度统计 (200条采样): min={lengths.min()}, max={lengths.max()}, "
      f"mean={lengths.mean():.0f}, p95={np.percentile(lengths, 95):.0f}")

MAX_LENGTH = 768  # 根据 p95 设置，覆盖绝大多数样本

# ============================================================
# 3. 训练配置
# ============================================================
print("\n" + "=" * 60)
print("训练配置")
print("=" * 60)

training_config = SFTConfig(
    output_dir=OUTPUT_DIR,

    # ----- 训练参数 (GPU 7GB 优化) -----
    num_train_epochs=3,
    per_device_train_batch_size=8,     # 0.5B 模型 7GB 显存充裕
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,     # 等效 batch_size = 16
    learning_rate=2e-4,
    weight_decay=0.01,
    max_grad_norm=1.0,

    # ----- GPU 混合精度 -----
    fp16=True,                         # FP16 混合精度训练
    gradient_checkpointing=True,       # 用计算换显存

    # ----- 学习率调度 -----
    warmup_steps=20,
    lr_scheduler_type="cosine",

    # ----- 序列长度 -----
    max_length=MAX_LENGTH,

    # ----- ChatML 关键：只对 assistant 部分计算 loss -----
    assistant_only_loss=True,

    # ----- 日志与保存 -----
    logging_steps=10,
    logging_first_step=True,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=3,
    eval_strategy="steps",
    eval_steps=50,

    # ----- GPU 数据加载 -----
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    remove_unused_columns=False,
    report_to="none",
)

# LoRA 配置
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

print(f"  epochs: {training_config.num_train_epochs}")
print(f"  batch_size: {training_config.per_device_train_batch_size} x {training_config.gradient_accumulation_steps} = {training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps}")
print(f"  learning_rate: {training_config.learning_rate}")
print(f"  max_length: {MAX_LENGTH}")
print(f"  assistant_only_loss: True")
print(f"  LoRA r={peft_config.r}, alpha={peft_config.lora_alpha}")
print(f"  target_modules: {peft_config.target_modules}")

# ============================================================
# 4. 初始化 SFTTrainer 并训练
# ============================================================
print("\n" + "=" * 60)
print(" 初始化 Trainer 并开始训练")
print("=" * 60)

trainer = SFTTrainer(
    model=MODEL_PATH,
    args=training_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

# 打印可训练参数
print("\n  可训练参数:")
trainer.model.print_trainable_parameters()

# 训练
train_result = trainer.train()

print(f"\n  训练完成! 总步数: {train_result.global_step}")
print(f"  训练 loss: {train_result.training_loss:.4f}")

# ============================================================
# 5. 保存模型
# ============================================================
print("\n" + "=" * 60)
print("保存模型")
print("=" * 60)

trainer.save_model(FINAL_DIR)
tokenizer.save_pretrained(FINAL_DIR)
print(f"  LoRA adapter 已保存到: {FINAL_DIR}")

# ============================================================
# 6. 绘制 loss 曲线
# ============================================================
print("\n" + "=" * 60)
print("绘制训练曲线")
print("=" * 60)

log_history = trainer.state.log_history
print(f"  日志条目数: {len(log_history)}")

train_logs = [l for l in log_history if "loss" in l and "eval_loss" not in l]
eval_logs = [l for l in log_history if "eval_loss" in l]

print(f"  训练 loss 记录: {len(train_logs)} 条")
print(f"  评估 loss 记录: {len(eval_logs)} 条")

if train_logs:
    train_steps = [l["step"] for l in train_logs]
    train_losses = [l["loss"] for l in train_logs]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(train_steps, train_losses, "b-o", markersize=3, label="Train Loss", linewidth=1.5)

    if eval_logs:
        eval_steps = [l["step"] for l in eval_logs]
        eval_losses = [l["eval_loss"] for l in eval_logs]
        ax.plot(eval_steps, eval_losses, "r-s", markersize=5, label="Eval Loss", linewidth=2)

    ax.set_xlabel("Steps", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("SFT Training Loss — Qwen2.5-0.5B + LoRA", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 标注最小 eval loss
    if eval_logs:
        min_eval = min(eval_losses)
        min_step = eval_steps[eval_losses.index(min_eval)]
        ax.annotate(f"Best Eval: {min_eval:.4f}", xy=(min_step, min_eval),
                    xytext=(min_step + 10, min_eval + 0.1),
                    arrowprops=dict(arrowstyle="->", color="red"),
                    fontsize=10, color="red")

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    print(f"  Loss 曲线已保存: {plot_path}")

    # 同时保存 JSON 供后续分析
    with open(os.path.join(OUTPUT_DIR, "log_history.json"), "w") as f:
        json.dump(log_history, f, indent=2)
    print(f"  日志历史已保存: {OUTPUT_DIR}/log_history.json")

# ============================================================
# 7. 训练前后生成对比
# ============================================================
print("\n" + "=" * 60)
print("训练前后生成对比")
print("=" * 60)

from transformers import AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  使用设备: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# 加载原始模型到 GPU
print(f"  加载原始模型到 {device}...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map=device,
    trust_remote_code=True,
)
base_model.eval()

# 微调模型已在 GPU 上
ft_model = trainer.model
ft_model.eval()

# 选 3 条测试集电影做对比
import random
random.seed(42)
eval_df = pd.read_csv(TEST_CSV, encoding="utf-8", dtype={"安利文案": str})
eval_df["安利文案"] = eval_df["安利文案"].fillna("")
sample_indices = random.sample(list(range(len(eval_df))), 3)

comparison_path = os.path.join(OUTPUT_DIR, "comparison.txt")
with open(comparison_path, "w", encoding="utf-8") as f:
    for i, idx in enumerate(sample_indices):
        row = eval_df.iloc[idx]
        user_msg = build_user_content(row)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(device)

        # 原始模型生成
        with torch.no_grad():
            base_output = base_model.generate(
                **inputs, max_new_tokens=400, temperature=0.7, do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        base_response = tokenizer.decode(base_output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # 微调模型生成
        with torch.no_grad():
            ft_output = ft_model.generate(
                **inputs, max_new_tokens=400, temperature=0.7, do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        ft_response = tokenizer.decode(ft_output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # 真实安利文案
        ground_truth = str(row["安利文案"])[:300]

        entry = f"""
{'='*60}
对比 {i+1}/3: 《{row['电影名']}》 [{row['类型']}]
{'='*60}

📌 输入信息:
{user_msg}

🔵 原始模型输出:
{base_response}

🟢 微调模型输出:
{ft_response}

🟡 真实安利文案 (参考):
{ground_truth}
"""
        print(entry)
        f.write(entry)

print(f"\n  对比结果已保存: {comparison_path}")

print("\n" + "=" * 60)
print("全部完成!")
print("=" * 60)
print(f"  模型: {FINAL_DIR}")
print(f"  Loss曲线: {OUTPUT_DIR}/loss_curve.png")
print(f"  对比结果: {comparison_path}")
