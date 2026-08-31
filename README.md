# 电影安利微调项目

## 项目简介

本项目基于 **Qwen2.5-0.5B-Instruct** 大语言模型，使用 **LoRA + SFT（Supervised Fine-Tuning）** 微调技术，训练一个能够自动撰写豆瓣/小红书风格电影安利文案的模型。

注意：本项目主要为了跑通lora微调的流程，若想详细学习微调项目的实战，建议参考其他项目或教程。

整个流程包含：数据集构建（含提示词工程批量生成安利文案）→ 数据格式转换（CSV → ChatML messages）→ LoRA 微调训练 → 效果评估与可视化。

---

## 技术栈

| 组件 | 说明 |
|------|------|
| 基座模型 | Qwen2.5-0.5B-Instruct（ChatML 格式） |
| 微调方法 | LoRA（Low-Rank Adaptation），r=8, alpha=16 |
| 训练框架 | HuggingFace Transformers + TRL（SFTTrainer） |
| 数据格式 | ChatML / messages（system + user + assistant） |
| GPU | Tesla P4 7.5GB × 2（指定 GPU 0 单卡训练） |
| API 辅助 | DeepSeek API（批量生成安利文案训练数据） |
| 外部数据源 | TMDB API（补全电影简介） |

---

## 数据集

### 数据来源

原始数据为电影信息 CSV（电影名、类型、主演、地区、导演、评分、电影简介），按电影类型分类，同一部电影可因类型不同而作为多条数据存在。

### 数据筛选规则

- 评分 ≥ 7.5 的高质量电影
- 排除武侠、灾难、西部、情色、歌舞、同性、恐怖、音乐、剧情、喜剧、历史、冒险、传记等类型
- 按"电影名 + 类型"去重
- 每个类型最多取 500 条，按评分降序排列

### 最终数据集

| 数据集 | 行数 | 类型数 | 评分范围 | 安利文案覆盖率 |
|--------|------|--------|----------|----------------|
| 训练集（movies_train.csv） | 3206 | 8 类 | 7.5 - 9.7 | 100% |
| 测试集（movies_test.csv） | 794 | 8 类 | 7.6 - 9.6 | 100% |

### 类型分布

训练集 8 个类型均匀分布，每个类型约 397-406 条：

| 类型 | 训练集条数 |
|------|-----------|
| 悬疑 | 406 |
| 犯罪 | 405 |
| 动作 | 401 |
| 战争 | 401 |
| 爱情 | 400 |
| 惊悚 | 398 |
| 奇幻 | 398 |
| 科幻 | 397 |

### 数据字段

| 字段 | 说明 |
|------|------|
| 电影名 | 电影名称（允许重复，按类型区分） |
| 类型 | 电影类型（悬疑/犯罪/动作/战争/爱情/惊悚/奇幻/科幻） |
| 主演 | 主要演员列表 |
| 地区 | 出品地区 |
| 导演 | 导演列表 |
| 评分 | 豆瓣评分（7.5+） |
| 电影简介 | 电影剧情简介（通过本地数据源 + TMDB API 补全至 100%） |
| 安利文案 | 五层递进式安利文案（提示词工程 + DeepSeek API 生成） |

---

## 安利文案写作规范（五层递进式结构）

每条安利文案严格遵循以下五层结构，段落间用 `\n` 换行：

| 层级 | 标识 | 内容 |
|------|------|------|
| 第1段 | 开场钩子 | "姐妹们！！！《XXX》的XXX谁懂啊！！！"开头，点明电影名 + 核心卖点 |
| 第2段 | 🎬 剧情简介 | 用自己的话重述核心剧情，不剧透结局，**按类型差异化侧重点** |
| 第3段 | 💡 最戳我的是 | 优先写真实金句 → 记不清写大意 → 完全不记得改用场景描述 |
| 第4段 | 🎬 价值升维 | "你以为这是X？格局小了！它真正讲的是Y" 句式点出深层主题 |
| 第5段 | 🎬 结尾推荐 | 明确推荐人群 + 播放平台 + 个人动作 |

### 类型差异化策略

同一部电影可能同时属于多个类型，安利文案根据类型调整侧重点：

- **爱情类**：侧重感情线、人物关系变化、谁和谁的羁绊
- **惊悚类**：侧重哪里吓人、哪个镜头最毛骨悚然、视觉冲击
- **犯罪类**：侧重诡计设计、反转、破案逻辑、正邪对抗
- **动作/战争类**：侧重打斗场面、战术调度、英雄主义
- **科幻/奇幻类**：侧重世界观设定、特效画面、脑洞

---

## 提示词工程与批量生成

### DeepSeek API 批量生成（auto_fill_promotion.py）

使用精心设计的 system prompt 调用 DeepSeek API，批量生成安利文案：

- **批量处理**：每批 10 部电影，用 `===MOVIE_SEP===` 分隔输出
- **断点续传**：每批完成后写入 CSV 并备份 `.bak_progress`
- **重试机制**：API 调用失败自动重试 3 次（指数退避）
- **批量失败降级**：批量调用失败后自动降级为单条调用
- **文案清洗**：自动去除编号前缀、#标签、空段、多余换行

---

## 微调训练

### 数据格式：ChatML / messages

选择 ChatML 而非 Alpaca 格式的原因：

| 对比项 | Alpaca 格式 | ChatML / messages 格式 |
|--------|------------|----------------------|
| 结构 | instruction + input + output | system + user + assistant |
| Loss 计算 | 全文参与 | 只对 assistant 部分计算 loss |
| 与 Qwen 兼容 | 不一致 | 完全一致（预训练即用 ChatML） |
| 多轮对话 | 不支持 | 原生支持 |
| 训练效率 | 较低 | 更高（信号集中） |

数据转换示例：

```python
# CSV 行 → messages 格式
messages = [
    {"role": "system", "content": "你是豆瓣/小红书风格的电影安利博主..."},
    {"role": "user", "content": "电影名：肖申克的救赎\n类型：犯罪\n主演：蒂姆·罗宾斯...\n简介：..."},
    {"role": "assistant", "content": "姐妹们！！！《肖申克的救赎》的9.7分谁懂啊！！！..."},
]
```

### 训练参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | Qwen2.5-0.5B-Instruct | 0.5B 参数量，适合单卡 7.5GB |
| epochs | 3 | 训练轮数 |
| batch_size | 8 | per_device_train_batch_size |
| gradient_accumulation | 2 | 等效 batch_size = 16 |
| learning_rate | 2e-4 | LoRA 微调推荐值 |
| lr_scheduler | cosine | 余弦退火 |
| warmup_steps | 20 | 前期线性升温 |
| max_length | 768 | 根据 token 长度 p95 设置 |
| fp16 | True | 混合精度训练 |
| gradient_checkpointing | True | 用计算换显存 |
| assistant_only_loss | True | 只对 assistant 回复计算 loss |

### LoRA 配置

| 参数 | 值 |
|------|-----|
| r（秩） | 8 |
| alpha | 16 |
| dropout | 0.05 |
| target_modules | q_proj, k_proj, v_proj, o_proj |
| bias | none |

### 训练流程

```bash
cd /workspace/deployment/Finetune
myenv/bin/python -u finetune/sft_trainer.py
```

训练完成后输出：

- `output/qwen-movie-sft-lora/` — 训练检查点（每 50 步保存）
- `output/qwen-movie-sft-lora/loss_curve.png` — 训练/评估 loss 曲线
- `output/qwen-movie-sft-lora/comparison.txt` — 原始模型 vs 微调模型生成对比
- `output/qwen-movie-sft-lora-final/` — 最终 LoRA adapter
- `output/qwen-movie-sft-lora/log_history.json` — 完整训练日志

---

## 项目结构

```
Finetune/
├── README.md                          # 项目说明文档
├── data/                              # 数据集目录
│   ├── movies_train.csv               # 训练集（3206 行，安利文案 100%）
│   ├── movies_test.csv                # 测试集（794 行，安利文案 100%）
│   ├── movie_10_utf8.csv              # 原始数据源
│   ├── movies_still_missing.csv       # 缺少安利文案的数据
│   └── movies_utf8.csv                # 用于填充电影简介的数据集
├── finetune/                          # 代码目录
│   ├── sft_trainer.py                 # SFT 微调主脚本（训练 + 评估 + 可视化）
│   ├── auto_fill_promotion.py         # DeepSeek API 批量生成安利文案
│   ├── data_preprocess.py             # 数据预处理与筛选
│   └── clean_existing_promotions.py   # 安利文案清洗（去空段、去#标签）
├── models/                            # 模型目录
│   └── Qwen2.5-0.5B-Instruct/         # 基座模型
├── output/                            # 训练输出目录
│   └── qwen-movie-sft-lora/           # 训练产物
└── myenv/                             # Python 虚拟环境
```

---

## 训练效果评估

### 1. Loss 曲线

训练过程中每 10 步记录 train loss，每 50 步记录 eval loss，最终绘制为 `loss_curve.png`，直观展示模型收敛情况。

### 2. 生成对比

从测试集随机抽取 3 部电影，分别用原始模型和微调模型生成安利文案，与真实文案对比，直观展示微调效果：

- **原始模型**：未微调的 Qwen2.5-0.5B-Instruct 基线输出
- **微调模型**：LoRA 微调后的输出
- **真实文案**：测试集中的安利文案参考

### 3. 评估指标

- **Train Loss**：训练集上的损失值，反映模型拟合程度
- **Eval Loss**：测试集上的损失值，反映泛化能力
- **Best Eval Loss**：标注最佳评估点，防止过拟合判断
