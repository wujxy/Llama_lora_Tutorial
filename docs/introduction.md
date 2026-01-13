# Llama_lora_Tutorial - 项目介绍

## 项目概述

本项目专注于在 Llama-3.2-3B 模型上进行 LoRA 微调实践。项目使用 HuggingFace 格式的 Llama 模型和 HuggingFace 的 LoRA 实现。

**参考教程**: https://www.zeek-l.com/chao-xiang-xi-llama2-lora-wei-diao-shi-zhan/

## 项目结构

```
Llama_lora_Tutorial/
├── data/
│   └── test_data/
│       └── test_input.json       # 测试样本数据
├── huggingface_model/
│   └── Llama-3.2-3B/             # HuggingFace 格式的 Llama 模型
├── llama3/                        # Meta 官方 Llama3 代码仓库
├── meta_models/                   # Meta 原始模型文件目录（预留）
├── scripts/                       # 实用脚本（预留）
├── src/
│   └── test_llama.py              # 模型加载和推理脚本
├── test_run.sh                    # 运行测试的 shell 脚本
├── huggingface_download.sh        # 从 HuggingFace 下载模型
└── meta_download.sh               # 从 Meta 下载原始模型
```

## 模型下载

本项目支持两种方式获取 Llama 模型：

### 方式一：直接从 HuggingFace 下载（推荐）

使用 [`huggingface_download.sh`](huggingface_download.sh) 脚本：

```bash
# 使用 huggingface-cli 下载
pip install huggingface-hub
huggingface-cli download meta-llama/Llama-3.2-3B --local-dir huggingface_model/Llama-3.2-3B
```

或使用 hfd.sh 脚本（本项目中已提供）。

### 方式二：从 Meta 官方下载并转换

1. **下载 Meta 原始模型**

   使用 [`meta_download.sh`](meta_download.sh) 脚本：

   ```bash
   # 安装 llama-stack
   pip install llama-stack

   # 查看可用模型
   llama model list --show-all

   # 下载模型（需要 Meta 账号授权）
   llama model download --source meta --model-id Llama3.2-3B
   ```

   下载时需要设置自定义 URL（在 Meta 官网申请）。

2. **转换为 HuggingFace 格式**

   ```bash
   # 克onet transformers 仓库
   git clone https://github.com/huggingface/transformers.git

   # 执行转换
   python transformers/src/transformers/models/llama/convert_llama_weights_to_hf.py \
       --input_dir ${original_model_path} \
       --model_size 3B \
       --output_dir huggingface_model/Llama-3.2-3B
   ```

## 模型调用

### 环境依赖

```bash
pip install transformers accelerate torch
```

可选依赖（用于后续 LoRA 微调）：
```bash
pip install bitsandbytes peft
```

### 运行测试

项目提供了完整的测试脚本，可以快速验证模型是否正常工作。

**方式一：使用 shell 脚本运行**

```bash
bash test_run.sh
```

**方式二：直接使用 Python 运行**

```bash
python src/test_llama.py \
    --model_path huggingface_model/Llama-3.2-3B \
    --input_data data/test_data/test_input.json
```

### 测试数据

测试数据位于 [`data/test_data/test_input.json`](data/test_data/test_input.json)，包含 10 个不同类型的测试样本：

| ID | 类型 | 描述 |
|----|------|------|
| 1 | question | 事实性问题（法国首都） |
| 2 | explanation | 概念解释（机器学习） |
| 3 | creative | 创意写作（写诗） |
| 4 | comparison | 对比分析（Python vs JavaScript） |
| 5 | translation | 翻译任务（英译中） |
| 6 | list | 列举任务（运动好处） |
| 7 | factual | 事实知识（圆面积公式） |
| 8 | personal | 个人介绍 |
| 9 | scientific | 科学解释（天空颜色） |
| 10 | philosophical | 哲学问题（生命意义） |

### 代码说明

[`src/test_llama.py`](src/test_llama.py) 主要功能：

```python
# 1. 加载测试数据
test_data = load_data(input_data_path)

# 2. 加载模型和分词器
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# 3. 对每个 prompt 进行推理
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True,
)
```

### 输出示例

运行后会在终端输出每个测试样本的模型响应：

```
============================================================
[ID: 1] Type: question
Prompt: What is the capital of France?
------------------------------------------------------------
Response: The capital of France is Paris.
```

## 模型规格

Llama-3.2-3B 模型主要参数：

| 参数 | 值 |
|------|-----|
| 隐藏层维度 | 3072 |
| 注意力头数 | 24 |
| 隐藏层数 | 28 |
| KV 头数 | 8 |
| 词汇表大小 | 128256 |
| 最大序列长度 | 131072 |
| 数据类型 | bfloat16 |

## 下一步

完成模型测试后，可以进行：
- LoRA 微调配置
- 准备训练数据
- 运行微调脚本

（LoRA 相关内容将在后续文档中补充）
