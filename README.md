# Lost in the Middle — Key-Value Retrieval 轻量化复现代码与实验结果

本仓库用于复现论文 *Lost in the Middle: How Language Models Use Long Contexts*（Liu et al., TACL 2024）第 3 节（Figure 6、Figure 7）的 **Key-Value Retrieval（合成键值对检索）** 实验，检验大语言模型在不同上下文长度与目标信息位置下的提取准确率变化，并支持通过 `--query-aware` 参数一键复现第 4.2 节的查询感知上下文编码对比实验。

## 1. 环境准备

- 实测环境：Windows 11 + Python 3.12.10（要求 Python 3.9+）
- 安装依赖：

```powershell
pip install openai matplotlib socksio
```

## 2. 快速复现命令（Windows PowerShell 7）

### 第一步：本地管线自检（不消耗 API 额度）

```powershell
python reproduce_kv_retrieval.py --dry-run --num-keys 140 --num-examples 30
```

### 第二步：运行真实模型复现（以 DeepSeek API 为例）

```powershell
$env:OPENAI_API_KEY = "你的API_KEY"

# 1) 140 键值对 (~7.1K tokens)，对应原论文 Figure 7 中图
python reproduce_kv_retrieval.py --base-url "https://api.deepseek.com/v1" --model "deepseek-chat" --num-keys 140 --num-examples 30 --concurrency 8

# 2) 300 键值对 (~15.1K tokens)，对应原论文 Figure 7 右图
python reproduce_kv_retrieval.py --base-url "https://api.deepseek.com/v1" --model "deepseek-chat" --num-keys 300 --num-examples 20 --concurrency 8

# 3) 600 键值对 (~30.1K tokens)，拓展长上下文压力测试
python reproduce_kv_retrieval.py --base-url "https://api.deepseek.com/v1" --model "deepseek-chat" --num-keys 600 --num-examples 10 --concurrency 5

# 4) 可选：开启查询感知上下文编码对比（原论文 §4.2）
python reproduce_kv_retrieval.py --base-url "https://api.deepseek.com/v1" --model "deepseek-chat" --num-keys 300 --num-examples 20 --query-aware --concurrency 8
```

> 如需使用本地 Ollama 模型（如 `qwen2.5:7b`），只需将 `--base-url` 设为 `http://localhost:11434/v1`、`--api-key` 设为 `ollama`。

## 3. 本次实测结果汇总（`deepseek-chat`, `temperature=0.0`, `seed=42`）

共完成 340 次真实 API 请求（总输入 4,669,787 tokens，总耗时 32.30 s）：

| 实验设置 | 各位置实测准确率（1-based 位置） | 最高 / 最低 | 位置极差 (Max−Min) | 原始记录 |
| :--- | :--- | :---: | :---: | :--- |
| **140 键（~7.1K tok）**（30 条/位） | #1: 100.00%, #35: 100.00%, #70: 100.00%, #105: 96.67%, #140: 96.67% | 100.00% / 96.67% | **3.33%** | `repro_outputs/kv_results_140.json` |
| **300 键（~15.1K tok）**（20 条/位） | #1: 100.00%, #50: 100.00%, #100: 100.00%, #150: 95.00%, #200: 100.00%, #250: 95.00%, #300: 100.00% | 100.00% / 95.00% | **5.00%** | `repro_outputs/kv_results_300.json` |
| **600 键（~30.1K tok）**（10 条/位） | #1: 100.00%, #151: 100.00%, #301: 100.00%, #451: 100.00%, #600: 100.00% | 100.00% / 100.00% | **0.00%** | `repro_outputs/kv_results_600.json` |

![Multi-Length KV Retrieval Comparison](repro_outputs/kv_comparison_combined.png)

## 4. 目录结构

```text
.
├── README.md                                  # 复现说明与实测结果
├── reproduce_kv_retrieval.py                  # 核心复现脚本（对齐原论文 §3 & §4.2）
└── repro_outputs/
    ├── kv_results_140.json                    # 140 键原始统计数据
    ├── kv_results_300.json                    # 300 键原始统计数据
    ├── kv_results_600.json                    # 600 键拓展压力测试数据
    ├── kv_retrieval_curve_140.png             # 140 键单组折线图
    ├── kv_retrieval_curve_300.png             # 300 键单组折线图
    ├── kv_retrieval_curve_600.png             # 600 键单组折线图
    └── kv_comparison_combined.png             # 三组长度综合对比图（含 2023 基线参考）
```

## 5. 原论文与官方参考资源

- 正式论文（TACL 2024）：https://aclanthology.org/2024.tacl-1.9/ （DOI: `10.1162/tacl_a_00638`）
- arXiv 预印本：https://arxiv.org/abs/2307.03172
- 官方开源仓库：https://github.com/nelson-liu/lost-in-the-middle
