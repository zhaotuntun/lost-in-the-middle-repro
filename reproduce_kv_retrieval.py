#!/usr/bin/env python3
"""
Lost in the Middle (Liu et al., TACL 2024) — Key-Value Retrieval 轻量化复现脚本

严格对齐原论文第 3 节（Figure 6、Figure 7）与第 4.2 节实验协议：
1. 生成 128-bit 随机 UUID 键值对（JSON 字符串序列化），彻底剥离自然语言语义与预训练记忆干扰；
2. 默认采样位置与原论文 Figure 7 一致：
   - 75 键（~4K tokens）：第 1, 25, 50, 75 位
   - 140 键（~8K tokens）：第 1, 35, 70, 105, 140 位
   - 300 键（~16K tokens）：第 1, 50, 100, 150, 200, 250, 300 位
3. 提示词格式与原论文 Figure 6 一致，并支持 `--query-aware` 参数一键复现第 4.2 节查询感知上下文编码对比；
4. 使用贪婪解码（temperature=0.0），支持任意 OpenAI 兼容 API 或本地推理服务；
5. 自动输出 Markdown 汇总表、JSON 原始记录及符合学术规范的位置-准确率折线图。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 原论文 Figure 7 使用的目标键位置（1-based 索引）
PAPER_POSITIONS_1BASED: dict[int, list[int]] = {
    75: [1, 25, 50, 75],
    140: [1, 35, 70, 105, 140],
    300: [1, 50, 100, 150, 200, 250, 300],
}

# 经色盲安全校验的浅色背景配色方案（蓝 / 橙）与中性墨色
SERIES_COLORS = {
    "standard": "#2a78d6",
    "query_aware": "#eb6834",
}
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_COLOR = "#e2e1dd"


@dataclass
class KVSample:
    position_index: int  # 0-based
    position_1based: int
    target_key: str
    target_value: str
    prompt: str


def resolve_positions(num_keys: int) -> list[int]:
    """返回 0-based 测试位置列表，优先匹配原论文 Figure 7 的位置刻度。"""
    if num_keys in PAPER_POSITIONS_1BASED:
        return [p - 1 for p in PAPER_POSITIONS_1BASED[num_keys]]
    if num_keys <= 5:
        return list(range(num_keys))
    return sorted({0, num_keys // 4, num_keys // 2, (3 * num_keys) // 4, num_keys - 1})


def format_kv_prompt(
    pairs: list[tuple[str, str]],
    target_key: str,
    query_aware: bool = False,
) -> str:
    """按原论文 Figure 6 构造提示词；启用 query_aware 时在 JSON 前后均给出目标键（§4.2）。"""
    # 与原论文 Figure 6 一致：每行一个键值对，紧凑展示 JSON 对象
    lines = [f'"{k}": "{v}"' for k, v in pairs]
    json_blob = "{" + ",\n ".join(lines) + "}"
    instruction = "Extract the value corresponding to the specified key in the JSON object below."
    if query_aware:
        return (
            f"{instruction}\n\n"
            f'Key: "{target_key}"\n\n'
            f"JSON data:\n{json_blob}\n\n"
            f'Key: "{target_key}"\n'
            f"Corresponding value:"
        )
    return (
        f"{instruction}\n\n"
        f"JSON data:\n{json_blob}\n\n"
        f'Key: "{target_key}"\n'
        f"Corresponding value:"
    )


def generate_kv_dataset(
    num_keys: int,
    num_examples: int,
    positions: list[int],
    seed: int = 42,
    query_aware: bool = False,
) -> list[KVSample]:
    """按 Liu et al. (TACL 2024) §3.1 协议构造无语义 128-bit UUID 键值对样本。"""
    rng = random.Random(seed)
    samples: list[KVSample] = []

    def make_uuid() -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    for pos in positions:
        for _ in range(num_examples):
            pairs = [(make_uuid(), make_uuid()) for _ in range(num_keys)]
            target_key, target_value = pairs[pos]
            prompt = format_kv_prompt(pairs, target_key, query_aware=query_aware)
            samples.append(
                KVSample(
                    position_index=pos,
                    position_1based=pos + 1,
                    target_key=target_key,
                    target_value=target_value,
                    prompt=prompt,
                )
            )
    return samples


def query_model(
    client: Any,
    model: str,
    prompt: str,
    max_retries: int = 4,
) -> tuple[str, int, int]:
    """调用 OpenAI 兼容 Chat Completions API（temperature=0.0 贪婪解码），返回 (文本, 输入tokens, 输出tokens)。"""
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=64,
            )
            content = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) or 0
            out_tok = getattr(usage, "completion_tokens", 0) or 0
            return content, in_tok, out_tok
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait_sec = 2 * attempt
            print(f"  [重试 {attempt}/{max_retries}] 请求失败: {exc}，{wait_sec}s 后重试...")
            time.sleep(wait_sec)
    return "", 0, 0


def evaluate_predictions(
    samples: list[KVSample],
    predictions: list[str],
    positions: list[int],
    num_keys: int,
) -> dict[int, dict[str, Any]]:
    """按原论文 §3.1 口径计算各位置准确率：判断精确目标值是否出现在预测输出中。"""
    stats: dict[int, dict[str, Any]] = {
        pos: {"correct": 0, "total": 0, "position_1based": pos + 1}
        for pos in positions
    }
    for sample, pred in zip(samples, predictions):
        pos = sample.position_index
        stats[pos]["total"] += 1
        if sample.target_value.lower() in pred.lower():
            stats[pos]["correct"] += 1

    for pos, item in stats.items():
        total = max(item["total"], 1)
        item["accuracy"] = round(item["correct"] / total * 100.0, 2)
        item["pct"] = round(pos / max(num_keys - 1, 1) * 100)
    return stats


def plot_u_curve(
    stats: dict[int, dict[str, Any]],
    model_name: str,
    num_keys: int,
    num_examples: int,
    output_png: Path,
    query_aware: bool = False,
    is_dry_run: bool = False,
) -> None:
    """绘制位置-准确率折线图，可直接插入期末作业 Word 报告。"""
    sorted_positions = sorted(stats.keys())
    x_indices = list(range(len(sorted_positions)))
    x_labels = [
        f"#{stats[p]['position_1based']}\n({stats[p]['pct']}%)"
        for p in sorted_positions
    ]
    y_vals = [stats[p]["accuracy"] for p in sorted_positions]
    line_color = SERIES_COLORS["query_aware"] if query_aware else SERIES_COLORS["standard"]

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(
        x_indices,
        y_vals,
        marker="o",
        linewidth=2.0,
        markersize=8.5,
        color=line_color,
        markerfacecolor=line_color,
        markeredgecolor="#ffffff",
        markeredgewidth=1.6,
        zorder=3,
    )

    # 标注起点、谷底、终点（若总点数 <= 7 且不拥挤则全部标注，文字用中性墨色）
    for idx, val in enumerate(y_vals):
        y_offset = -16 if val > 95 else 9
        ax.annotate(
            f"{val:.1f}%",
            (idx, val),
            textcoords="offset points",
            xytext=(0, y_offset),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=INK_PRIMARY,
        )

    mode_tag = "Query-Aware (§4.2)" if query_aware else "Standard (§3)"
    title = f"Key-Value Retrieval by Position — {model_name}"
    if is_dry_run:
        title = f"[DRY-RUN CHECK] {title}"
    subtitle = f"{num_keys} KV pairs | {num_examples} examples/pos | {mode_tag} | temperature=0.0"

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=22, color=INK_PRIMARY, loc="left")
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.0,
        color=INK_SECONDARY,
        va="bottom",
        ha="left",
    )
    ax.set_xlabel("Position of Target Key in JSON Context (1-based index & relative %)", fontsize=10.0, labelpad=8, color=INK_SECONDARY)
    ax.set_ylabel("Accuracy (%)", fontsize=10.0, labelpad=8, color=INK_SECONDARY)
    ax.set_xticks(x_indices)
    ax.set_xticklabels(x_labels, fontsize=9.2, color=INK_PRIMARY)
    ax.tick_params(axis="y", colors=INK_SECONDARY, labelsize=9.2)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="-", linewidth=0.8, color=GRID_COLOR, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(INK_SECONDARY)

    fig.tight_layout()
    fig.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lost in the Middle (TACL 2024) — Key-Value Retrieval 轻量化复现脚本"
    )
    parser.add_argument("--base-url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", type=str, default="deepseek-chat", help="被测模型名称")
    parser.add_argument("--num-keys", type=int, default=75, help="每条样本中的键值对数量（原论文为 75 / 140 / 300）")
    parser.add_argument("--num-examples", type=int, default=30, help="每个位置测试样本数（原论文为 500，轻量化建议 30–50）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--concurrency", type=int, default=5, help="并发请求数（建议 1–8）")
    parser.add_argument(
        "--query-aware",
        action="store_true",
        help="启用查询感知上下文编码（将目标 Key 同时放在 JSON 前后，复现原论文 §4.2）",
    )
    parser.add_argument("--output-dir", type=str, default="repro_outputs", help="结果输出目录")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="不调用 API，仅用占位数据自检脚本管线（输出文件名带 dry_run_ 前缀，不可写入正式报告）",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    k = args.num_keys
    positions = resolve_positions(k)
    samples = generate_kv_dataset(
        k,
        args.num_examples,
        positions,
        seed=args.seed,
        query_aware=args.query_aware,
    )

    mode_str = "Query-Aware (§4.2)" if args.query_aware else "Standard (§3)"
    print("=" * 64)
    print("Lost in the Middle (Liu et al., TACL 2024) — Key-Value Retrieval")
    print(f"Python: {platform.python_version()} | OS: {platform.system()} {platform.release()}")
    print(
        f"模型: {args.model} | 模式: {mode_str} | 键值对数: {k} | "
        f"位置: {[p + 1 for p in positions]} | 总样本: {len(samples)}"
    )
    print("=" * 64)

    predictions: list[str] = [""] * len(samples)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    elapsed_sec = 0.0

    if args.dry_run:
        print("[DRY-RUN 自检模式] 跳过真实 API 调用，仅验证数据生成、评测与画图管线。")
        print("注意：dry-run 输出仅供自检，严禁作为真实实验数据写入作业报告！")
        rng = random.Random(args.seed)
        mid_idx = len(positions) // 2
        for idx, s in enumerate(samples):
            dist = abs(positions.index(s.position_index) - mid_idx) / max(mid_idx, 1)
            p_ok = 0.98 if args.query_aware else (0.68 + 0.28 * dist)
            predictions[idx] = s.target_value if rng.random() < p_ok else "dry-run-miss"
    else:
        if not args.api_key:
            print(
                "错误：未提供 API Key。请先设置环境变量 OPENAI_API_KEY 或通过 --api-key 传入。",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            from openai import OpenAI
        except ImportError:
            print("错误：未安装 openai 库，请先运行 -> pip install openai", file=sys.stderr)
            sys.exit(1)

        client = OpenAI(api_key=args.api_key, base_url=args.base_url)
        start_time = time.time()
        workers = max(1, args.concurrency)
        completed = 0

        if workers == 1:
            for idx, sample in enumerate(samples):
                pred, in_tok, out_tok = query_model(client, args.model, sample.prompt)
                predictions[idx] = pred
                total_prompt_tokens += in_tok
                total_completion_tokens += out_tok
                completed += 1
                if completed % 10 == 0 or completed == len(samples):
                    print(f"进度: {completed}/{len(samples)} ({time.time() - start_time:.1f}s)", flush=True)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(query_model, client, args.model, sample.prompt): idx
                    for idx, sample in enumerate(samples)
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    pred, in_tok, out_tok = fut.result()
                    predictions[idx] = pred
                    total_prompt_tokens += in_tok
                    total_completion_tokens += out_tok
                    completed += 1
                    if completed % 15 == 0 or completed == len(samples):
                        print(f"进度: {completed}/{len(samples)} ({time.time() - start_time:.1f}s)", flush=True)

        elapsed_sec = round(time.time() - start_time, 2)
        print(
            f"API 统计: 总耗时 {elapsed_sec}s | 输入 tokens: {total_prompt_tokens:,} | "
            f"输出 tokens: {total_completion_tokens:,}"
        )

    stats = evaluate_predictions(samples, predictions, positions, k)

    print("\n### 复现结果汇总表（可直接填入报告第 4 章）\n")
    print("| 目标键位置（1-based） | 相对位置 | 正确数 / 总数 | 准确率 (%) |")
    print("| :---: | :---: | :---: | ---: |")
    accs = []
    for p in sorted(stats.keys()):
        st = stats[p]
        accs.append(st["accuracy"])
        print(
            f"| 第 {st['position_1based']} / {k} 位 | {st['pct']}% | "
            f"{st['correct']} / {st['total']} | {st['accuracy']:.2f}% |"
        )

    gap = round(max(accs) - min(accs), 2)
    print(
        f"\n最高准确率: {max(accs):.2f}% | 最低准确率: {min(accs):.2f}% | "
        f"位置极差 (Max - Min): {gap:.2f} 个百分点"
    )

    prefix = "dry_run_" if args.dry_run else ""
    suffix = "_query_aware" if args.query_aware else ""
    result_json = out_dir / f"{prefix}kv_results_{k}{suffix}.json"
    result_png = out_dir / f"{prefix}kv_retrieval_curve_{k}{suffix}.png"

    with result_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "model": args.model,
                    "base_url": args.base_url,
                    "num_keys": k,
                    "positions_1based": [p + 1 for p in positions],
                    "num_examples_per_position": args.num_examples,
                    "query_aware": args.query_aware,
                    "seed": args.seed,
                    "temperature": 0.0,
                    "dry_run": args.dry_run,
                    "python_version": platform.python_version(),
                    "os": f"{platform.system()} {platform.release()}",
                },
                "summary": stats,
                "max_accuracy": max(accs),
                "min_accuracy": min(accs),
                "max_min_gap": gap,
                "usage": {
                    "elapsed_sec": elapsed_sec,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    plot_u_curve(
        stats,
        args.model,
        k,
        args.num_examples,
        result_png,
        query_aware=args.query_aware,
        is_dry_run=args.dry_run,
    )
    print(f"\n已保存结果文件：\n  - {result_json.resolve()}\n  - {result_png.resolve()}")


if __name__ == "__main__":
    main()
