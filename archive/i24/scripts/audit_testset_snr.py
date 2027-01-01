"""审计测试集的 SNR 标定是否真的生效（docs/ISSUES.md I-24）。

**为什么需要这个脚本**：合成测试集时，噪声电平是按"语音功率"配出来的。
如果语音信号带直流偏置，`sum(x**2)` 会把直流能量算成语音能量，功率被高估，
配出来的噪声就下多了——**而合成脚本用同一个含直流的口径自检，必然通过**。
I-24 就是这么潜伏下来的：一个指标如果用生成它的同一套假设去验证，它永远不会报错。

所以这里刻意只用**与生成代码无关的外部检验**：

1. **直流审计**：`|mean(clean)| / rms(clean)`。纯统计量，不依赖任何合成参数。
2. **真实声学 SNR**：先去直流，再算 `||clean||² / ||noisy-clean||²`。
   代数恒等式，零声学假设。拿它和 index.json 标称的 `snr` 比。
3. **单调性不变量**：不处理的带噪信号，其 SI-SDR 本质就是在测输入 SNR，
   **必须随标称 SNR 单调上升**。这是 I-24 唯一露出马脚的地方——
   汇总表完全看不出问题，按 SNR 拆开才暴露。

用法::

    uv run python scripts/audit_testset_snr.py data/testset
    uv run python scripts/audit_testset_snr.py data/testset --out results/dc_audit.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from rtse.audio.io import read_audio
from rtse.cli._console import console  # 本机 cp932 控制台防护，见 docs/ISSUES.md I-11

# 判为"直流污染"的阈值：直流幅度超过 RMS 的 10%。
# 干净样本实测在 1e-3 量级，污染样本在 0.5~1.0，两者相差两个数量级，阈值取在中间很宽松。
DC_RATIO_LIMIT = 0.1
# 标称 SNR 与实测真实 SNR 的容许偏差（dB）。混响会带来零点几 dB 的正常抖动。
SNR_TOLERANCE_DB = 1.5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("testset_dir", help="测试集目录，需包含 index.json")
    p.add_argument("--out", help="把逐条明细写到这个 json（可选）")
    p.add_argument(
        "--t60",
        type=float,
        default=0.3,
        help="按 SNR 汇总时固定的 T60（主表值，默认 0.3）；避免把 T60 扫描的样本混进来",
    )
    args = p.parse_args()

    root = Path(args.testset_dir)
    index_path = root / "index.json"
    if not index_path.exists():
        console.print(f"[red]找不到 {index_path}[/red]")
        return 1

    records = json.loads(index_path.read_text(encoding="utf-8"))["records"]
    rows = []
    for i, r in enumerate(records):
        clean = read_audio(root / r["clean"])
        noisy = read_audio(root / r["noisy"])
        n = min(len(clean), len(noisy))
        clean, noisy = clean[:n], noisy[:n]

        dc = abs(float(clean.mean()))
        rms = float(np.sqrt((clean**2).mean()))
        # 去直流后再算功率比：这才是听得见的那部分信噪比
        c0, x0 = clean - clean.mean(), noisy - noisy.mean()
        denom = float(np.sum((x0 - c0) ** 2))
        ac_snr = 10 * np.log10(float(np.sum(c0**2)) / denom) if denom > 0 else float("inf")

        rows.append(
            {
                "id": r["id"],
                "snr": r["snr"],
                "noise": r["noise"],
                "t60": r.get("t60", 0),
                "dc": dc,
                "rms": rms,
                "dc_ratio": dc / max(rms, 1e-12),
                "true_snr": float(ac_snr),
            }
        )
        if (i + 1) % 100 == 0 or i + 1 == len(records):
            console.print(f"  {i + 1}/{len(records)}", end="\r")
    console.print()

    dirty = [r for r in rows if r["dc_ratio"] > DC_RATIO_LIMIT]
    console.print(
        f"直流审计：[bold]{len(dirty)} / {len(rows)}[/bold] 条超过阈值 "
        f"(|mean|/rms > {DC_RATIO_LIMIT})"
    )

    main_table = [r for r in rows if r["t60"] == args.t60]
    by_snr: dict[float, list[dict]] = defaultdict(list)
    for r in main_table:
        by_snr[r["snr"]].append(r)

    console.print(f"\n主表（T60={args.t60}）标称 SNR vs 去直流后的真实 SNR：")
    console.print(f"{'标称':>7} {'n':>5} {'真实SNR':>9} {'偏差':>8} {'直流污染':>10}")
    bad_cells = []
    for s in sorted(by_snr):
        v = by_snr[s]
        true_mean = st.mean(r["true_snr"] for r in v)
        bias = true_mean - s
        n_dirty = sum(1 for r in v if r["dc_ratio"] > DC_RATIO_LIMIT)
        flag = ""
        if abs(bias) > SNR_TOLERANCE_DB:
            flag = "  [red]✗ 超容差[/red]"
            bad_cells.append((s, bias))
        console.print(
            f"{s:>5}dB {len(v):>5} {true_mean:>9.2f} {bias:>+8.2f} {n_dirty:>6}/{len(v)}{flag}"
        )

    # 不变量：不处理的信号，真实 SNR 必须随标称 SNR 单调上升。
    # 这是唯一不依赖合成代码的检验——汇总均值看不出 I-24，拆开按 SNR 排才暴露。
    labels = sorted(by_snr)
    means = [st.mean(r["true_snr"] for r in by_snr[s]) for s in labels]
    violations = [
        (labels[i], means[i], labels[i + 1], means[i + 1])
        for i in range(len(means) - 1)
        if means[i + 1] <= means[i]
    ]
    console.print()
    if violations:
        console.print("[red]单调性不变量被破坏[/red]（真实 SNR 必须随标称 SNR 上升）：")
        for lo_l, lo_v, hi_l, hi_v in violations:
            console.print(f"  {lo_l}dB → {hi_l}dB：真实 SNR {lo_v:.2f} → {hi_v:.2f}（没有上升）")
    else:
        console.print("[green]✓ 单调性不变量成立[/green]：真实 SNR 随标称 SNR 单调上升")

    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "testset": str(root),
                    "dc_ratio_limit": DC_RATIO_LIMIT,
                    "n_total": len(rows),
                    "n_contaminated": len(dirty),
                    "monotonicity_violations": violations,
                    "per_sample": rows,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        console.print(f"明细已写入 {args.out}")

    if bad_cells or violations:
        console.print(
            "\n[red]测试集未通过审计[/red]——这批数据算出来的 SNR 分层结论不可用，"
            "详见 docs/ISSUES.md I-24"
        )
        return 1
    console.print("\n[green]测试集通过审计[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
