# RTSE · 单通道实时降噪与中文语音识别

**只读研究归档** · Python 3.11 · MIT · 仅保留源码与实验记录，权重需另备

在同一段录音上，降噪让语音更接近干净参考，能让识别器少写错几个字吗？这个项目把传统 DSP、轻量卷积循环网络和原始音频放在同一个评测流程中比较。

**结果取决于评测对象。** 训练 25 轮的 CRN-Nano 在 DNS 留出混音上改善了信号质量。在两套中文数据上，识别器直接接收原音时的平均字错率更低。

## 核心结果

| 测试条件 | 指标 | 原音 | CRN-Nano | 配对变化与 95% 区间 |
|---|---|---:|---:|---:|
| DNS 留出混音，80 条 | SI-SDR ↑ | 4.40 dB | 7.22 dB | **+2.82 dB** [+2.06, +3.63] |
| AISHELL-1 受控混音，80 条 | SI-SDR ↑ | 4.85 dB | 5.20 dB | +0.34 dB [−1.28, +1.82] |
| 同一批 AISHELL-1 混音 | 平均 CER ↓ | 38.33% | 53.75% | **+15.42 个百分点** [+10.06, +21.07] |
| WenetSpeech 真实会议，30 条 | 平均 CER ↓ | 19.93% | 30.07% | **+10.14 个百分点** [+3.17, +16.70] |

每行使用同一批音频做增强前后对照。DNS 和 AISHELL 各有一条额外的干净输入，用来检查模型对干净语音的影响。上表只统计带噪条件和原始会议录音。字错率按句计算再等权平均，识别器为 faster-whisper small。差值从未舍入的逐条测量计算。

**如何解读**　+2.82 dB 来自 DNS，中文 CER 来自另外两套数据。直接检验同一批中文信号时，AISHELL 的 SI-SDR 区间跨零，CER 却明显升高。样本较少，语言、录音条件和训练分布同时变化，无法单独确认哪一项导致退化。真实会议没有对齐的干净参考，只比较识别结果。

[完整对照表及统计口径](docs/METRICS.md#archive-results) · [历史分析](docs/FINDINGS.md) · [原始测量值](results/) · [复核脚本](scripts/recheck_results.py)

## 从素材到实验

1. 用 DNS5 语音、噪声和房间冲激响应在线混音。目标信号保留混响，训练任务为去除加性噪声。用留出素材检查降噪，再用 AISHELL 中文朗读和 WenetSpeech 真实会议检查迁移。
2. 保留原音通路，比较谱减、维纳滤波、MMSE-LSA 和 CRN-Nano。16 kHz 单声道输入使用 512 点分析窗和 256 点帧移。VAD 可独立评估，识别对照默认关闭静音门控。
3. 早期三轮模型过度压低干净语音。后续将训练信噪比上限提高到 35 dB，把恒等样本占比提高到 10%，Nano 训练 25 轮。训练时长和数据配方都改变了，无法从这两轮比较中分离单个改动的贡献。
4. 导出带显式状态的流式 ONNX，检查批量推理、逐帧推理与导出模型的一致性。按同一条目 ID 比较原音和各个前端，分别报告声学指标与中文识别误差。

[数据设计](docs/DATASETS_V1.md) · [训练与导出](src/rtse/train/) · [模型定义](src/rtse/models/crn.py) · [信号处理](src/rtse/dsp/) · [逐帧推理](src/rtse/runtime/) · [评测代码](src/rtse/cli/evaluate.py)

## 不下载权重也能做什么

只复核上表需要 Python 3.11 和 NumPy。脚本读取仓库内的结果文件，不会启动麦克风、下载模型或调用识别服务。

```bash
python scripts/recheck_results.py
```

开发环境使用 [uv](https://docs.astral.sh/uv/) 和仓库中的锁文件。下面的命令检查 Notebook、运行测试，并启动本机 Web 服务。自动化测试可在临时目录导出随机初始化网络。

```bash
uv sync --locked --extra dev
uv run --locked python scripts/validate_notebooks.py
uv run --locked pytest -ra
uv run --locked rtse-server
```

打开 [文件实验台](http://127.0.0.1:8000/lab) 试用 DSP，或查看 [基准看板](http://127.0.0.1:8000/bench)。[麦克风页面](http://127.0.0.1:8000/) 需要浏览器录音权限。归档时 DSP 演示可用，实时 ASR 字幕和 C++ 客户端未完成。32 ms 为前端分析窗长度，整个系统的字幕延迟尚未测定。

## 归档与复现范围

- [恢复指南](docs/SETUP_NEW_MACHINE.md) 说明复核统计、重建训练、测试和离线运行需要哪些材料。音频、预训练或自训权重、训练断点、私人目录和云端文件均不随归档提供。
- [合并版 Colab](notebooks/rtse_colab.ipynb) 包含数据准备、训练与导出三段。按 [Colab 指南](docs/COLAB_GUIDE.md) 生成上传包，在同一运行时可复用已解压语料。重新训练可能得到不同结果。
- [开发日志](docs/PROGRESS.md)、[故障记录](docs/ISSUES.md) 与 [初始计划](docs/PLAN.md) 反映当时的工作状态。当前版本已移除模型文件，历史提交保持原样。另保留 [早期 ASR 练习](archive/ASR_learning/) 和 [旧版 SNR 审计](archive/i24/)，它们没有参与上表计算。
- 代码使用 [MIT 许可](LICENSE)。数据集、依赖与外部模型按其各自许可使用。
