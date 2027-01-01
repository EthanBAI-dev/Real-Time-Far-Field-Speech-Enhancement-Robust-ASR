# RTSE 归档、恢复与复现实验

本页以 Git 提交 `3bcb5660aa7949ce9584042a2fa2861fda237f39` 的代码和评测为准。
若只想读实验结论，直接打开 [METRICS 第 4 节](METRICS.md) 和 [FINDINGS 的 F-15](FINDINGS.md)，无需下载语料。

## 1. 能恢复到哪一步

| 目的 | 仓库提供 | 需要另备 |
|---|---|---|
| 看代码、复核结果 | `src/rtse/`、`tests/`、`scripts/`、`results/v2_*.json`、文档 | 无 |
| 运行降噪与 Web 演示 | 三种 DSP、25 轮训练的 Nano ONNX、`web/` | Python 环境和自己的输入音频 |
| 重新测 CER | ASR 封装、中文归一化和评测命令 | 固定测试集和 faster-whisper 权重 |
| 从头训练 | 合并 Notebook、数据配方、训练和导出代码 | Colab 运行时、Drive 空间及语料访问权限 |
| 接着某轮训练 | 断点加载代码 | 对应轮次的 `last.pt`。若没有外部备份，只能重新训练 |

Git 不保存本机虚拟环境、原始音频、生成的测试集、第三方参考仓库、DNSMOS、训练断点、打包目录和回传 ZIP。
本地的 `results/manifest.json` 记录临时路径，由数据准备阶段生成。云盘上是否仍有旧文件需要单独核实。
`models/_untrained/` 只用于接口测试。顶层 `models/crn-nano.onnx` 可推理，无法还原优化器状态。
`models/export_info.json` 来自早期冒烟提交 `cea0497`，不能用来证明 25 轮权重的导出误差。

## 2. 恢复环境

安装 Git 和 [uv](https://docs.astral.sh/uv/)，在终端执行以下命令。项目限定 Python 3.11，依赖由 `uv.lock` 固定。

```bash
git clone https://github.com/EthanBAI-dev/Real-Time-Far-Field-Speech-Enhancement-Robust-ASR.git
cd Real-Time-Far-Field-Speech-Enhancement-Robust-ASR
uv sync --locked --extra dev
uv run --locked python scripts/validate_notebooks.py
uv run --locked pytest -ra
uv run --locked rtse-doctor
```

首次同步需要联网。自检提示缺少 Colab 产物时，可以先运行第 3 节。
如要精确复查历史代码，可在单独目录运行 `git worktree add --detach ../rtse-baseline 3bcb566`。
在替换模型前核对文件指纹，macOS 可用 `shasum -a 256 models/crn-nano.onnx`。

```text
b52d276d4987be16fe4578026f1d51ff386c6cbae91011128a960bc2284523d5
```

## 3. 先验证本机推理

把自己的音频放在仓库根目录，命名为 `input.wav`。也可以用下面的命令在空目录中生成两秒测试信号。
它只能检验读写、分帧和推理，不能评价音质。

```bash
uv run python -c "import numpy as np, soundfile as sf; t=np.arange(32000)/16000; sf.write('input.wav',0.1*np.sin(2*np.pi*220*t)+0.01*np.random.default_rng(0).normal(size=len(t)),16000)"
```

```bash
uv run rtse-enhance --method wiener input.wav wiener.wav
uv run rtse-enhance --method crn-nano input.wav nano.wav
uv run rtse-server
```

合成测试应得到两个 16 kHz、32000 采样点的文件。在浏览器打开
[麦克风演示](http://127.0.0.1:8000/)、[文件实验台](http://127.0.0.1:8000/lab)
或[基准页](http://127.0.0.1:8000/bench)。用 Ctrl+C 关闭服务。
单独转写可执行 `uv run rtse-asr transcribe input.wav`，首次使用可能下载 faster-whisper 模型。

### 处理链如何工作

1. `audio/` 把输入统一为 16 kHz 单声道。512 点窗、256 点帧移对应 32 ms 窗长和 16 ms 帧移。
2. `vad/` 提供能量与谱平坦度联合判决、WebRTC 和 Silero。评测默认关闭静音衰减，单独用 `--vad-gate` 测门控影响。
3. `dsp/` 用 MCRA 估计噪声，再由谱减、Wiener 或 MMSE-LSA 计算增益。神经分支在 `models/crn.py`，因果卷积和单向 GRU 预测复数掩码。
4. `runtime/` 统一逐帧推理和重建。比较方法时固定输入、识别器、归一化规则和测试样本，并保留 `none` 对照。训练目标保留混响，只去除加性噪声。

## 4. 云端数据、重训与回传

若已有可信回传包，可直接跳到本节末尾。否则先在本地打包。

```bash
uv run python scripts/validate_notebooks.py
uv run python scripts/pack_for_colab.py
```

只有修改了三个分册或合并逻辑时，才需要先运行 `uv run python scripts/build_merged_notebook.py`。
把 `dist/colab_upload/` 中两个文件一起上传到下面的位置。保留代码 ZIP 的压缩状态。

```text
MyDrive/Audio AI/RTSE/
├── colab_upload/
│   ├── rtse_colab.ipynb
│   └── rtse-colab.zip
├── archives/                    下载缓存
└── colab_outputs/
    ├── checkpoints/             每个模型的 last.pt、best.pt、history.json
    ├── models/                  ONNX 和导出验证
    ├── testsets/                三套固定评测集
    ├── manifest.json
    ├── training_gates.json
    ├── colab_metrics.json
    └── rtse_handoff.zip
```

1. 用 Colab 打开 `rtse_colab.ipynb`，选择 GPU，核对 `DRIVE_ROOT`。用 `DATA_MODE='hybrid'`、`QUICK_TEST=False`、`SMOKE_RUN=True` 先走通流程。建议为每次独立实验使用新的输出目录，避免自动载入别的实验的断点。
2. **PART 1** 下载约 20 GB 语料，在临时盘预留约 40–60 GB 解压空间。保留 `archives/` 和标记文件。切换运行时会丢失 `/content` 中的已解压数据，同一运行时内无需为训练重复解压。核对说话人划分、噪声和 RIR 留出、RT60、实测 SNR 与恒等样本。
3. **PART 2** 在线混音训练。冒烟配置只跑 Nano 3 轮，正式默认是 Nano 和 Lite 各 60 轮。若要按历史轮数做对照，把训练轮数设为 25，训练和导出两处的 `MODELS` 都设为 `['crn-nano']`。历史评测用的是 81/81/30 条的小集。轮数相同仍可能因抽样、数据版本和运行环境而有差异。
4. 续训前确认 `colab_outputs/checkpoints/<模型名>/last.pt` 属于同一配方。查看 `history.json` 与 `training_gates.json`，正式导出的干净透传 SI-SDR 需至少 20 dB，混音增益需大于 0。
5. **PART 3** 从 `best.pt` 导出，核对 PyTorch 整段、流式与 ONNX 输出一致且状态形状稳定。检查本轮每个模型都显示 PASS。完整步骤见 [Colab 指南](COLAB_GUIDE.md)。

下载 `colab_outputs/rtse_handoff.zip`，先解到独立目录。以下命令在仓库根目录运行，假定 ZIP 已放在该目录，`restore/` 之前不存在。

```bash
uv run python -m zipfile -e rtse_handoff.zip restore
uv run python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path("restore/rtse_handoff")
info = json.loads((root / "HANDOFF_MANIFEST.json").read_text(encoding="utf-8"))
assert len(info["files"]) == info["file_count_without_manifest"] > 0
for entry in info["files"]:
    p = root / entry["path"]
    assert p.stat().st_size == entry["bytes"], p
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"], p
print("已校验", len(info["files"]), "个文件", info["models"], "smoke_run =", info["smoke_run"])
PY
```

只评测 Git 内的模型时，把校验后的 `restore/rtse_handoff/data/testsets/` 放入 `data/testsets/` 即可。
要评测新模型时，给下节命令增加 `--models restore/rtse_handoff/models`，保留归档权重和历史结果。

## 5. 重跑评测与解释结果

```bash
uv run rtse-eval data/testsets/dns_objective --skip-cer --out results/recheck_dns.json
uv run rtse-eval data/testsets/aishell_controlled --asr-model small --out results/recheck_aishell.json
uv run rtse-eval data/testsets/wenetspeech_real --asr-model small --skip-objective --out results/recheck_wenet.json
```

更换模型、测试集或 ASR 参数后使用新输出文件，避免混入断点续跑的结果。需要 PESQ 时参见 `pyproject.toml` 的 `quality` 可选依赖。DNSMOS 权重由 Colab 导出评测段另行获取。

| 历史样本 | 25 轮 Nano 相对原始输入 | 解读 |
|---|---|---|
| DNS 81 条 | 非恒等样本配对平均 ΔSI-SDR +2.82 dB | 训练域内去噪有收益 |
| AISHELL 81 条 | 配对 ΔCER +0.154 | 中文受控识别变差 |
| WenetSpeech 30 条 | 配对 ΔCER +0.101 | 真实会议识别变差，缺少干净参考，不算 SI-SDR |

CER 越低越好。配对增量使用逐条差值，不能用四舍五入后的总体均值反推。
详见 [数据隔离和评测前提](DATASETS_V1.md)、[实验发现](FINDINGS.md) 和 [故障记录](ISSUES.md)。

## 6. 早期直流偏置审计

[archive/i24/](../archive/i24/) 保存早期本地实验，使用已停用的 `data/testset` 单集格式。
其中 780 条有 501 条超过直流比例门限。此批历史数据不能并入 V1 三套测试集。

- `results/i24_dc_offset_audit.json` 是逐样本审计，`results/local_metrics.json` 是当时的指标。
- `scripts/audit_testset_snr.py` 检查直流占比、去直流 SNR 和分档单调性。只有持有旧格式数据时才可执行 `uv run python archive/i24/scripts/audit_testset_snr.py data/testset`。
- `notes.patch` 保存当时三份文档的增量，后续处理见 [ISSUES 中的 I-24](ISSUES.md)。如需复原旧笔记，可在仓库根目录执行以下命令，不会修改当前分支。

```bash
git worktree add --detach ../rtse-i24 0d44768
git -C ../rtse-i24 apply --check ../Real-Time-Far-Field-Speech-Enhancement-Robust-ASR/archive/i24/notes.patch
git -C ../rtse-i24 apply ../Real-Time-Far-Field-Speech-Enhancement-Robust-ASR/archive/i24/notes.patch
```

## 7. 恢复独立练习 ASR_learning

[archive/ASR_learning/](../archive/ASR_learning/) 保留了原项目的两个 Python 源文件。这个练习独立于 RTSE，不需要启动 Web 服务。

| 文件 | 用途 |
|---|---|
| [main.py](../archive/ASR_learning/main.py) | 用 sounddevice 录制单声道音频，交给 faster-whisper，识别文字输出到终端 |
| [models/downloadmodels.py](../archive/ASR_learning/models/downloadmodels.py) | 原始批量下载脚本，按当前工作目录创建 tiny、small、medium 三个目录 |

### 直接运行

在仓库根目录执行以下命令。先确认系统允许终端使用麦克风，选择合适的默认输入设备。开始运行后会持续采集，按 Ctrl+C 退出。

```bash
uv sync --locked --extra mic
uv run --locked --extra mic python -m sounddevice
uv run --locked --extra mic python archive/ASR_learning/main.py
```

程序先输出 CTranslate2 版本，再按名称加载 `small`，使用 CPU 和 int8。首次加载可能联网下载模型。
每段实际采集 **3 秒**（源码注释写了 5 秒，以变量为准），16 kHz、float32、单声道，每段 48000 个采样点。
等待录音结束后，去掉单声道维度，设置 `beam_size=5`，拼接各段文字打印。识别期间没有继续采集，长对话可能漏字。
程序没有保存录音或转写文本，也没有使用 RTSE 的前端降噪。

### 只下载需要的模型或离线运行

正常使用 `main.py` 无需运行批量下载脚本。若需要离线使用，联网时在仓库根目录执行以下命令，只下载 small。

```bash
uv run --locked --extra mic python -c "from faster_whisper.utils import download_model; print(download_model('small', output_dir='archive/ASR_learning/models/faster-whisper-small'))"
```

在 `main.py` 中导入 `from pathlib import Path`，把正在使用的 `WhisperModel(...)` 初始化改成下面的形式。这样从任意目录启动都会读取脚本旁的模型。

```python
model = WhisperModel(
    str(Path(__file__).resolve().parent / "models" / "faster-whisper-small"),
    device="cpu",
    compute_type="int8",
    local_files_only=True,
)
```

如果确实要重跑原始批量脚本，先进入 `archive/ASR_learning/models/`，再执行
`uv run --no-project --python 3.11 --with 'huggingface-hub==0.36.0' python downloadmodels.py`。
原脚本使用旧版 Hub 参数和历史仓库名，远端若有变化，可改用上面的 `download_model`，分别指定模型名和目标目录。
模型文件不入库。历史环境还下载过 [Silero VAD](https://github.com/snakers4/silero-vad/tree/980b17e9d56463e51393a8d92ded473f1b17896a)，该练习没有调用它。

### 常见问题

- 没有输入设备或权限被拒绝时，先用 `python -m sounddevice` 在同一环境列出设备，再检查操作系统的麦克风权限。Linux 如缺 PortAudio，先安装系统提供的 PortAudio 运行库。
- 若一直停在开始说话提示之前，先检查模型是否已下载及网络连接。离线时用显式目录加载。
- 停顿处丢字与固定分段有关。需要连续采集时，应把录音和识别拆到不同线程并用队列传递音频。

## 8. 归档时的本地验证

- Python 3.11 下完整测试有 227 项通过，2 项需要联网的 Whisper 集成测试跳过，1 项 MCRA 短静音问题为预期失败（I-20）。
- 四份 Notebook 均通过静态编译检查。没有在本轮归档时重新下载训练集或启动云端训练。
- 两秒合成信号分别通过 Wiener 和 Nano，输出均为 16 kHz、32000 点，所有数值有限。本地旧冒烟回传包的 366 个文件通过清单校验。
- ASR_learning 保留原文件内容，核对源码并做语法检查。归档期间未启用麦克风，也未下载新的识别模型。
