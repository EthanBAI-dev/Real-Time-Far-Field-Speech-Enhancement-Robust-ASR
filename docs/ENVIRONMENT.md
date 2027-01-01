# 运行环境

归档保留影响实验解释的配置。数据、音频和权重需自行准备。

| 环节 | 条件 |
|---|---|
| 本地代码 | Python 3.11，依赖固定在 `uv.lock` |
| 历史前端计时 | Intel Core i7-14700，单线程 CPU，16 kHz 单声道 |
| 声学处理 | FFT 512 点，帧移 256 点 |
| 训练 | 在 Colab 上训练 CRN，按批次在线混音 |
| 中文识别 | faster-whisper small，中文归一化后逐句计算 CER |
| 纯结果复核 | Python 3.11 与 NumPy，无需权重、麦克风或语料 |

## 切换环境

在仓库根目录运行 `uv sync --locked --extra dev`。DSP 处理可以使用自己的 WAV 文件。将外部导出的 ONNX 放入根目录 `models/` 可用于本地推理。训练断点需单独保存。

路径由 [paths.py](../src/rtse/paths.py) 管理，应用可通过 `RTSE_DATA_DIR`、`RTSE_MODELS_DIR` 和 `RTSE_RESULTS_DIR` 指定目录。命令行参数如 `--models` 可单独指定模型位置。

完整命令、Colab 流程和旧版实验说明见 [恢复指南](SETUP_NEW_MACHINE.md)。
