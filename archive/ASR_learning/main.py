import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import ctranslate2
print(ctranslate2.__version__)

#model = WhisperModel("models/faster-whisper-small", local_files_only=True)

#print("模型加载成功")

from faster_whisper import WhisperModel

model = WhisperModel(
    "small",   # 🔥 直接用名字
    device="cpu",
    compute_type="int8"
)

# ===== 参数 =====
samplerate = 16000  # Whisper必须16k
duration = 3        # 每次录音5秒

print("🎤 开始说话...")

while True:
    # 录音
    audio = sd.rec(int(duration * samplerate),
                   samplerate=samplerate,
                   channels=1,
                   dtype="float32")
    sd.wait()

    audio = np.squeeze(audio)

    print("🧠 识别中...")

    segments, info = model.transcribe(
        audio,
        beam_size=5
    )

    text = ""
    for segment in segments:
        text += segment.text

    print("📝 识别结果:", text)