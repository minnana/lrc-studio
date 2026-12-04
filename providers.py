"""歌词打轴 Provider：Demucs 人声分离 + 本地 Whisper 识别人声时间轴，再对齐歌词。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class ProviderError(RuntimeError):
    pass


class FasterWhisperProvider:
    """本地 Whisper 识别：拿句级时间戳，供歌词对齐使用（文本以用户歌词为准，不直接用识别文本）。"""

    name = "local-faster-whisper"
    _model = None
    _lock = threading.Lock()

    def transcribe(self, audio_path: Path, language: str = "zh", vad_filter: bool = True) -> dict[str, Any]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ProviderError(f"本地识别需要 faster-whisper（{exc}）。") from exc

        with FasterWhisperProvider._lock:
            if FasterWhisperProvider._model is None:
                FasterWhisperProvider._model = WhisperModel("small", device="cpu", compute_type="int8")
        model = FasterWhisperProvider._model

        # vad_filter 由调用方决定：
        # - 人声分离后的纯人声：开启 VAD 能跳过前奏静音段（否则静音段被识别，前几句挤在一起）
        # - 原始带伴奏音频：关闭 VAD，否则前奏后第一句较弱人声会被误滤掉
        segments, _ = model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=vad_filter,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        output: list[dict[str, Any]] = []
        for segment in segments:
            output.append({"text": segment.text, "start": segment.start, "end": segment.end})
        return {"segments": output, "provider": self.name}


class VocalSeparator:
    """Demucs 人声分离（Python API，绕过 ffmpeg）。去掉伴奏后 Whisper 识别人声时间轴更准确。"""

    _model = None
    _lock = threading.Lock()

    def separate(self, audio_path: Path, output_path: Path) -> Path:
        try:
            import numpy as np
            import soundfile as sf
            import torch
            from scipy.signal import resample_poly
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
        except ImportError as exc:
            raise ProviderError(f"人声分离需要 demucs/scipy/soundfile（{exc}）。") from exc

        with VocalSeparator._lock:
            if VocalSeparator._model is None:
                VocalSeparator._model = get_model("htdemucs")
                VocalSeparator._model.cpu()
                VocalSeparator._model.eval()
        model = VocalSeparator._model

        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(wav.T).float()
        if sr != model.samplerate:
            wav = torch.from_numpy(resample_poly(wav.numpy(), model.samplerate, sr, axis=1).astype(np.float32))
        if wav.shape[0] == 1:
            wav = wav.repeat(model.audio_channels, 1)
        elif wav.shape[0] > model.audio_channels:
            wav = wav[: model.audio_channels]

        ref = wav.mean(0)
        wav = (wav - ref.mean()) / ref.std()
        sources = apply_model(model, wav[None], device="cpu", progress=False)[0]
        sources = sources * ref.std() + ref.mean()
        vocals = sources[model.sources.index("vocals")]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), vocals.cpu().numpy().T, model.samplerate)
        return output_path
