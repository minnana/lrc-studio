"""歌词打轴 Provider：Demucs 人声分离 + Qwen3-ForcedAligner 强制对齐。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


class ProviderError(RuntimeError):
    pass


def _content_tokens(text: str) -> list[str]:
    """按 Qwen 强制对齐的粒度切分文本：连续英文/数字算一个 token，汉字逐字，跳过标点和空白。

    Qwen 对齐结果里英文词（如 Latte）是一个整体 token，若按单字符切分会错位。
    """
    return re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text)


class QwenForcedAlignerProvider:
    """阿里云通义千问 Qwen3-ForcedAligner：按已知歌词做强制对齐，逐字定位时间，不识别内容。"""

    name = "qwen-forced-aligner"
    _model = None

    def align(self, audio_path: Path, lyrics: str, language: str = "Chinese") -> dict[str, Any]:
        try:
            import torch
            from qwen_asr import Qwen3ForcedAligner
        except ImportError as exc:
            raise ProviderError(f"强制对齐需要 qwen-asr（导入失败：{exc}）。请先执行 pip install qwen-asr。") from exc

        # Qwen3-ForcedAligner 是较新模型，国内镜像可能未同步，显式用官方 HuggingFace
        os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT_OVERRIDE") or "https://huggingface.co"

        if QwenForcedAlignerProvider._model is None:
            QwenForcedAlignerProvider._model = Qwen3ForcedAligner.from_pretrained(
                "Qwen/Qwen3-ForcedAligner-0.6B",
                dtype=torch.float32,
                device_map="cpu",
            )
        model = QwenForcedAlignerProvider._model

        results = model.align(audio=str(audio_path), text=lyrics, language=language)
        # 收集字符级 token（强制对齐已逐字定位，标点自动跳过）
        chars: list[dict[str, Any]] = []
        for sample in results:
            for item in sample:
                chars.append({"text": item.text, "start": item.start_time, "end": item.end_time})

        # 按歌词行聚合字符 token
        segments: list[dict[str, Any]] = []
        cursor = 0
        for line in lyrics.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            content = _content_tokens(stripped)
            if not content:
                continue
            line_chars = chars[cursor : cursor + len(content)]
            cursor += len(content)
            if line_chars:
                segments.append({
                    "text": stripped,
                    "start": line_chars[0]["start"],
                    "end": line_chars[-1]["end"],
                    "words": [{"text": c["text"], "start": c["start"], "end": c["end"]} for c in line_chars],
                })
        return {"segments": segments, "provider": self.name}


class VocalSeparator:
    """Demucs 人声分离（Python API，绕过 ffmpeg）。去掉伴奏后 Qwen 对齐更准确。"""

    _model = None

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
