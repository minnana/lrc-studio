"""ASR/歌词打轴 Provider。云端密钥只从环境变量读取。"""

from __future__ import annotations

import json
import base64
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlencode

import requests


class ProviderError(RuntimeError):
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


class FasterWhisperProvider:
    name = "local-faster-whisper"
    _model_cache: dict[tuple[str, str, str], Any] = {}

    def transcribe(self, audio_path: Path, language: str = "zh", prompt: str = "", model: str = "") -> dict[str, Any]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ProviderError("本地模式需要 faster-whisper。请先执行 pip install -r requirements-local.txt。") from exc

        # 默认用国内镜像下载模型（海外用户可用 HF_ENDPOINT 环境变量覆盖）
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        model_name = model or _env("WHISPER_MODEL", "small")
        device = _env("WHISPER_DEVICE", "auto")
        compute_type = _env("WHISPER_COMPUTE_TYPE", "auto")
        device = _env("WHISPER_DEVICE", "auto")
        compute_type = _env("WHISPER_COMPUTE_TYPE", "auto")
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        cache_key = (model_name, device, compute_type)
        if cache_key not in self._model_cache:
            self._model_cache[cache_key] = WhisperModel(model_name, device=device, compute_type=compute_type)
        model = self._model_cache[cache_key]

        # 歌词作为初始提示，引导 Whisper 倾向输出正确歌词；提示过长会被截断到 200 字
        initial_prompt = prompt.strip()[:200] if prompt and prompt.strip() else None
        segments, _ = model.transcribe(
            str(audio_path),
            language=None if language == "auto" else language,
            initial_prompt=initial_prompt,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        output: list[dict[str, Any]] = []
        for segment in segments:
            words = []
            for word in segment.words or []:
                words.append({
                    "text": word.word,
                    "start": word.start,
                    "end": word.end,
                    "confidence": getattr(word, "probability", None),
                })
            output.append({"text": segment.text, "start": segment.start, "end": segment.end, "words": words})
        return {"segments": output, "provider": self.name}


def _content_tokens(text: str) -> list[str]:
    """按 Qwen 强制对齐的粒度切分文本：连续英文/数字算一个 token，汉字逐字，跳过标点和空白。

    Qwen 对齐结果里英文词（如 Latte）是一个整体 token，若按单字符切分会错位。
    """
    import re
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


class OpenAICompatibleProvider:
    """调用兼容 OpenAI 音频转写接口的服务，例如部分云端 ASR 网关。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.name = f"openai-compatible:{model}"

    def transcribe(self, audio_path: Path, language: str = "zh") -> dict[str, Any]:
        if not self.base_url or not self.api_key:
            raise ProviderError("兼容 OpenAI 的 ASR 需要配置 API 地址、API Key 和模型。")
        url = self.base_url if self.base_url.endswith("/audio/transcriptions") else f"{self.base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = {
            "model": self.model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": "word",
        }
        if language and language != "auto":
            data["language"] = language
        with audio_path.open("rb") as audio_file:
            response = requests.post(url, headers=headers, data=data, files={"file": (audio_path.name, audio_file)}, timeout=600)
        response.raise_for_status()
        payload = response.json()
        segments = []
        for segment in payload.get("segments", []):
            words = segment.get("words") or []
            segments.append({
                "text": segment.get("text", ""),
                "start": segment.get("start", 0),
                "end": segment.get("end", 0),
                "words": [
                    {"text": word.get("word", word.get("text", "")), "start": word.get("start", 0), "end": word.get("end", 0), "confidence": word.get("confidence")}
                    for word in words
                ],
            })
        if not segments and payload.get("text"):
            segments = [{"text": payload["text"], "start": 0, "end": payload.get("duration", 1), "words": []}]
        return {"segments": segments, "provider": self.name}


class TencentHyProvider:
    """腾讯 TokenHub 混元 ASR。接口接收本地文件的 base64，返回分句时间戳。"""

    name = "tencent-hy-asr"
    default_url = "https://tokenhub.tencentmaas.com/v1/wand/asrproxy/sync_transcribe"

    def __init__(self, api_url: str = "", api_key: str = "", model: str = "hy-asr-3.0-preview"):
        self.api_url = api_url or self.default_url
        self.api_key = api_key
        self.model = model or "hy-asr-3.0-preview"

    def transcribe(self, audio_path: Path, language: str = "zh") -> dict[str, Any]:
        if not self.api_key:
            raise ProviderError("腾讯混元 ASR 需要配置 TokenHub API Key。")
        encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        payload = {"model": self.model, "data": encoded, "source": language if language != "auto" else "zh", "voice_encode_format": audio_path.suffix.lstrip(".") or "mp3"}
        response = requests.post(self.api_url, headers={"Authorization": f"Bearer {self.api_key}"}, json=payload, timeout=600)
        if response.status_code >= 400:
            raise ProviderError(self._error_message(response))
        body = response.json()
        if body.get("status") and body["status"] != "completed":
            raise ProviderError(f"腾讯混元 ASR 未完成：{body.get('status')} {body.get('error', '')}")
        output = body.get("output", body.get("Output", {}))
        segments = []
        for item in output.get("sentences", output.get("Sentence", [])):
            segments.append({"text": item.get("text", item.get("Text", "")), "start_ms": item.get("begin_ms", item.get("Start", 0)), "end_ms": item.get("end_ms", item.get("End", 0)), "words": []})
        if not segments and output.get("text"):
            segments = [{"text": output["text"], "start_ms": 0, "end_ms": output.get("duration_ms", 1000), "words": []}]
        return {"segments": segments, "provider": self.name, "warnings": ["腾讯混元同步接口当前按分句返回时间，字符时间由分句区间估算。"]}

    @staticmethod
    def _error_message(response: requests.Response) -> str:
        """把 TokenHub 的错误响应转成可读中文，尤其是 402 后付费未开通的场景。"""
        detail = ""
        try:
            body = response.json()
            error = body.get("error", {})
            detail = str(error.get("message_zh") or error.get("message") or body).strip()
        except ValueError:
            detail = response.text.strip()
        if response.status_code == 402:
            return f"腾讯混元 ASR 无可用额度或未开启后付费：{detail} 请到腾讯云 TokenHub 控制台「在线推理服务」开启后付费（https://console.cloud.tencent.com/tokenhub/inference）。"
        if response.status_code in {401, 403}:
            return f"腾讯混元 ASR 鉴权失败（HTTP {response.status_code}）：{detail} 请检查 TokenHub API Key 是否有效。"
        return f"腾讯混元 ASR 请求失败（HTTP {response.status_code}）：{detail}"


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


class AIVerifier:
    """用文本模型做歌词整理与纠错：分句、修正错别字、保留重复段落。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _chat(self, prompt: str, max_tokens: int = 4096) -> str:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        messages = [{"role": "user", "content": prompt}]
        last_error: requests.RequestException | None = None
        # 混元 hy4/hy3 默认开启思考模式，会把思考过程占满输出、导致最终答案为空。
        # 优先显式关闭思考；若模型不认识 thinking 参数则自动降级重试一次。
        for thinking in ({"type": "disabled"}, None):
            payload: dict[str, Any] = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, "messages": messages}
            if thinking is not None:
                payload["thinking"] = thinking
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=300)
                if response.status_code == 400 and thinking is not None and "thinking" in (response.text or ""):
                    continue
                response.raise_for_status()
                message = response.json()["choices"][0].get("message", {})
                # 只取最终答案，绝不回退到 reasoning_content（那是思考过程，不是结果）
                return (message.get("content") or "").strip()
            except requests.RequestException as exc:
                last_error = exc
                if thinking is not None:
                    continue
        raise ProviderError(f"AI 调用失败：{last_error}")

    def refine_to_lyrics(self, primary: dict[str, Any], language: str) -> str | None:
        """把 ASR 识别文本整理成一句一句的歌词，保留重复段落。

        返回整理后的歌词文本（一行一句），供程序对齐回识别时间轴；失败返回 None。
        """
        if not self.enabled():
            return None
        segments_text = [str(s.get("text", "")).strip() for s in primary.get("segments", [])]
        segments_text = [text for text in segments_text if text]
        if not segments_text:
            return None
        full_text = "\n".join(segments_text)
        prompt = (
            "你是歌词整理助手。下面是一段歌曲的语音识别结果，识别可能把多句歌词并成了一句，也可能有错别字、漏字。\n"
            "请把它整理成规范歌词：像普通歌词一样一句一行、自然断句；同时修正明显的错别字和同音字。\n"
            "【必须严格遵守】\n"
            "1. 完整保留所有内容、一字不少：重复的段落（比如副歌会重复多遍）必须全部保留，绝不能合并、删除、省略或跳过任何句子。\n"
            "2. 不改变句子的先后顺序，不凭空添加原文里没有的内容。\n"
            "3. 每行只放一句歌词；直接输出歌词文本本身，不要输出任何思考过程、开场白、解释、分析，也不要编号、不要 markdown 代码块。\n\n"
            f"语言：{language}。识别结果如下：\n{full_text}"
        )
        content = self._chat(prompt)
        return content or None

    def verify(self, primary: dict[str, Any], alternate: dict[str, Any] | None, language: str) -> dict[str, Any]:
        if not self.enabled():
            return primary
        primary_text = [{"start": s.get("start", s.get("start_ms", 0)), "end": s.get("end", s.get("end_ms", 0)), "text": s.get("text", "")} for s in primary.get("segments", [])]
        alternate_text = [{"start": s.get("start", s.get("start_ms", 0)), "end": s.get("end", s.get("end_ms", 0)), "text": s.get("text", "")} for s in (alternate or {}).get("segments", [])]
        prompt = (
            "你是歌词转写复核器。请比较两个 ASR 候选，修正明显的错别字、同音字和漏字。"
            "不要凭空创作，不要合并或拆分时间段，不要修改 start/end。"
            "必须只返回 JSON，格式为 {\"segments\":[{\"index\":0,\"text\":\"...\"}]}。"
            f"语言是 {language}。候选 A：{json.dumps(primary_text, ensure_ascii=False)}。"
            f"候选 B：{json.dumps(alternate_text, ensure_ascii=False)}。"
        )
        content = self._chat(prompt, max_tokens=2048)
        corrected = self._extract_json(content)
        if corrected is None:
            raise ProviderError("AI 复核没有返回可解析的 JSON，本次跳过文本纠错，时间轴仍可用。")
        for item in corrected.get("segments", []):
            index = int(item.get("index", -1))
            if 0 <= index < len(primary.get("segments", [])) and item.get("text"):
                primary["segments"][index]["text"] = str(item["text"])
        primary.setdefault("warnings", []).append("AI 已比较主识别和人声分离识别结果，并修正文本候选。时间点沿用 ASR 结果。")
        return primary

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any] | None:
        """从模型输出里稳健地取出 JSON 对象，兼容代码块围栏和前后多余文字。"""
        text = content.strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except (ValueError, TypeError):
                pass
        return None


class VolcengineAtaProvider:
    """火山引擎 ATA 自动字幕打轴：按上传的歌词（audio_text）给音频配时间轴，不识别内容。"""

    name = "volcengine-ata"
    submit_url = "https://openspeech.bytedance.com/api/v1/vc/ata/submit"
    query_url = "https://openspeech.bytedance.com/api/v1/vc/ata/query"

    def __init__(self, appid: str = "", token: str = "", resource_id: str = ""):
        self.appid = appid or _env("VOLCENGINE_APPID")
        self.token = token or _env("VOLCENGINE_TOKEN") or _env("VOLCENGINE_AUTHORIZATION")
        self.resource_id = resource_id or _env("VOLCENGINE_RESOURCE_ID")

    def transcribe_and_align(self, audio_path: Path, lyrics: str, caption_type: str = "singing") -> dict[str, Any]:
        if not self.appid:
            raise ProviderError("火山引擎打轴需要配置 AppID。")
        if not self.token:
            raise ProviderError("火山引擎打轴需要配置 Access Token。")
        if not lyrics.strip():
            raise ProviderError("火山引擎唱歌打轴必须提供歌词文本。")

        # 鉴权格式：Authorization: Bearer; {token}（注意分号）
        headers = {"Authorization": f"Bearer; {self.token}"}
        params = {
            "appid": self.appid,
            "caption_type": caption_type,
            "cluster": "ata_cluster",
            "caption_category": "2",
        }
        with audio_path.open("rb") as audio_file:
            response = requests.post(
                f"{self.submit_url}?{urlencode(params)}",
                headers=headers,
                files={"data": (audio_path.name, audio_file, "application/octet-stream")},
                data={"audio-text": lyrics},
                timeout=120,
            )
        response.raise_for_status()
        submitted = response.json()
        if str(submitted.get("code")) != "0" or not submitted.get("id"):
            raise ProviderError(f"火山引擎提交失败：{submitted.get('message', submitted)}")

        query_params = {"appid": self.appid, "id": submitted["id"], "blocking": "1"}
        result_response = requests.get(f"{self.query_url}?{urlencode(query_params)}", headers=headers, timeout=300)
        result_response.raise_for_status()
        result = result_response.json()
        if str(result.get("code")) != "0":
            raise ProviderError(f"火山引擎查询失败：{result.get('message', result)}")
        utterances = []
        for utterance in result.get("utterances", []):
            words = []
            for word in utterance.get("words", []):
                words.append({
                    "text": word.get("text", word.get("word", "")),
                    "start_ms": word.get("start_time", word.get("startTime", 0)),
                    "end_ms": word.get("end_time", word.get("endTime", 0)),
                    "confidence": word.get("confidence"),
                })
            utterances.append({
                "text": utterance.get("text", ""),
                "start_ms": utterance.get("start_time", 0),
                "end_ms": utterance.get("end_time", 0),
                "words": words,
            })
        return {"segments": utterances, "provider": self.name}


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False

