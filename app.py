from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from lrc_engine import export_enhanced_lrc, export_json, export_standard_lrc, normalize_provider_result
from providers import AIVerifier, FasterWhisperProvider, OpenAICompatibleProvider, ProviderError, TencentHyProvider, VocalSeparator, VolcengineAtaProvider

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(path: Path) -> None:
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


# 只读资源目录（static 等，打包后位于 PyInstaller 解压目录 _MEIPASS）
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
# 用户数据目录（settings.json、runtime，打包后为 exe 同目录，开发时为项目目录）
if _is_frozen():
    DATA_DIR = Path(sys.executable).resolve().parent
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        _probe = DATA_DIR / ".write_probe"
        _probe.write_text("", encoding="utf-8")
        _probe.unlink(missing_ok=True)
    except OSError:
        DATA_DIR = Path(tempfile.gettempdir()) / "LRCStudio"
        DATA_DIR.mkdir(parents=True, exist_ok=True)
else:
    DATA_DIR = Path(__file__).resolve().parent

RUNTIME = DATA_DIR / "runtime"
RUNTIME.mkdir(exist_ok=True)
load_dotenv(DATA_DIR / ".env")

app = FastAPI(title="LRC Studio", version="0.2.0")
SETTINGS_FILE = DATA_DIR / "settings.json"
DEFAULT_SETTINGS = {
    "asr_provider": "auto",
    "asr_base_url": "",
    "asr_api_key": "",
    "asr_model": "whisper-1",
    "tencent_api_url": "https://tokenhub.tencentmaas.com/v1/wand/asrproxy/sync_transcribe",
    "tencent_api_key": "",
    "tencent_model": "hy-asr-3.0-preview",
    "volcengine_appid": "",
    "volcengine_authorization": "",
    "volcengine_resource_id": "",
    "verify_enabled": True,
    "verify_base_url": "https://tokenhub.tencentmaas.com/v1",
    "verify_api_key": "",
    "verify_model": "hy4",
    "use_vocal_separation": True,
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            settings.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    for key, env_name in (("asr_base_url", "ASR_BASE_URL"), ("asr_api_key", "ASR_API_KEY"), ("asr_model", "ASR_MODEL"), ("tencent_api_url", "TENCENT_API_URL"), ("tencent_api_key", "TENCENT_API_KEY"), ("tencent_model", "TENCENT_MODEL"), ("verify_base_url", "VERIFY_BASE_URL"), ("verify_api_key", "VERIFY_API_KEY"), ("verify_model", "VERIFY_MODEL")):
        settings[key] = settings.get(key) or os.getenv(env_name, "")
    return settings


def save_settings(values: dict) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    settings.update({key: values[key] for key in DEFAULT_SETTINGS if key in values})
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    return settings


def public_settings(settings: dict) -> dict:
    result = dict(settings)
    for key in ("asr_api_key", "tencent_api_key", "verify_api_key", "volcengine_authorization"):
        result[key] = "******" if result.get(key) else ""
    return result


def build_asr_provider(provider: str, settings: dict):
    if provider == "local":
        return FasterWhisperProvider()
    if provider == "openai":
        return OpenAICompatibleProvider(settings["asr_base_url"], settings["asr_api_key"], settings["asr_model"])
    if provider == "tencent":
        return TencentHyProvider(settings["tencent_api_url"], settings["tencent_api_key"], settings["tencent_model"])
    if provider == "volcengine":
        return VolcengineAtaProvider(settings["volcengine_appid"], settings["volcengine_authorization"], settings["volcengine_resource_id"])
    raise ProviderError(f"未知 ASR Provider：{provider}")


def resolve_verify(settings: dict) -> tuple[str, str, str]:
    """解析 AI 复核配置。未单独填 verify_api_key 时，自动复用腾讯 TokenHub 的 Key 做文本纠错。"""
    base_url = settings.get("verify_base_url") or DEFAULT_SETTINGS["verify_base_url"]
    model = settings.get("verify_model") or DEFAULT_SETTINGS["verify_model"]
    api_key = settings.get("verify_api_key") or settings.get("tencent_api_key") or ""
    return base_url, api_key, model


def result_quality(raw: dict) -> tuple[int, float | None]:
    segments = raw.get("segments", [])
    character_count = sum(len(str(item.get("text", "")).strip()) for item in segments)
    confidence_values = [float(word["confidence"]) for item in segments for word in item.get("words", []) if word.get("confidence") is not None]
    average = sum(confidence_values) / len(confidence_values) if confidence_values else None
    return character_count, average


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.get("/api/settings")
def get_settings() -> dict:
    return public_settings(load_settings())


@app.post("/api/settings")
async def update_settings(payload: dict) -> dict:
    current = load_settings()
    for key in ("asr_api_key", "tencent_api_key", "verify_api_key", "volcengine_authorization"):
        if payload.get(key) == "******":
            payload[key] = current.get(key, "")
    return public_settings(save_settings(payload))


@app.post("/api/generate")
async def generate(
    audio: UploadFile = File(...),
    lyrics: str = Form(""),
    provider: str = Form("auto"),
    language: str = Form("zh"),
    use_vocal_separation: str = Form("1"),
) -> JSONResponse:
    extension = Path(audio.filename or "audio.bin").suffix.lower() or ".bin"
    if extension not in {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".mp4", ".mov"}:
        raise HTTPException(status_code=400, detail="不支持的音频格式。请上传 mp3、wav、flac、m4a、ogg 或 aac。")
    job_dir = RUNTIME / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=True)
    audio_path = job_dir / f"input{extension}"
    try:
        with audio_path.open("wb") as output:
            shutil.copyfileobj(audio.file, output)

        settings = load_settings()
        selected_provider = settings["asr_provider"] if provider == "auto" else provider
        if selected_provider == "auto":
            selected_provider = "tencent" if settings.get("tencent_api_key") else "local"
        asr = build_asr_provider(selected_provider, settings)

        pipeline_warnings: list[str] = []
        has_lyrics = bool(lyrics.strip())

        if selected_provider == "volcengine":
            # 火山 ATA 唱歌打轴：必须有歌词，直接按歌词对齐时间，完全不识别内容
            if not has_lyrics:
                raise ProviderError("火山引擎唱歌打轴模式需要先上传歌词。")
            raw = asr.transcribe_and_align(audio_path, lyrics)
            final_lyrics = lyrics
            pipeline_warnings.append("已用火山引擎按上传歌词对齐时间，未识别歌词内容。")
        elif has_lyrics:
            # 歌词打轴模式：用 ASR 识别拿到时间轴，再把上传的歌词对齐上去；不识别内容、不做 AI 整理
            raw = asr.transcribe(audio_path, language=language)
            final_lyrics = lyrics
            pipeline_warnings.append("已按上传歌词匹配时间轴，未识别歌词内容。")
        else:
            # 自动识别模式：无歌词，ASR 识别 + 人声分离复核 + AI 整理
            raw = asr.transcribe(audio_path, language=language)

            char_count, average_confidence = result_quality(raw)
            alternate = None
            want_separation = (use_vocal_separation == "1" or settings.get("use_vocal_separation"))
            # 触发人声分离复核：识别文本过短；置信度偏低；或无置信度数据（混元按分句返回，无法判断质量，默认复核）
            should_retry = char_count < 3 or average_confidence is None or (average_confidence < 0.35)
            if should_retry and want_separation:
                try:
                    vocal_path = VocalSeparator().separate(audio_path, job_dir / "separated")
                    alternate = asr.transcribe(vocal_path, language=language)
                    alternate_count, _ = result_quality(alternate)
                    if alternate_count > char_count:
                        raw, alternate = alternate, raw
                        pipeline_warnings.append("已进行人声分离复核，并采用更完整的第二次识别结果。")
                    else:
                        pipeline_warnings.append("已进行人声分离复核，第二次识别未得到更长文本，沿用首次结果。")
                except ProviderError as exc:
                    pipeline_warnings.append(f"人声分离复核未执行：{exc}")

            verify_base, verify_key, verify_model = resolve_verify(settings)
            verifier = AIVerifier(verify_base, verify_key, verify_model)
            refined_lyrics = ""
            if settings.get("verify_enabled") and verifier.enabled():
                try:
                    refined_lyrics = verifier.refine_to_lyrics(raw, language) or ""
                    if refined_lyrics.strip():
                        pipeline_warnings.append("已用 AI 把识别结果整理成逐句歌词并修正错别字，重复段落已完整保留。")
                    else:
                        pipeline_warnings.append("AI 未返回有效的整理结果，使用 ASR 原始分句。")
                except ProviderError as exc:
                    pipeline_warnings.append(f"AI 文本整理未生效，继续使用 ASR 原始结果：{exc}")
            elif settings.get("verify_enabled"):
                pipeline_warnings.append("未配置 AI 复核接口，当前仅使用 ASR 原始结果。")
            final_lyrics = refined_lyrics.strip()

        lines, warnings = normalize_provider_result(raw, lyrics=final_lyrics, provider=raw.get("provider", provider))
        warnings.extend(item for item in pipeline_warnings if item not in warnings)
        if not lines:
            raise ProviderError("没有得到可导出的时间轴。请检查音频是否含有人声，或检查 ASR 配置。")
        standard = export_standard_lrc(lines)
        enhanced = export_enhanced_lrc(lines)
        structured = export_json(lines, provider=raw.get("provider", provider), warnings=warnings)
        return JSONResponse({
            "filename": Path(audio.filename or "audio").stem,
            "provider": raw.get("provider", provider),
            "standard_lrc": standard,
            "enhanced_lrc": enhanced,
            "json": structured,
            "warnings": warnings,
            "line_count": len(lines),
            "token_count": sum(len(line.tokens) for line in lines),
        })
    except ProviderError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
