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

from lrc_engine import export_enhanced_lrc, export_json, export_standard_lrc, segments_to_lines
from providers import ProviderError, QwenForcedAlignerProvider, VocalSeparator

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

app = FastAPI(title="LRC Studio", version="0.3.0")
SETTINGS_FILE = DATA_DIR / "settings.json"
DEFAULT_SETTINGS = {
    "volcengine_appid": "",
    "volcengine_authorization": "",
    "volcengine_resource_id": "",
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            settings.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    for key, env_name in (("volcengine_appid", "VOLCENGINE_APPID"), ("volcengine_authorization", "VOLCENGINE_AUTHORIZATION"), ("volcengine_resource_id", "VOLCENGINE_RESOURCE_ID")):
        settings[key] = settings.get(key) or os.getenv(env_name, "")
    return settings


def save_settings(values: dict) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    settings.update({key: values[key] for key in DEFAULT_SETTINGS if key in values})
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    return settings


def public_settings(settings: dict) -> dict:
    result = dict(settings)
    if result.get("volcengine_authorization"):
        result["volcengine_authorization"] = "******"
    return result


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
    if payload.get("volcengine_authorization") == "******":
        payload["volcengine_authorization"] = current.get("volcengine_authorization", "")
    return public_settings(save_settings(payload))


@app.post("/api/generate")
async def generate(
    audio: UploadFile = File(...),
    lyrics: str = Form(""),
) -> JSONResponse:
    extension = Path(audio.filename or "audio.bin").suffix.lower() or ".bin"
    if extension not in {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".mp4", ".mov"}:
        raise HTTPException(status_code=400, detail="不支持的音频格式。请上传 mp3、wav、flac、m4a、ogg 或 aac。")
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="请先上传歌词：歌词打轴需要歌词文本。")
    job_dir = RUNTIME / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=True)
    audio_path = job_dir / f"input{extension}"
    try:
        with audio_path.open("wb") as output:
            shutil.copyfileobj(audio.file, output)

        warnings: list[str] = []
        # 先做人声分离（去掉伴奏，Qwen 对齐更准确）；分离失败则直接对齐原音频
        align_audio = audio_path
        try:
            align_audio = VocalSeparator().separate(audio_path, job_dir / "vocals.wav")
            warnings.append("已先做人声分离，再对纯人声对齐（去掉伴奏干扰，更准确）。")
        except ProviderError as exc:
            warnings.append(f"人声分离未执行，直接对齐原音频：{exc}")

        aligner = QwenForcedAlignerProvider()
        # Qwen3-ForcedAligner 按已知歌词做强制对齐，逐字定位时间，不识别内容
        raw = aligner.align(align_audio, lyrics)
        lines = segments_to_lines(raw["segments"])
        warnings.append("已用 Qwen3-ForcedAligner 按上传歌词逐字对齐时间，未识别歌词内容。")
        if not lines:
            raise ProviderError("没有得到可导出的时间轴，请检查音频和歌词是否匹配。")
        standard = export_standard_lrc(lines)
        enhanced = export_enhanced_lrc(lines)
        structured = export_json(lines, provider=raw.get("provider", "qwen-forced-aligner"), warnings=warnings)
        return JSONResponse({
            "filename": Path(audio.filename or "audio").stem,
            "provider": raw.get("provider", "qwen-forced-aligner"),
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
