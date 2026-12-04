from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from lrc_engine import align_lyrics_to_tokens, export_enhanced_lrc, export_json, export_standard_lrc, segments_to_tokens
from providers import FasterWhisperProvider, ProviderError, VocalSeparator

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
# 用户数据目录（runtime，打包后为 exe 同目录，开发时为项目目录）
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

# 前端语言选项 -> Whisper 语言代码（Whisper 无独立粤语代码，粤语/普通话都归 zh）
WHISPER_LANG = {
    "Chinese": "zh",
    "Cantonese": "zh",
    "English": "en",
    "Japanese": "ja",
    "Korean": "ko",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Italian": "it",
    "Portuguese": "pt",
    "Russian": "ru",
}

app = FastAPI(title="LRC Studio", version="0.3.0")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.post("/api/generate")
async def generate(
    audio: UploadFile = File(...),
    lyrics: str = Form(""),
    language: str = Form("Chinese"),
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
        # 先做人声分离（去掉伴奏，Whisper 识别时间轴更准确）；分离失败则直接用原音频
        align_audio = audio_path
        vocal_separated = False
        try:
            align_audio = VocalSeparator().separate(audio_path, job_dir / "vocals.wav")
            vocal_separated = True
            warnings.append("已先做人声分离，再识别人声时间轴（去掉伴奏干扰，更准确）。")
        except ProviderError as exc:
            warnings.append(f"人声分离未执行，直接识别原音频：{exc}")

        # Whisper 识别人声，拿句级/词级时间戳（文本以用户歌词为准，不直接用识别文本）
        # 分离后（纯人声）用 VAD 跳过前奏静音；原音频（有伴奏）关 VAD 以免滤掉第一句人声
        whisper = FasterWhisperProvider()
        whisper_lang = WHISPER_LANG.get(language, "zh")
        raw = whisper.transcribe(align_audio, language=whisper_lang, vad_filter=vocal_separated)

        # 把识别结果的句级时间区间展开成字符级 token，再按 SequenceMatcher 把用户歌词对齐上去
        tokens = segments_to_tokens(raw["segments"])
        lines = align_lyrics_to_tokens(lyrics, tokens)
        warnings.append(f"已用 Whisper 识别人声时间轴，并把歌词对齐上去（语言：{language}）。")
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
