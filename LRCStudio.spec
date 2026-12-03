# -*- mode: python ; coding: utf-8 -*-
# LRC Studio 打包配置：python -m PyInstaller LRCStudio.spec
# 产出单文件 exe（无控制台窗口），双击即启动服务并打开浏览器。

from PyInstaller.utils.hooks import collect_data_files, collect_all

# 收集 faster-whisper 的数据文件（VAD 模型 silero_vad_v6.onnx 等）
datas = [("static", "static")] + collect_data_files("faster_whisper")
binaries = []

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    # 常见条件导入/懒加载的基础库，PyInstaller 可能漏收集
    "six", "packaging", "yaml", "jinja2", "markupsafe", "tqdm", "regex",
]

# qwen_asr 是较新的库，PyInstaller 没有自动 hook，需强制收集其子模块、数据文件与依赖
# transformers 的 AutoProcessor/AutoConfig/AutoModel 是懒加载，demucs 是延迟导入，也需强制收集
for _pkg in ("qwen_asr", "qwen_omni_utils", "nagisa", "transformers", "demucs"):
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h

a = Analysis(
    ["launcher.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "pytest",
        "tkinter.test",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="LRCStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
