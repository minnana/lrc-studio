# -*- mode: python ; coding: utf-8 -*-
# LRC Studio 打包配置：python -m PyInstaller LRCStudio.spec
# 产出单文件 exe（无控制台窗口），双击即启动服务并打开浏览器。

from PyInstaller.utils.hooks import collect_data_files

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
]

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
        # 人声分离的重量级依赖（本方案不用人声分离，无需打进 exe）
        "torch", "torchvision", "torchaudio", "torchgen",
        "demucs", "dora_search", "librosa", "soundfile", "numba", "llvmlite",
        "scipy", "sympy", "mpmath", "networkx",
        "julius", "lameenc", "einops",
        "transformers", "safetensors",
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
