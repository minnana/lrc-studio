# -*- mode: python ; coding: utf-8 -*-
# LRC Studio 打包配置：python -m PyInstaller LRCStudio.spec
# 产出单文件 exe（无控制台窗口），双击即启动服务并打开浏览器。

datas = [("static", "static")]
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
        # 人声分离/本地模型的重量级依赖（通过 subprocess 调用，无需打进 exe）
        "torch", "torchvision", "torchaudio", "torchgen",
        "demucs", "dora_search", "librosa", "soundfile", "numba", "llvmlite",
        "numpy", "scipy", "sympy", "mpmath", "networkx",
        "julius", "lameenc", "einops",
        "huggingface_hub", "transformers", "tokenizers", "safetensors",
        "faster_whisper", "ctranslate2", "onnxruntime", "av",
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
