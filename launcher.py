"""LRC Studio 桌面启动器。

双击打包后的 exe 时运行：在后台启动本地服务，自动打开浏览器，
并在控制台窗口显示状态。关闭本窗口即停止服务。
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"


def _ensure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def start_server() -> None:
    import uvicorn
    from app import app

    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning", access_log=False)
    uvicorn.Server(config).run()


def wait_for_server(timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_open(HOST, PORT):
            return True
        time.sleep(0.1)
    return False


def main() -> None:
    _ensure_stdout()

    if port_open(HOST, PORT):
        # 服务已在运行，直接打开浏览器
        print(f"检测到服务已在运行，直接打开浏览器：{URL}")
        webbrowser.open(URL)
        return

    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    if not wait_for_server():
        print("服务启动失败，请检查 8765 端口是否被占用。")
        input("按回车键退出……")
        return

    webbrowser.open(URL)

    print()
    print("=" * 52)
    print("  LRC Studio 歌词工作台 已启动")
    print()
    print(f"  请在浏览器中操作：{URL}")
    print()
    print("  浏览器应已自动打开；若未打开，请手动访问上面的地址。")
    print("  关闭本窗口即可停止服务。")
    print("=" * 52)
    print()

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
