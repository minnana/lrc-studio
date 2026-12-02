# LRC Studio

> 只上传音频，自动识别歌词并生成带时间轴的 LRC 歌词文件。

一个面向中文歌曲的本地歌词打轴工具：**无需手动准备歌词，也无需逐字打轴**，上传音频后由 AI 自动完成「识别歌词 → 修正错别字 → 对齐时间 → 导出 LRC」。

- 默认输出**标准整行 LRC**：`[00:12.34]歌词行`
- 同时可选输出**逐字增强 LRC**（卡拉 OK 效果）和 **JSON**（保留每个字的时间、置信度）

## 解决什么痛点

给一首歌做 LRC 歌词，传统做法是：先拿到歌词文本，再用工具对着音频手动标每一句的出现时间（打轴）。一首 4 分钟的歌可能要花十几分钟，还容易对不准。

现成工具普遍有两个限制：

| 痛点 | 说明 |
| --- | --- |
| 要你先给歌词 | 多数工具是「已有歌词 + 对齐时间」，没有歌词就做不了 |
| 逐字对齐不准 | 中文逐字时间常靠估算，伴奏、拖音、重复副歌导致漏字/错字 |

本项目的做法：**把「识别」和「对齐」交给 AI 自动完成**，人只负责最后试听复核一遍。识别质量不足时，程序会自动做人声分离再识别一次，并用大模型比较两次结果修正错别字。

## 功能特性

1. **只传音频即可生成歌词**：无需准备歌词文本，AI 直接转写歌曲人声。
2. **多路 AI 识别**：腾讯混元 Hy ASR、火山引擎 ATA、兼容 OpenAI 的 ASR 接口、本地 faster-whisper（离线）。
3. **自动人声分离复核**：初次识别文本过短或置信度过低时，自动用 Demucs 分离人声再识别。
4. **AI 歌词整理**：用大模型把识别结果整理成一句一句的规范歌词——自动断句（不再一行挤十几句）、修正错别字、**强制保留重复段落**（副歌重复多遍不会丢），再把整理后的歌词对齐回识别时间轴。
5. **三种输出**：标准 LRC（整行）、逐字增强 LRC、JSON（字符级时间轴 + 置信度）。
6. **有原歌词时精确打轴**：贴入歌词，走序列对齐，未匹配字符会插值并标记 `estimated`。
7. **Web 界面 + 后台设置**：可在网页里自助配置各家的 API Key，密钥只存本机。

## 使用方式

### 方式一：双击 exe（推荐，无需装 Python）

打包好的 `dist/LRCStudio.exe` 是自包含单文件程序：

1. 双击 `LRCStudio.exe`，会弹出一个小窗口并自动打开浏览器到 `http://127.0.0.1:8765`。
2. 在网页里上传音频 → 选择识别方式 → 点「开始生成」。
3. 在右侧切换查看「标准 LRC / 逐字增强 LRC / JSON」，点「下载当前结果」。
4. 关闭那个小窗口即停止服务；再次双击会直接打开浏览器。

`settings.json` 保存在 exe 同目录，后台设置（API Key 等）都存在这里。

### 方式二：源码运行

需要 Python 3.10～3.13，建议 3.10/3.11。

```powershell
cd D:\GPT\lrc-studio
.\run.ps1
```

打开 `http://127.0.0.1:8765`。脚本会自动探测 Python 并安装网页依赖；本地 ASR 和 Demucs 是可选项：

```powershell
.\run.ps1 -InstallExtras
```

## 部署方式

### 本地运行（默认）

单机 Web 应用，只监听 `127.0.0.1`，适合个人使用。

```powershell
# 安装依赖
pip install -r requirements.txt
# 启动
python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

### 打包成单文件 exe

```powershell
pip install pyinstaller
python -m PyInstaller LRCStudio.spec --noconfirm
```

产物在 `dist/LRCStudio.exe`。打包配置见 `LRCStudio.spec`（含 uvicorn 依赖的 hidden import 和静态资源）。

## 后台设置（API Key 配置）

打开网页左侧「后台设置」，可配置：

- **默认 ASR Provider**：本地 faster-whisper / 兼容 OpenAI ASR / 腾讯混元 Hy ASR / 火山引擎 ATA。
- **腾讯混元**：API 地址 + Key + 模型（`hy-asr-3.0-preview`）。
- **AI 文本复核**：`/chat/completions` 地址 + Key + 模型。默认已指向腾讯 TokenHub 的 chat 端点、模型 `hy4`；**Key 留空会自动复用腾讯混元 Key**，无需重复填写。
- **火山引擎**：AppID / Authorization / Resource-Id（已有歌词打轴模式）。

API Key 写入本机 `settings.json`（已被 `.gitignore` 忽略，不会提交到仓库），接口读取设置时会隐藏密钥。

> 腾讯混元 ASR 需要账号在腾讯云 TokenHub 控制台「在线推理服务」开启后付费（或拥有免费额度），否则返回 402「无可用额度」。这是账号层面的开通，不是代码问题。AI 文本复核用的 `hy4` 走同一套 TokenHub Key。

## 处理流程

```
上传音频
   │
   ▼
选择 Provider（本地 Whisper / 混元 / 火山 / OpenAI 兼容）
   │  转写得到分段文本 + 时间戳
   ▼
质量评估（字符数 / 平均置信度）
   │  质量不足 → Demucs 人声分离 → 再识别一次
   ▼
AI 歌词整理（大模型断句成一句一句、修正错别字、保留重复段落）
   ▼
序列对齐：整理后的歌词映射回识别时间轴（未匹配字符插值并标记 estimated）
   ▼
导出 标准 LRC / 逐字增强 LRC / JSON
```

## 输出说明

- **标准 LRC**：`[mm:ss.cc]歌词行`，只有行级时间，是最通用的歌词格式。
- **逐字增强 LRC**：`[mm:ss.cc]<mm:ss.cc>字<mm:ss.cc>字…`，适合卡拉 OK 逐字高亮。
- **JSON**：`{ lines: [{ text, start_ms, end_ms, tokens: [{ text, start_ms, end_ms, confidence, estimated }] }] }`，保留完整时间轴。

识别精度提示：

- 标准 LRC 本身只有行级时间，逐字时间放在增强 LRC 或 JSON 中。
- 本地 Whisper 的词级时间拆成字符时，单字时间是区间内的估算值。
- 有原歌词时，火山 ATA 或 WhisperX CTC 强制对齐更适合做卡拉 OK 歌词。
- 演唱拖音、和声、重复段落建议导出后试听复核一遍。

## 现成项目调研结论

已有项目不少，但定位不同（多数要求先给歌词）：

| 项目 | 特点 | 是否只上传音频 | 中文逐字 |
| --- | --- | --- | --- |
| ELYSY | Demucs + WhisperX，带编辑器 | 否，要求粘贴歌词更可靠 | 支持中文 |
| usersync | Windows 桌面程序，WhisperX + Demucs | 否，要求歌词 | 词级增强 LRC |
| xingyu-lyrics-aligner | 中文本地强制对齐 | 否，要求逐行歌词 | 支持字符级 |
| lrc-align | Rust 本地 Web UI | 可以尝试 | 需实测中文分词 |
| Subtitle-alignment | 功能覆盖面大 | 可以尝试 | 声称支持字符级 |

本项目保留了「自动识别」和「已知歌词精确对齐」两种模式，而不是把本地 ASR 的估算结果伪装成严格对齐。

## 运行测试

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

## License

MIT License
