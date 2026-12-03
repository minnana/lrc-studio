"""时间轴归一化和 LRC 导出。核心逻辑只依赖 Python 标准库。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import unicodedata
from typing import Any, Iterable


@dataclass
class Token:
    text: str
    start_ms: int
    end_ms: int
    confidence: float | None = None
    estimated: bool = False


@dataclass
class Line:
    text: str
    start_ms: int
    end_ms: int
    tokens: list[Token] = field(default_factory=list)
    confidence: float | None = None


def _is_content_char(char: str) -> bool:
    if char.isspace():
        return False
    category = unicodedata.category(char)
    return category[0] in {"L", "N"} or "\u3400" <= char <= "\u9fff"


def split_token(token: Token, character_level: bool = True) -> list[Token]:
    """把一个词时间区间拆成字符区间，保留空格和标点不占用时间。"""
    chars = [char for char in token.text if _is_content_char(char)]
    if not chars:
        return []
    if not character_level or len(chars) == 1:
        return [Token("".join(chars), token.start_ms, token.end_ms, token.confidence, token.estimated)]
    duration = max(1, token.end_ms - token.start_ms)
    result: list[Token] = []
    for index, char in enumerate(chars):
        start = token.start_ms + round(duration * index / len(chars))
        end = token.start_ms + round(duration * (index + 1) / len(chars))
        result.append(Token(char, start, max(start + 1, end), token.confidence, True))
    return result


def _time_to_ms(value: Any, field_name: str) -> int:
    number = float(value or 0)
    return int(round(number * (1 if field_name.endswith("_ms") else 1000)))


def provider_words_to_tokens(words: Iterable[dict[str, Any]], character_level: bool = True) -> list[Token]:
    tokens: list[Token] = []
    for word in words:
        text = str(word.get("text", word.get("word", "")))
        start_field = "start_ms" if "start_ms" in word else "start"
        end_field = "end_ms" if "end_ms" in word else "end"
        start = word.get(start_field, 0)
        end = word.get(end_field, start)
        start_ms = _time_to_ms(start, start_field)
        end_ms = _time_to_ms(end, end_field)
        if end_ms <= start_ms:
            end_ms = start_ms + 1
        confidence = word.get("confidence")
        token = Token(text, start_ms, end_ms, float(confidence) if confidence is not None else None)
        tokens.extend(split_token(token, character_level=character_level))
    return tokens


def _interpolate_token(index: int, total: int, start_ms: int, end_ms: int, text: str) -> Token:
    duration = max(1, end_ms - start_ms)
    start = start_ms + round(duration * index / max(1, total))
    end = start_ms + round(duration * (index + 1) / max(1, total))
    return Token(text, start, max(start + 1, end), estimated=True)


def segments_to_lines(segments: Iterable[dict[str, Any]], character_level: bool = True) -> list[Line]:
    lines: list[Line] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        words = segment.get("words") or segment.get("tokens") or []
        tokens = provider_words_to_tokens(words, character_level=character_level)
        if not tokens and text:
            start_field = "start_ms" if "start_ms" in segment else "start"
            end_field = "end_ms" if "end_ms" in segment else "end"
            start_value = segment.get(start_field, 0)
            end_value = segment.get(end_field, start_value + (1000 if end_field.endswith("_ms") else 1))
            start = _time_to_ms(start_value, start_field)
            end = _time_to_ms(end_value, end_field)
            content = [char for char in text if _is_content_char(char)]
            tokens = [_interpolate_token(i, len(content), start, end, char) for i, char in enumerate(content)]
        if tokens:
            lines.append(Line(text=text, start_ms=tokens[0].start_ms, end_ms=tokens[-1].end_ms, tokens=tokens))
    return lines


def _format_timestamp(milliseconds: int) -> str:
    milliseconds = max(0, int(milliseconds))
    minutes, remainder = divmod(milliseconds, 60_000)
    seconds, centiseconds = divmod(remainder, 1_000)
    return f"{minutes:02d}:{seconds:02d}.{centiseconds // 10:02d}"


def export_standard_lrc(lines: Iterable[Line]) -> str:
    return "\n".join(f"[{_format_timestamp(line.start_ms)}]{line.text}" for line in lines) + "\n"


def export_enhanced_lrc(lines: Iterable[Line]) -> str:
    output: list[str] = []
    for line in lines:
        parts = [f"[{_format_timestamp(line.start_ms)}]"]
        for token in line.tokens:
            parts.append(f"<{_format_timestamp(token.start_ms)}>{token.text}")
        output.append("".join(parts))
    return "\n".join(output) + "\n"


def export_json(lines: Iterable[Line], provider: str, warnings: list[str] | None = None) -> str:
    payload = {
        "version": 1,
        "provider": provider,
        "warnings": warnings or [],
        "lines": [asdict(line) for line in lines],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _content_chars(text: str) -> list[str]:
    """提取文本中的内容字符（字母、数字、汉字），去掉标点和空白。"""
    return [char for char in text if _is_content_char(char)]


def align_lyrics_to_tokens(lyrics: str, tokens: list[Token]) -> list[Line]:
    """把用户提供的正确歌词，用 SequenceMatcher 对齐到识别 token 的时间轴。

    tokens 是识别结果展开后的字符级 token（带 start_ms/end_ms）。
    歌词里 ASR 没识别出的字符（错字/漏字），用相邻匹配块线性插值时间并标记 estimated。
    返回：每行歌词一个 Line，文本用用户歌词、时间用识别时间轴。
    """
    from difflib import SequenceMatcher

    lyric_lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    lyric_chars = [char for line in lyric_lines for char in _content_chars(line)]
    token_texts = [token.text for token in tokens]
    if not lyric_chars or not tokens:
        return []

    matcher = SequenceMatcher(None, lyric_chars, token_texts, autojunk=False)

    total = len(lyric_chars)
    times: list[tuple[int, int] | None] = [None] * total
    for a, b, size in matcher.get_matching_blocks():
        if size == 0:
            continue
        for offset in range(size):
            token = tokens[b + offset]
            times[a + offset] = (token.start_ms, token.end_ms)

    estimated = [value is None for value in times]

    # 对未匹配（None）的歌词字符插值时间
    i = 0
    while i < total:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < total and times[j] is None:
            j += 1
        left = times[i - 1] if i > 0 else None
        right = times[j] if j < total else None
        count = j - i
        if left is not None and right is not None:
            for k in range(count):
                frac = (k + 1) / (count + 1)
                start = int(left[0] + (right[0] - left[0]) * frac)
                end = int(left[1] + (right[1] - left[1]) * frac)
                times[i + k] = (start, end)
        elif left is not None:
            base = left[1]
            for k in range(count):
                times[i + k] = (base + k, base + k + 1)
        elif right is not None:
            base = right[0]
            for k in range(count):
                times[i + k] = (base - (count - k), base - (count - k - 1))
        else:
            for k in range(count):
                times[i + k] = (0, 1)
        i = j

    lines: list[Line] = []
    idx = 0
    for line in lyric_lines:
        content = _content_chars(line)
        if not content:
            continue
        seg_times = times[idx : idx + len(content)]
        seg_estimated = estimated[idx : idx + len(content)]
        idx += len(content)
        start_ms = min(value[0] for value in seg_times)
        end_ms = max(value[1] for value in seg_times)
        line_tokens = [
            Token(char, value[0], value[1], estimated=flag)
            for char, value, flag in zip(content, seg_times, seg_estimated)
        ]
        lines.append(Line(text=line, start_ms=start_ms, end_ms=end_ms, tokens=line_tokens))
    return lines


def segments_to_tokens(segments: Iterable[dict[str, Any]]) -> list[Token]:
    """把识别 segment（text + start/end 秒）展开成字符级 token，段内均匀分配时间。

    Whisper 对歌唱/粤语的词级时间戳不可靠，但句级（segment）时间戳可靠，
    因此用句级时间区间对段内字符做均匀插值，再交给歌词对齐。
    """
    tokens: list[Token] = []
    for segment in segments:
        text = str(segment.get("text", ""))
        content = _content_chars(text)
        if not content:
            continue
        start_ms = _time_to_ms(segment.get("start", 0), "start")
        end_ms = _time_to_ms(segment.get("end", segment.get("start", 0)), "end")
        if end_ms <= start_ms:
            end_ms = start_ms + 1
        duration = max(1, end_ms - start_ms)
        count = len(content)
        for index, char in enumerate(content):
            start = start_ms + round(duration * index / count)
            end = start_ms + round(duration * (index + 1) / count)
            tokens.append(Token(char, start, max(start + 1, end)))
    return tokens
