"""时间轴归一化和 LRC 导出。核心逻辑只依赖 Python 标准库。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
import json
import re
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


def _clean_for_matching(text: str) -> str:
    return "".join(char.casefold() for char in text if _is_content_char(char))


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


def align_lyrics_to_tokens(lyrics: str, observed_tokens: list[Token]) -> list[Line]:
    """把用户确认的歌词映射到 ASR 字符时间轴。

    SequenceMatcher 允许少量漏字、错字和重复段落。未匹配字符会在相邻已匹配时间
    之间插值，并在 JSON 中标记 estimated，方便后续人工复核。
    """
    lines_text = [line.strip() for line in lyrics.splitlines() if line.strip()]
    observed_text = "".join(_clean_for_matching(token.text) for token in observed_tokens)
    lyric_text = "".join(_clean_for_matching(line) for line in lines_text)
    observed_chars = list(observed_text)
    lyric_chars = list(lyric_text)
    mapping: dict[int, int] = {}
    matcher = SequenceMatcher(None, observed_chars, lyric_chars, autojunk=False)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.b + offset] = block.a + offset

    timed_lyric_chars: list[Token] = []
    token_index = 0
    for lyric_index, char in enumerate(lyric_chars):
        if lyric_index in mapping:
            observed_index = mapping[lyric_index]
            source = observed_tokens[observed_index]
            timed_lyric_chars.append(Token(char, source.start_ms, source.end_ms, source.confidence))
        else:
            before = timed_lyric_chars[-1].end_ms if timed_lyric_chars else (observed_tokens[0].start_ms if observed_tokens else 0)
            after = next((observed_tokens[mapping[j]].start_ms for j in range(lyric_index + 1, len(lyric_chars)) if j in mapping), None)
            after = after if after is not None else (observed_tokens[-1].end_ms if observed_tokens else before + 100)
            timed_lyric_chars.append(Token(char, before, max(before + 1, after), estimated=True))
        token_index += 1

    lines: list[Line] = []
    cursor = 0
    for text in lines_text:
        content = [char for char in text if _is_content_char(char)]
        if not content:
            continue
        line_tokens = timed_lyric_chars[cursor : cursor + len(content)]
        cursor += len(content)
        if not line_tokens:
            continue
        lines.append(Line(text=text, start_ms=line_tokens[0].start_ms, end_ms=line_tokens[-1].end_ms, tokens=line_tokens))
    return lines


def segments_to_tokens(segments: Iterable[dict[str, Any]]) -> list[Token]:
    """把 ASR 分段展开成字符级 token 序列，供歌词对齐使用。

    有字/词级时间戳时直接拆分；没有时（如混元按分句返回）按分句时间区间对字符做等分插值。
    """
    tokens: list[Token] = []
    for segment in segments:
        words = segment.get("words") or segment.get("tokens") or []
        word_tokens = provider_words_to_tokens(words, character_level=True)
        if word_tokens:
            tokens.extend(word_tokens)
            continue
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        start_field = "start_ms" if "start_ms" in segment else "start"
        end_field = "end_ms" if "end_ms" in segment else "end"
        start_value = segment.get(start_field, 0)
        end_value = segment.get(end_field, start_value + (1000 if end_field.endswith("_ms") else 1))
        start = _time_to_ms(start_value, start_field)
        end = _time_to_ms(end_value, end_field)
        content = [char for char in text if _is_content_char(char)]
        tokens.extend(_interpolate_token(i, len(content), start, end, char) for i, char in enumerate(content))
    return tokens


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


def normalize_provider_result(result: dict[str, Any], lyrics: str = "", provider: str = "local") -> tuple[list[Line], list[str]]:
    warnings: list[str] = list(result.get("warnings", []))
    segments = result.get("segments", [])
    if lyrics.strip():
        observed = segments_to_tokens(segments)
        if observed:
            lines = align_lyrics_to_tokens(lyrics, observed)
            warnings.append("歌词已通过序列匹配映射到识别时间轴，未匹配字符会插值并标记 estimated。")
        else:
            lines = []
            warnings.append("识别结果没有可用时间戳，无法进行对齐。")
    else:
        lines = segments_to_lines(segments, character_level=True)
        warnings.append("未提供歌词，字符时间由分句/词级区间拆分得到，建议试听复核。")
    return lines, warnings

