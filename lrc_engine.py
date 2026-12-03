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
