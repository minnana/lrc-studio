from lrc_engine import (
    Line,
    Token,
    align_lyrics_to_tokens,
    export_enhanced_lrc,
    export_standard_lrc,
    provider_words_to_tokens,
    segments_to_tokens,
)


def test_split_chinese_word_into_character_timestamps():
    tokens = provider_words_to_tokens([{"text": "你好", "start": 1.0, "end": 1.6}])
    assert [token.text for token in tokens] == ["你", "好"]
    assert tokens[0].start_ms == 1000
    assert tokens[-1].end_ms == 1600


def test_explicit_millisecond_fields_are_not_scaled_again():
    tokens = provider_words_to_tokens([{"text": "你好", "start_ms": 1200, "end_ms": 1800}])
    assert tokens[0].start_ms == 1200
    assert tokens[-1].end_ms == 1800


def test_second_fields_are_converted_to_milliseconds():
    tokens = provider_words_to_tokens([{"text": "你好", "start": 1.2, "end": 1.8}])
    assert tokens[0].start_ms == 1200
    assert tokens[-1].end_ms == 1800


def test_export_lrc_formats():
    lines = [Line("你好", 12340, 15600, [Token("你", 12340, 13000), Token("好", 13000, 15600)])]
    assert export_standard_lrc(lines) == "[00:12.34]你好\n"
    assert export_enhanced_lrc(lines) == "[00:12.34]<00:12.34>你<00:13.00>好\n"


def test_segments_to_tokens_interpolates_within_segment():
    tokens = segments_to_tokens([{"text": "你好，世界", "start": 1.0, "end": 5.0}])
    assert len(tokens) == 4  # 你好世界
    assert tokens[0].start_ms == 1000
    assert tokens[-1].end_ms == 5000
    assert tokens[0].start_ms < tokens[1].start_ms  # 段内时间递增


def test_align_lyrics_to_tokens_maps_lyrics_to_timeline():
    lyrics = "闭目入神\n白被单盖过了绝望"
    segs = [
        {"text": "闭目入神", "start": 14.0, "end": 19.0},
        {"text": "白被单盖过了绝望", "start": 20.0, "end": 24.0},
    ]
    lines = align_lyrics_to_tokens(lyrics, segments_to_tokens(segs))
    assert len(lines) == 2
    assert lines[0].text == "闭目入神"
    assert lines[1].text == "白被单盖过了绝望"
    assert 14000 <= lines[0].start_ms < 19000
    assert 20000 <= lines[1].start_ms < 24000
    assert lines[0].start_ms < lines[1].start_ms


def test_align_lyrics_to_tokens_keeps_repeated_chorus_increasing():
    lyrics = (
        "明知道让你离开他的世界不可能会\n"
        "我还傻傻等到奇迹出现的那一天\n"
        "明知道让你离开他的世界不可能会\n"
        "我还傻傻等到奇迹出现的那一天"
    )
    segs = [
        {"text": "明知道让你离开他的世界不可能会", "start": 30.0, "end": 35.0},
        {"text": "我还傻傻等到奇迹出现的那一天", "start": 35.0, "end": 40.0},
        {"text": "明知道让你离开他的世界不可能会", "start": 60.0, "end": 65.0},
        {"text": "我还傻傻等到奇迹出现的那一天", "start": 65.0, "end": 70.0},
    ]
    lines = align_lyrics_to_tokens(lyrics, segments_to_tokens(segs))
    assert len(lines) == 4
    starts = [line.start_ms for line in lines]
    assert starts == sorted(starts)  # 时间递增
    assert lines[0].text == lines[2].text  # 重复副歌完整保留
