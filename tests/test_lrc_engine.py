from lrc_engine import Line, Token, export_enhanced_lrc, export_standard_lrc, provider_words_to_tokens
from providers import AIVerifier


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


def test_ai_verifier_extract_json_handles_fences_and_wrapping_text():
    extract = AIVerifier._extract_json
    assert extract('```json\n{"segments":[{"index":0,"text":"好"}]}\n```') == {"segments": [{"index": 0, "text": "好"}]}
    assert extract('结果如下：{"segments":[{"index":1,"text":"公园"}]}') == {"segments": [{"index": 1, "text": "公园"}]}
    assert extract("没有 JSON") is None


