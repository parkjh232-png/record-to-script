"""cli.py 유닛 테스트 — 파싱 헬퍼."""

import pytest

from record_to_script.cli import (
    _parse_key_value_pairs,
    _parse_speaker_map,
    _parse_speaker_with_titles,
)


# --- _parse_key_value_pairs ---

class TestParseKeyValuePairs:
    def test_basic(self):
        result = _parse_key_value_pairs("a=1,b=2")
        assert result == [("a", "1"), ("b", "2")]

    def test_spaces_stripped(self):
        result = _parse_key_value_pairs(" a = 1 , b = 2 ")
        assert result == [("a", "1"), ("b", "2")]

    def test_custom_separator(self):
        result = _parse_key_value_pairs("a:1,b:2", separator=":")
        assert result == [("a", "1"), ("b", "2")]

    def test_missing_separator_skipped(self):
        result = _parse_key_value_pairs("a=1,invalid,b=2")
        assert len(result) == 2

    def test_empty_string(self):
        result = _parse_key_value_pairs("")
        assert result == []

    def test_value_with_equals(self):
        # value에 separator가 포함된 경우
        result = _parse_key_value_pairs("a=x=y")
        assert result == [("a", "x=y")]


# --- _parse_speaker_map ---

class TestParseSpeakerMap:
    def test_basic(self):
        result = _parse_speaker_map("SPEAKER_00=김철수,SPEAKER_01=박영희")
        assert result == {"SPEAKER_00": "김철수", "SPEAKER_01": "박영희"}

    def test_empty(self):
        result = _parse_speaker_map("")
        assert result == {}


# --- _parse_speaker_with_titles ---

class TestParseSpeakerWithTitles:
    def test_name_only(self):
        speaker_map, titles = _parse_speaker_with_titles("SPEAKER_00=김철수")
        assert speaker_map == {"SPEAKER_00": "김철수"}
        assert titles == {}

    def test_name_with_title(self):
        speaker_map, titles = _parse_speaker_with_titles("SPEAKER_00=김철수/팀장")
        assert speaker_map == {"SPEAKER_00": "김철수"}
        assert titles == {"김철수": "팀장"}

    def test_mixed(self):
        raw = "SPEAKER_00=김철수/팀장,SPEAKER_01=박영희"
        speaker_map, titles = _parse_speaker_with_titles(raw)
        assert speaker_map == {"SPEAKER_00": "김철수", "SPEAKER_01": "박영희"}
        assert titles == {"김철수": "팀장"}
        assert "박영희" not in titles

    def test_empty(self):
        speaker_map, titles = _parse_speaker_with_titles("")
        assert speaker_map == {}
        assert titles == {}
