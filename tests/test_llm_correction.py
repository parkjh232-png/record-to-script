"""llm_correction.py 유닛 테스트 — LLM 응답 파싱, 타임스탬프 매칭."""

import pytest

from record_to_script.config import TranscribedSegment
from record_to_script.llm_correction import (
    _find_matching_segment,
    _parse_llm_response,
    _parse_timestamp,
)


# --- _parse_timestamp ---

class TestParseTimestamp:
    def test_mm_ss(self):
        assert _parse_timestamp("01:30") == 90.0

    def test_hh_mm_ss(self):
        assert _parse_timestamp("1:02:30") == 3750.0

    def test_zero(self):
        assert _parse_timestamp("00:00") == 0.0

    def test_fractional_seconds(self):
        assert _parse_timestamp("01:30.5") == 90.5

    def test_invalid_format(self):
        with pytest.raises(ValueError):
            _parse_timestamp("invalid")

    def test_single_part(self):
        with pytest.raises(ValueError):
            _parse_timestamp("30")


# --- _find_matching_segment ---

class TestFindMatchingSegment:
    segments = [
        TranscribedSegment(0.0, 5.0, "A", "첫 번째"),
        TranscribedSegment(5.5, 10.0, "B", "두 번째"),
        TranscribedSegment(60.0, 65.0, "A", "세 번째"),
    ]

    def test_exact_match(self):
        assert _find_matching_segment("00:00", "00:05", self.segments) == 0
        assert _find_matching_segment("00:05.5", "00:10", self.segments) == 1

    def test_close_match(self):
        # 0.5초 오차 허용
        assert _find_matching_segment("00:00.5", "00:05.5", self.segments) == 0

    def test_too_far(self):
        # 2초 초과 → None
        assert _find_matching_segment("00:20", "00:25", self.segments) is None

    def test_minute_timestamp(self):
        assert _find_matching_segment("01:00", "01:05", self.segments) == 2

    def test_invalid_timestamp(self):
        assert _find_matching_segment("abc", "def", self.segments) is None


# --- _parse_llm_response ---

class TestParseLlmResponse:
    original = [
        TranscribedSegment(0.0, 5.0, "A", "원본 텍스트 1"),
        TranscribedSegment(5.5, 10.0, "B", "원본 텍스트 2"),
        TranscribedSegment(10.5, 15.0, "A", "원본 텍스트 3"),
    ]

    def test_normal_correction(self):
        response = (
            "[00:00 → 00:05] A: 교정된 텍스트 1\n"
            "[00:05.5 → 00:10] B: 교정된 텍스트 2\n"
            "[00:10.5 → 00:15] A: 교정된 텍스트 3\n"
        )
        result = _parse_llm_response(response, self.original)
        assert len(result) == 3
        assert result[0].text == "교정된 텍스트 1"
        assert result[1].text == "교정된 텍스트 2"
        assert result[2].text == "교정된 텍스트 3"
        # 타임스탬프/화자는 원본 유지
        assert result[0].start == 0.0
        assert result[1].speaker == "B"

    def test_remove_marker(self):
        response = (
            "[00:00 → 00:05] A: 교정된 텍스트 1\n"
            "[00:05.5 → 00:10] B: [REMOVE]\n"
            "[00:10.5 → 00:15] A: 교정된 텍스트 3\n"
        )
        result = _parse_llm_response(response, self.original)
        assert len(result) == 2
        assert result[0].text == "교정된 텍스트 1"
        assert result[1].text == "교정된 텍스트 3"

    def test_partial_response_preserves_originals(self):
        # LLM이 일부만 교정
        response = "[00:00 → 00:05] A: 교정됨\n"
        result = _parse_llm_response(response, self.original)
        assert len(result) == 3
        assert result[0].text == "교정됨"
        assert result[1].text == "원본 텍스트 2"  # 원본 유지
        assert result[2].text == "원본 텍스트 3"

    def test_empty_response_keeps_originals(self):
        result = _parse_llm_response("", self.original)
        assert len(result) == 3
        assert result[0].text == "원본 텍스트 1"

    def test_garbage_response_keeps_originals(self):
        result = _parse_llm_response("some random text\nno timestamps here", self.original)
        assert len(result) == 3
        assert result[0].text == "원본 텍스트 1"

    def test_uncertain_cleared_after_correction(self):
        orig = [TranscribedSegment(0.0, 5.0, "A", "불확실", is_uncertain=True)]
        response = "[00:00 → 00:05] A: 확실한 텍스트\n"
        result = _parse_llm_response(response, orig)
        assert result[0].is_uncertain is False

    def test_extra_blank_lines_ignored(self):
        response = (
            "\n\n[00:00 → 00:05] A: 교정 1\n\n\n"
            "[00:05.5 → 00:10] B: 교정 2\n\n"
        )
        result = _parse_llm_response(response, self.original)
        assert result[0].text == "교정 1"
        assert result[1].text == "교정 2"
        assert result[2].text == "원본 텍스트 3"
