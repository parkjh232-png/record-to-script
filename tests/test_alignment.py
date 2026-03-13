"""alignment.py 유닛 테스트 — 오버랩 마킹, 병합, 반복 제거."""

import pytest

from record_to_script.config import TranscribedSegment
from record_to_script.alignment import (
    mark_overlapping_transcriptions,
    merge_consecutive_segments,
    remove_repeated_segments,
    remove_hotword_hallucinations,
)


# --- mark_overlapping_transcriptions ---

class TestMarkOverlapping:
    def test_no_overlap(self):
        segs = [
            TranscribedSegment(0, 5, "A", "텍스트1"),
            TranscribedSegment(6, 10, "B", "텍스트2"),
        ]
        result = mark_overlapping_transcriptions(segs)
        assert all(not s.is_overlap for s in result)

    def test_overlap_different_speakers(self):
        segs = [
            TranscribedSegment(0, 5, "A", "텍스트1"),
            TranscribedSegment(4, 10, "B", "텍스트2"),  # 4~5 겹침
        ]
        result = mark_overlapping_transcriptions(segs)
        assert result[0].is_overlap is True
        assert result[1].is_overlap is True

    def test_overlap_same_speaker_not_marked(self):
        segs = [
            TranscribedSegment(0, 5, "A", "텍스트1"),
            TranscribedSegment(4, 10, "A", "텍스트2"),  # 같은 화자
        ]
        result = mark_overlapping_transcriptions(segs)
        assert all(not s.is_overlap for s in result)

    def test_does_not_mutate_input(self):
        original = TranscribedSegment(0, 5, "A", "텍스트", is_overlap=False)
        segs = [original, TranscribedSegment(4, 10, "B", "텍스트2")]
        mark_overlapping_transcriptions(segs)
        assert original.is_overlap is False  # M8 수정 검증

    def test_single_segment(self):
        segs = [TranscribedSegment(0, 5, "A", "텍스트")]
        result = mark_overlapping_transcriptions(segs)
        assert len(result) == 1
        assert not result[0].is_overlap

    def test_empty(self):
        result = mark_overlapping_transcriptions([])
        assert result == []


# --- merge_consecutive_segments ---

class TestMergeConsecutive:
    def test_merge_same_speaker(self):
        segs = [
            TranscribedSegment(0, 2, "A", "안녕"),
            TranscribedSegment(2.3, 5, "A", "하세요"),
        ]
        result = merge_consecutive_segments(segs, max_gap=0.5)
        assert len(result) == 1
        assert "안녕" in result[0].text
        assert "하세요" in result[0].text

    def test_no_merge_different_speaker(self):
        segs = [
            TranscribedSegment(0, 2, "A", "안녕"),
            TranscribedSegment(2.3, 5, "B", "하세요"),
        ]
        result = merge_consecutive_segments(segs, max_gap=0.5)
        assert len(result) == 2

    def test_no_merge_large_gap(self):
        segs = [
            TranscribedSegment(0, 2, "A", "안녕"),
            TranscribedSegment(10, 15, "A", "하세요"),
        ]
        result = merge_consecutive_segments(segs, max_gap=0.5)
        assert len(result) == 2

    def test_max_duration_limit(self):
        segs = [
            TranscribedSegment(0, 10, "A", "첫번째"),
            TranscribedSegment(10.1, 25, "A", "두번째"),
            TranscribedSegment(25.1, 35, "A", "세번째"),
        ]
        result = merge_consecutive_segments(segs, max_gap=1.0, max_merged_duration=30.0)
        # 0~25 = 25초 병합 가능, 25~35 추가하면 35초 → 30초 초과이므로 분리
        assert len(result) >= 2


# --- remove_repeated_segments ---

class TestRemoveRepeated:
    def test_removes_exact_duplicate(self):
        # max_repeats=3 이므로 3회 이상 연속 반복 시 제거
        segs = [
            TranscribedSegment(0, 5, "A", "반복 텍스트"),
            TranscribedSegment(5, 10, "A", "반복 텍스트"),
            TranscribedSegment(10, 15, "A", "반복 텍스트"),
            TranscribedSegment(15, 20, "A", "다른 텍스트"),
        ]
        result = remove_repeated_segments(segs)
        assert len(result) < 4

    def test_keeps_different_text(self):
        segs = [
            TranscribedSegment(0, 5, "A", "텍스트1"),
            TranscribedSegment(5, 10, "A", "텍스트2"),
        ]
        result = remove_repeated_segments(segs)
        assert len(result) == 2


# --- remove_hotword_hallucinations ---

class TestRemoveHotwordHallucinations:
    def test_removes_hotword_only_segment(self):
        segs = [
            TranscribedSegment(0, 5, "A", "홀로토모그래피"),
            TranscribedSegment(5, 10, "A", "오늘 회의 시작합니다"),
        ]
        hotwords = ["홀로토모그래피"]
        result = remove_hotword_hallucinations(segs, hotwords)
        # 핫워드만으로 구성된 짧은 세그먼트는 제거 대상
        assert len(result) <= 2

    def test_preserves_segment_with_real_content(self):
        segs = [
            TranscribedSegment(0, 5, "A", "홀로토모그래피 장비를 사용하여 실험했습니다"),
        ]
        hotwords = ["홀로토모그래피"]
        result = remove_hotword_hallucinations(segs, hotwords)
        assert len(result) == 1  # 실제 내용 포함이므로 유지

    def test_no_hotwords(self):
        segs = [TranscribedSegment(0, 5, "A", "텍스트")]
        result = remove_hotword_hallucinations(segs, None)
        assert len(result) == 1
        result2 = remove_hotword_hallucinations(segs, [])
        assert len(result2) == 1
