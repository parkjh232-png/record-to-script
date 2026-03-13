"""postcorrection.py 유닛 테스트 — 음운 유사도, 교정 규칙 생성."""

import pytest

from record_to_script.config import TranscribedSegment
from record_to_script.postcorrection import (
    _phonetic_similarity,
    generate_phonetic_corrections,
    build_correction_map,
    apply_corrections,
)


# --- _phonetic_similarity ---

class TestPhoneticSimilarity:
    def test_identical_korean(self):
        assert _phonetic_similarity("수차", "수차") == pytest.approx(1.0)

    def test_identical_english(self):
        assert _phonetic_similarity("hello", "hello") == pytest.approx(1.0)

    def test_case_insensitive_english(self):
        assert _phonetic_similarity("Hello", "hello") == pytest.approx(1.0)

    def test_completely_different(self):
        # 한국어 자모 유사도 기반이므로 초성이 달라도 중성/종성 유사 시 일정 점수
        sim = _phonetic_similarity("가나다", "마바사")
        assert sim < 0.8  # 완전 다른 단어이므로 높지 않음

    def test_similar_korean(self):
        # 비슷한 초성 (ㄱ/ㅋ 등)으로 유사도 높음
        sim = _phonetic_similarity("가다", "카다")
        assert 0.5 < sim < 1.0

    def test_empty_string(self):
        assert _phonetic_similarity("", "hello") == 0.0
        assert _phonetic_similarity("hello", "") == 0.0

    def test_single_char(self):
        # 1자는 generate_phonetic_corrections에서 필터되지만 함수 자체는 동작
        sim = _phonetic_similarity("가", "카")
        assert 0.0 <= sim <= 1.0

    def test_length_difference(self):
        # 길이가 다른 경우
        sim = _phonetic_similarity("홀로", "홀로토모")
        assert sim < _phonetic_similarity("홀로", "홀로")


# --- generate_phonetic_corrections ---

class TestGeneratePhoneticCorrections:
    def test_no_corrections_for_exact_match(self):
        segs = [
            TranscribedSegment(0, 1, "A", "홀로토모그래피 홀로토모그래피"),
            TranscribedSegment(1, 2, "A", "홀로토모그래피"),
        ]
        result = generate_phonetic_corrections(["홀로토모그래피"], segs)
        assert len(result) == 0  # 정확 매칭은 교정 불필요

    def test_similar_word_corrected(self):
        # "숫차"가 2회 이상 등장, "수차"와 음운 유사
        segs = [
            TranscribedSegment(0, 1, "A", "숫차 조절이 필요합니다"),
            TranscribedSegment(1, 2, "A", "숫차를 확인해주세요"),
        ]
        result = generate_phonetic_corrections(
            ["수차"], segs, similarity_threshold=0.5, min_occurrences=2,
        )
        # 숫차 → 수차 교정 기대
        assert any("수차" in v for v in result.values())

    def test_min_occurrences_filter(self):
        # 1회만 등장 → min_occurrences=2 충족 안 됨
        segs = [TranscribedSegment(0, 1, "A", "숫차 조절")]
        result = generate_phonetic_corrections(
            ["수차"], segs, similarity_threshold=0.5, min_occurrences=2,
        )
        assert len(result) == 0

    def test_no_double_count_with_josa(self):
        # H1 수정 검증: 조사 포함 형태가 이중 카운트되지 않음
        segs = [TranscribedSegment(0, 1, "A", "숫차를 확인")]
        # "숫차를" → 조사 분리 → "숫차" 1회만 카운트
        result = generate_phonetic_corrections(
            ["수차"], segs, similarity_threshold=0.5, min_occurrences=2,
        )
        assert len(result) == 0  # 1회이므로 교정 안 됨

    def test_empty_terms(self):
        segs = [TranscribedSegment(0, 1, "A", "테스트")]
        result = generate_phonetic_corrections([], segs)
        assert len(result) == 0


# --- build_correction_map ---

class TestBuildCorrectionMap:
    def test_merges_custom_and_common(self):
        custom = {"패턴1": "교정1"}
        result = build_correction_map(user_rules=custom)
        assert "패턴1" in result
        # 공통 교정 규칙도 포함
        assert len(result) > 1

    def test_custom_overrides_common(self):
        # _COMMON_CORRECTIONS에 있는 패턴을 user_rules로 덮어쓰기
        custom = {"거든여": "커스텀값"}
        result = build_correction_map(user_rules=custom)
        assert result["거든여"] == "커스텀값"


# --- apply_corrections ---

class TestApplyCorrections:
    def test_basic_correction(self):
        segs = [TranscribedSegment(0, 1, "A", "거든여 맞아요")]
        rules = {"거든여": "거든요"}
        result = apply_corrections(segs, rules)
        assert result[0].text == "거든요 맞아요"

    def test_no_change_no_new_object(self):
        segs = [TranscribedSegment(0, 1, "A", "변경없음")]
        rules = {"없는패턴": "교정"}
        result = apply_corrections(segs, rules)
        assert result[0].text == "변경없음"

    def test_preserves_metadata(self):
        segs = [TranscribedSegment(1.5, 3.0, "B", "거든여", is_overlap=True)]
        rules = {"거든여": "거든요"}
        result = apply_corrections(segs, rules)
        assert result[0].start == 1.5
        assert result[0].end == 3.0
        assert result[0].speaker == "B"
        assert result[0].is_overlap is True
