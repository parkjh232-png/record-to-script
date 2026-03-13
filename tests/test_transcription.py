"""transcription.py 유닛 테스트 — 텍스트 정리, 환각 감지, 외국어 감지."""

import pytest

# 내부 함수/패턴을 테스트하기 위해 모듈 수준 접근
from record_to_script.transcription import (
    _HALLUCINATION_CHAR_RE,
    _HALLUCINATION_SYLLABLE_RE,
    _FOREIGN_SCRIPT_RE,
    Transcriber,
)


# --- _clean_text ---

class TestCleanText:
    clean = staticmethod(Transcriber._clean_text)

    def test_removes_whisper_tokens(self):
        assert self.clean("<|ko|>안녕하세요") == "안녕하세요"
        assert self.clean("hello<|en|>") == "hello"
        assert self.clean("<|notimestamps|>text") == "text"

    def test_preserves_normal_text(self):
        assert self.clean("안녕하세요 반갑습니다") == "안녕하세요 반갑습니다"
        assert self.clean("Hello, World!") == "Hello, World!"

    def test_collapses_whitespace(self):
        assert self.clean("hello   world") == "hello world"

    def test_preserves_punctuation(self):
        result = self.clean("네, 맞아요. 그래요?")
        assert "," in result
        assert "." in result
        assert "?" in result

    def test_preserves_symbol_chars(self):
        result = self.clean("A·B–C—D")
        assert "·" in result
        assert "–" in result
        assert "—" in result


# --- _is_hallucination ---

class TestIsHallucination:
    check = staticmethod(Transcriber._is_hallucination)

    def test_known_pattern(self):
        assert self.check("시청해 주셔서 감사합니다") is True
        assert self.check("MBC 뉴스") is True
        assert self.check("Subscribe") is True

    def test_repeated_char(self):
        assert self.check("ㅋㅋㅋㅋㅋ") is True  # 5회 반복
        assert self.check("하하하하하") is True

    def test_repeated_syllable(self):
        # 2-3자 패턴 5회+ 반복
        assert self.check("아니아니아니아니아니") is True

    def test_single_char_dominance(self):
        # 단일 글자 70%+ (4자 이상)
        assert self.check("아아아아아바") is True  # 아가 5/6 = 83%

    def test_few_unique_chars(self):
        assert self.check("아바아바") is True  # 4자, 2종류

    def test_normal_text_not_hallucination(self):
        assert self.check("오늘 회의 안건에 대해 논의하겠습니다") is False
        assert self.check("네 알겠습니다") is False
        assert self.check("프로젝트 진행 상황을 공유드리겠습니다") is False

    def test_short_korean_not_hallucination(self):
        # 한국어 음절 포함 짧은 텍스트는 환각 아님
        assert self.check("네") is False
        assert self.check("네네") is False

    def test_repeated_word_threshold(self):
        # 4단어 이상, 가장 빈번한 단어가 50%+
        assert self.check("네 네 네 네") is True
        assert self.check("네 맞아요 네 그래요") is False


# --- _is_foreign_script ---

class TestIsForeignScript:
    check = staticmethod(Transcriber._is_foreign_script)

    def test_korean_text(self):
        assert self.check("안녕하세요 반갑습니다") is False

    def test_english_text(self):
        assert self.check("Hello world") is False

    def test_mixed_korean_english(self):
        assert self.check("프로젝트 project 진행") is False

    def test_cyrillic(self):
        assert self.check("Привет мир") is True

    def test_japanese_hiragana(self):
        assert self.check("こんにちは") is True

    def test_arabic(self):
        assert self.check("مرحبا") is True


# --- Regex 패턴 직접 테스트 ---

class TestHallucinationRegex:
    def test_char_repeat_5(self):
        assert _HALLUCINATION_CHAR_RE.search("aaaaa") is not None

    def test_char_repeat_4_no_match(self):
        assert _HALLUCINATION_CHAR_RE.search("aaaa") is None

    def test_syllable_repeat_min_2_char(self):
        # 1자 패턴은 매칭하지 않음 (false positive 방지)
        assert _HALLUCINATION_SYLLABLE_RE.search("네네네네네") is None  # 1자 * 5

    def test_syllable_repeat_2char_5times(self):
        assert _HALLUCINATION_SYLLABLE_RE.search("아니" * 5) is not None

    def test_syllable_repeat_3char_5times(self):
        assert _HALLUCINATION_SYLLABLE_RE.search("그래요" * 5) is not None

    def test_syllable_repeat_4_no_match(self):
        # 4회는 매칭하지 않음
        assert _HALLUCINATION_SYLLABLE_RE.search("아니" * 4) is None
