"""config.py 유닛 테스트 — 데이터 모델 검증."""

import pytest

from record_to_script.config import (
    DiarizedSegment,
    PipelineConfig,
    TranscribedSegment,
    TranscriptionParams,
    CorrectionLog,
)


# --- DiarizedSegment ---

class TestDiarizedSegment:
    def test_duration(self):
        seg = DiarizedSegment(1.0, 3.5, "A")
        assert seg.duration == pytest.approx(2.5)

    def test_zero_duration(self):
        seg = DiarizedSegment(5.0, 5.0, "A")
        assert seg.duration == 0.0


# --- TranscribedSegment ---

class TestTranscribedSegment:
    def test_defaults(self):
        seg = TranscribedSegment(0, 1, "A", "텍스트")
        assert seg.is_overlap is False
        assert seg.is_uncertain is False

    def test_duration(self):
        seg = TranscribedSegment(2.0, 5.0, "A", "텍스트")
        assert seg.duration == pytest.approx(3.0)


# --- TranscriptionParams ---

class TestTranscriptionParams:
    def test_defaults(self):
        params = TranscriptionParams()
        assert params.language is None
        assert params.vad_filter is True
        assert params.word_confidence_threshold == 0.10

    def test_custom_values(self):
        params = TranscriptionParams(
            language="ko",
            vad_filter=False,
            word_confidence_threshold=0.5,
        )
        assert params.language == "ko"
        assert params.vad_filter is False


# --- CorrectionLog ---

class TestCorrectionLog:
    def test_add_and_summary(self):
        log = CorrectionLog()
        log.add("rule", 0, "원본", "교정", "규칙1")
        log.add("llm", 1, "원본2", "교정2")
        summary = log.summary()
        assert summary["rule"] == 1
        assert summary["llm"] == 1

    def test_no_add_when_same(self):
        log = CorrectionLog()
        log.add("rule", 0, "같은텍스트", "같은텍스트")
        assert len(log.entries) == 0

    def test_multiple_same_stage(self):
        log = CorrectionLog()
        log.add("rule", 0, "a", "b")
        log.add("rule", 1, "c", "d")
        assert log.summary()["rule"] == 2

    def test_empty_summary(self):
        log = CorrectionLog()
        assert log.summary() == {}


# --- PipelineConfig validation ---

class TestPipelineConfigValidation:
    def test_invalid_num_speakers(self):
        with pytest.raises(ValueError):
            PipelineConfig(
                audio_path="test.wav",
                output_path="out.txt",
                num_speakers=0,
            )

    def test_valid_config(self):
        config = PipelineConfig(
            audio_path="test.wav",
            output_path="out.txt",
            num_speakers=2,
        )
        assert config.num_speakers == 2
