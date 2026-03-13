"""설정 dataclass 및 상수 정의."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".wma", ".aac"}
WHISPER_MODELS = [
    "tiny", "base", "small", "medium",
    "large-v3", "large-v3-turbo", "large-v3-turbo-ko",
]
# 사용자 친화적 이름 → HuggingFace 모델 ID 매핑
WHISPER_MODEL_MAP = {
    "large-v3-turbo-ko": "ghost613/faster-whisper-large-v3-turbo-korean",
}
DEFAULT_SAMPLE_RATE = 16000
OUTPUT_FORMATS = ["txt", "srt", "json"]


def _validate_range(value, name, min_val=None, max_val=None):
    """숫자 값의 유효 범위를 검증한다."""
    if value is None:
        return
    if min_val is not None and value < min_val:
        raise ValueError(f"{name}은(는) {min_val} 이상이어야 합니다. (입력값: {value})")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name}은(는) {max_val} 이하여야 합니다. (입력값: {value})")


@dataclass
class PipelineConfig:
    """파이프라인 전체 설정."""

    audio_path: Path
    output_path: Optional[Path] = None
    whisper_model: str = "large-v3-turbo"
    device: str = "auto"
    hf_token: Optional[str] = None
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    language: Optional[str] = None
    output_format: str = "txt"
    min_segment_duration: float = 0.3
    merge_gap: float = 1.0
    max_merged_duration: float = 30.0
    initial_prompt: Optional[str] = None
    speaker_map: Optional[Dict[str, str]] = None
    speaker_titles: Optional[Dict[str, str]] = None
    domain_terms: Optional[List[str]] = None
    correction_rules: Optional[Dict[str, str]] = None
    meeting_context: Optional[str] = None
    word_confidence_threshold: float = 0.10
    speaker_merge_gap: float = 0.8
    log_prob_threshold: Optional[float] = None
    compression_ratio_threshold: Optional[float] = None
    clustering_threshold: Optional[float] = None
    uncertain_threshold: float = 0.3
    min_gap_duration: float = 10.0
    enable_llm_correction: bool = True
    condition_on_previous_text: bool = True
    api_key: Optional[str] = None
    api_provider: Optional[str] = None
    progress_stall_timeout: float = 120.0

    def __post_init__(self):
        _validate_range(self.min_segment_duration, "min_segment_duration", 0)
        _validate_range(self.merge_gap, "merge_gap", 0)
        _validate_range(self.max_merged_duration, "max_merged_duration", 0.1)
        _validate_range(self.word_confidence_threshold, "word_confidence_threshold", 0.0, 1.0)
        _validate_range(self.uncertain_threshold, "uncertain_threshold", 0.0, 1.0)
        _validate_range(self.speaker_merge_gap, "speaker_merge_gap", 0)
        _validate_range(self.min_gap_duration, "min_gap_duration", 0)
        _validate_range(self.progress_stall_timeout, "progress_stall_timeout", 1.0)
        _validate_range(self.num_speakers, "num_speakers", 1)
        _validate_range(self.min_speakers, "min_speakers", 1)
        _validate_range(self.max_speakers, "max_speakers", 1)
        _validate_range(self.clustering_threshold, "clustering_threshold", 0.01, 0.99)
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format은 {OUTPUT_FORMATS} 중 하나여야 합니다. (입력값: {self.output_format})")


# --- 파라미터 그룹 (파라미터 폭발 방지용) ---

@dataclass
class TranscriptionParams:
    """전사 관련 파라미터 그룹."""

    language: Optional[str] = None
    initial_prompt: Optional[str] = None
    word_confidence_threshold: float = 0.10
    speaker_merge_gap: float = 0.8
    log_prob_threshold: Optional[float] = None
    compression_ratio_threshold: Optional[float] = None
    uncertain_threshold: float = 0.3
    condition_on_previous_text: bool = True
    hotwords: Optional[str] = None
    vad_filter: bool = True
    speaker_max_distance: float = 2.0


@dataclass
class LLMCorrectionParams:
    """LLM 교정 관련 파라미터 그룹."""

    domain_terms: Optional[List[str]] = None
    speaker_titles: Optional[Dict[str, str]] = None
    meeting_context: Optional[str] = None
    language: Optional[str] = None
    api_key: Optional[str] = None
    api_provider: Optional[str] = None


# --- 데이터 모델 ---

@dataclass
class DiarizedSegment:
    """화자분리 결과 단일 구간."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscribedSegment:
    """전사 완료된 단일 구간."""

    start: float
    end: float
    speaker: str
    text: str
    is_overlap: bool = False
    is_uncertain: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


# --- 교정 추적 (audit trail) ---

@dataclass
class CorrectionEntry:
    """단일 교정 기록."""

    stage: str          # "phonetic", "rule", "hotword", "llm"
    seg_index: int
    original_text: str
    corrected_text: str
    rule_applied: str = ""


@dataclass
class CorrectionLog:
    """교정 이력 추적기."""

    entries: List[CorrectionEntry] = field(default_factory=list)

    def add(self, stage, seg_index, original, corrected, rule=""):
        if original != corrected:
            self.entries.append(
                CorrectionEntry(stage, seg_index, original, corrected, rule)
            )

    def summary(self) -> Dict[str, int]:
        """단계별 교정 건수 요약."""
        counts = {}
        for e in self.entries:
            counts[e.stage] = counts.get(e.stage, 0) + 1
        return counts
