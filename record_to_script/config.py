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
    speaker_titles: Optional[Dict[str, str]] = None  # 화자별 직책 (예: {"이준수": "팀장"})
    domain_terms: Optional[List[str]] = None
    correction_rules: Optional[Dict[str, str]] = None
    meeting_context: Optional[str] = None  # 회의 주제/맥락 한줄 설명
    word_confidence_threshold: float = 0.10
    speaker_merge_gap: float = 0.8
    log_prob_threshold: Optional[float] = None
    compression_ratio_threshold: Optional[float] = None
    clustering_threshold: Optional[float] = None
    uncertain_threshold: float = 0.3
    # LLM 후교정 옵션
    enable_llm_correction: bool = True
    condition_on_previous_text: bool = True
    # API 키 (런타임 입력 시 사용, 환경변수보다 우선)
    api_key: Optional[str] = None
    api_provider: Optional[str] = None  # "anthropic" or "openai"
    # 진행률 멈춤 감지 타임아웃 (초)
    progress_stall_timeout: float = 120.0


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
