"""Record to Script - 회의 녹취록 화자분리 스크립트화 도구"""

__version__ = "0.5.0"

from .config import PipelineConfig, TranscriptionParams
from .pipeline import TranscriptionPipeline

__all__ = [
    "PipelineConfig",
    "TranscriptionParams",
    "TranscriptionPipeline",
    "__version__",
]
