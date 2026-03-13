"""화자 분리 - pyannote-audio 래퍼."""

import logging
import os
from pathlib import Path
from typing import Callable, List, Optional

import torch

from .config import DiarizedSegment

logger = logging.getLogger(__name__)


def _resolve_hf_token(hf_token: Optional[str] = None) -> str:
    """HuggingFace 토큰을 확인한다."""
    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError(
            "HuggingFace 토큰이 필요합니다.\n"
            "1. https://huggingface.co/settings/tokens 에서 토큰 발급\n"
            "2. https://huggingface.co/pyannote/speaker-diarization-3.1 에서 모델 이용 동의\n"
            "3. --hf-token 옵션 또는 HF_TOKEN 환경변수로 전달"
        )
    return token


class Diarizer:
    """pyannote-audio 기반 화자분리 수행."""

    def __init__(
        self,
        hf_token: Optional[str] = None,
        device: str = "cpu",
        clustering_threshold: Optional[float] = None,
    ):
        from pyannote.audio import Pipeline

        token = _resolve_hf_token(hf_token)
        logger.info("pyannote 화자분리 모델 로드 중...")

        # pyannote 3.x/4.x 호환: from_pretrained 시그니처 검사
        import inspect
        sig = inspect.signature(Pipeline.from_pretrained)
        if "use_auth_token" in sig.parameters:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token,
            )
        else:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=token,
            )

        # 클러스터링 임계값 튜닝 (화자 분리 세밀도 조절)
        if clustering_threshold is not None:
            try:
                params = self.pipeline.parameters(instantiated=True)
                if "clustering" in params and "threshold" in params["clustering"]:
                    params["clustering"]["threshold"] = clustering_threshold
                    self.pipeline.instantiate(params)
                    logger.info("클러스터링 임계값 설정: %.3f", clustering_threshold)
                else:
                    logger.warning("클러스터링 임계값 파라미터를 찾을 수 없습니다. 기본값 사용.")
            except Exception as e:
                logger.warning("클러스터링 임계값 설정 실패: %s. 기본값 사용.", e)

        if device == "cuda" and torch.cuda.is_available():
            self.pipeline.to(torch.device("cuda"))
            logger.info("pyannote: GPU 사용")
        else:
            logger.info("pyannote: CPU 사용")

    def diarize(
        self,
        audio_path: Path,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> List[DiarizedSegment]:
        """
        화자 분리를 수행한다.

        Args:
            audio_path: 전처리된 WAV 파일 경로
            num_speakers: 정확한 화자 수 (선택)
            min_speakers: 최소 화자 수 (선택)
            max_speakers: 최대 화자 수 (선택)
            progress_callback: 진행률 콜백 (stage, percentage)

        Returns:
            시간순 정렬된 DiarizedSegment 리스트
        """
        logger.info("화자 분리 시작...")

        kwargs = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        # 진행률 훅 설정
        hook = None
        try:
            from pyannote.audio.pipelines.utils.hook import ProgressHook

            if progress_callback:

                class _Hook(ProgressHook):
                    def __call__(self, step_name, step_artifact, file=None, total=None, completed=None):
                        try:
                            if total and completed:
                                pct = completed / total
                                progress_callback(f"diarization: {step_name}", pct)
                        except Exception as exc:
                            logger.debug("Progress callback 오류 (무시): %s", exc)
                        return super().__call__(step_name, step_artifact, file, total, completed)

                hook = _Hook()
        except ImportError:
            pass

        if hook:
            with hook:
                annotation = self.pipeline(str(audio_path), **kwargs)
        else:
            annotation = self.pipeline(str(audio_path), **kwargs)

        # 결과 변환
        segments = []
        for segment, _track, label in annotation.itertracks(yield_label=True):
            segments.append(
                DiarizedSegment(
                    start=segment.start,
                    end=segment.end,
                    speaker=label,
                )
            )

        segments.sort(key=lambda s: s.start)

        unique_speakers = set(s.speaker for s in segments)
        logger.info(
            "화자 분리 완료: %d개 구간, %d명 화자 감지",
            len(segments),
            len(unique_speakers),
        )

        return segments

    def release(self) -> None:
        """모델을 메모리에서 해제한다."""
        del self.pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("pyannote 모델 해제 완료")
