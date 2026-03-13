"""강제 정렬(Forced Alignment) - wav2vec2 기반 정밀 단어 타임스탬프."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchaudio

from .config import DEFAULT_SAMPLE_RATE

logger = logging.getLogger(__name__)

# 언어별 기본 정렬 모델 (HuggingFace)
_DEFAULT_ALIGN_MODELS = {
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
    "en": "WAV2VEC2_ASR_BASE_960H",  # torchaudio 번들
    "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
}


def _load_torchaudio_model(device: str):
    """torchaudio 내장 영어 모델 로드."""
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device)
    model.eval()
    return model, bundle.sample_rate


def _load_hf_model(model_name: str, device: str):
    """HuggingFace wav2vec2 모델 로드."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()

    # blank/pad token index 확인 (CTC 정렬 시 사용)
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0

    return model, processor, pad_token_id


class ForcedAligner:
    """wav2vec2 기반 강제 정렬기."""

    def __init__(
        self,
        language: str = "ko",
        device: str = "cpu",
        model_name: Optional[str] = None,
    ):
        self.device = device
        self.language = language
        self.model = None
        self.processor = None
        self._backend = None
        self._model_sr = DEFAULT_SAMPLE_RATE
        self._blank_id = 0  # CTC blank token index
        self.available = False

        if model_name is None:
            model_name = _DEFAULT_ALIGN_MODELS.get(language)
        if model_name is None:
            logger.warning(
                "언어 '%s'에 대한 정렬 모델 없음. 강제 정렬 건너뜀.", language,
            )
            return

        logger.info("강제 정렬 모델 로드: %s", model_name)

        if model_name.startswith("WAV2VEC2"):
            self._backend = "torchaudio"
            self.model, self._model_sr = _load_torchaudio_model(device)
            self._blank_id = 0  # torchaudio WAV2VEC2 번들은 항상 0
        else:
            self._backend = "hf"
            self.model, self.processor, self._blank_id = _load_hf_model(model_name, device)

        self.available = True
        logger.info("강제 정렬 모델 로드 완료 (backend: %s)", self._backend)

    def align_words(
        self,
        audio_path: Path,
        words: List[Dict],
    ) -> List[Dict]:
        """
        전사된 단어 리스트의 타임스탬프를 강제 정렬로 보정한다.

        Args:
            audio_path: WAV 파일 경로
            words: [{"start": float, "end": float, "text": str, "probability": float}, ...]

        Returns:
            타임스탬프가 보정된 단어 리스트
        """
        if not self.available or not words:
            return words

        try:
            waveform, sr = torchaudio.load(str(audio_path))
            if sr != self._model_sr:
                waveform = torchaudio.functional.resample(waveform, sr, self._model_sr)

            # 모노 변환
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            waveform = waveform.to(self.device)

            # 백엔드별로 emission 텐서를 얻고, 공통 정렬 로직 적용
            emission = self._get_emission(waveform)
            audio_duration = waveform.shape[1] / self._model_sr
            return self._align_from_emission(emission, words, audio_duration, self._blank_id)

        except Exception as e:
            logger.warning("강제 정렬 실패, 원본 타임스탬프 유지: %s", e)
            return words

    def _get_emission(self, waveform: torch.Tensor) -> torch.Tensor:
        """백엔드별 CTC emission 텐서를 반환한다."""
        with torch.no_grad():
            if self._backend == "hf":
                inputs = self.processor(
                    waveform.squeeze(0).cpu().numpy(),
                    sampling_rate=self._model_sr,
                    return_tensors="pt",
                    padding=True,
                )
                input_values = inputs.input_values.to(self.device)
                logits = self.model(input_values).logits
            else:
                logits, _ = self.model(waveform)

        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        return log_probs.squeeze(0).cpu()

    @staticmethod
    def _align_from_emission(
        emission: torch.Tensor,
        words: List[Dict],
        audio_duration: float,
        blank_id: int = 0,
    ) -> List[Dict]:
        """CTC emission에서 각 단어의 정밀 타임스탬프를 추출한다."""
        total_frames = emission.shape[0]
        if total_frames == 0 or audio_duration <= 0:
            return words

        n_classes = emission.shape[1]

        aligned_words = []
        for word in words:
            start_frame = int(word["start"] / audio_duration * total_frames)
            end_frame = int(word["end"] / audio_duration * total_frames)

            margin = max(5, int(0.15 * (end_frame - start_frame + 1)))
            search_start = max(0, start_frame - margin)
            search_end = min(total_frames, end_frame + margin)

            if search_start >= search_end:
                aligned_words.append(word)
                continue

            segment_emission = emission[search_start:search_end]
            # blank token을 제외한 non-blank 확률 계산
            non_blank_indices = [i for i in range(n_classes) if i != blank_id]
            non_blank_probs = segment_emission[:, non_blank_indices].max(dim=1).values

            if len(non_blank_probs) == 0:
                aligned_words.append(word)
                continue

            threshold = non_blank_probs.mean()
            active_indices = torch.where(non_blank_probs > threshold)[0]

            if len(active_indices) == 0:
                aligned_words.append(word)
                continue

            refined_start = (search_start + active_indices[0].item()) / total_frames * audio_duration
            refined_end = (search_start + active_indices[-1].item()) / total_frames * audio_duration

            if (abs(refined_start - word["start"]) > 2.0 or
                    abs(refined_end - word["end"]) > 2.0):
                aligned_words.append(word)
                continue

            aligned_words.append({
                **word,
                "start": refined_start,
                "end": max(refined_end, refined_start + 0.05),
            })

        return aligned_words

    def release(self):
        """모델 메모리 해제."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.available = False
        logger.info("강제 정렬 모델 해제 완료")
