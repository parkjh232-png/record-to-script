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
    labels = bundle.get_labels()
    label_dict = {c: i for i, c in enumerate(labels)}
    return model, label_dict, bundle.sample_rate


def _load_hf_model(model_name: str, device: str):
    """HuggingFace wav2vec2 모델 로드."""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    label_dict = {v: k for k, v in vocab.items()}
    # 역매핑: label index → character
    label_dict_inv = vocab  # char → index

    return model, processor, label_dict_inv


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

        if model_name is None:
            model_name = _DEFAULT_ALIGN_MODELS.get(language)
        if model_name is None:
            logger.warning(
                "언어 '%s'에 대한 정렬 모델 없음. 강제 정렬 건너뜀.", language,
            )
            self.available = False
            return

        logger.info("강제 정렬 모델 로드: %s", model_name)

        if model_name.startswith("WAV2VEC2"):
            self._backend = "torchaudio"
            self.model, self.label_dict, self._model_sr = _load_torchaudio_model(device)
        else:
            self._backend = "hf"
            self.model, self.processor, self.vocab = _load_hf_model(model_name, device)
            self._model_sr = DEFAULT_SAMPLE_RATE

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

            if self._backend == "hf":
                return self._align_hf(waveform, words)
            else:
                return self._align_torchaudio(waveform, words)

        except Exception as e:
            logger.warning("강제 정렬 실패, 원본 타임스탬프 유지: %s", e)
            return words

    def _align_hf(self, waveform: torch.Tensor, words: List[Dict]) -> List[Dict]:
        """HuggingFace 모델로 정렬."""
        # CTC 출력 얻기
        with torch.no_grad():
            inputs = self.processor(
                waveform.squeeze(0).cpu().numpy(),
                sampling_rate=self._model_sr,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs.input_values.to(self.device)
            logits = self.model(input_values).logits

        # log softmax
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        emission = log_probs.squeeze(0).cpu()

        total_frames = emission.shape[0]
        audio_duration = waveform.shape[1] / self._model_sr

        # 각 단어의 대략적 위치에서 CTC 피크를 찾아 정밀 타임스탬프 보정
        aligned_words = []
        for word in words:
            # Whisper 타임스탬프를 프레임 인덱스로 변환
            start_frame = int(word["start"] / audio_duration * total_frames)
            end_frame = int(word["end"] / audio_duration * total_frames)

            # 검색 범위 확장 (전후 여유)
            margin = max(5, int(0.15 * (end_frame - start_frame + 1)))
            search_start = max(0, start_frame - margin)
            search_end = min(total_frames, end_frame + margin)

            if search_start >= search_end:
                aligned_words.append(word)
                continue

            # 해당 구간에서 활성 확률이 높은 영역 찾기
            # blank token(보통 0번)이 아닌 토큰의 최대 확률 합
            segment_emission = emission[search_start:search_end]
            # blank이 아닌 모든 토큰의 확률 합
            non_blank_probs = segment_emission[:, 1:].max(dim=1).values

            if len(non_blank_probs) == 0:
                aligned_words.append(word)
                continue

            # 활성 구간 탐지 (threshold 기반)
            threshold = non_blank_probs.mean()
            active_mask = non_blank_probs > threshold

            active_indices = torch.where(active_mask)[0]
            if len(active_indices) == 0:
                aligned_words.append(word)
                continue

            # 보정된 타임스탬프
            refined_start_frame = search_start + active_indices[0].item()
            refined_end_frame = search_start + active_indices[-1].item()

            refined_start = refined_start_frame / total_frames * audio_duration
            refined_end = refined_end_frame / total_frames * audio_duration

            # 원본과 너무 다르면 (2초 이상 차이) 원본 유지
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

    def _align_torchaudio(self, waveform: torch.Tensor, words: List[Dict]) -> List[Dict]:
        """torchaudio 모델로 정렬 (영어 전용)."""
        with torch.no_grad():
            emission, _ = self.model(waveform)

        log_probs = torch.nn.functional.log_softmax(emission, dim=-1)
        emission_np = log_probs.squeeze(0).cpu()

        total_frames = emission_np.shape[0]
        audio_duration = waveform.shape[1] / self._model_sr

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

            segment_emission = emission_np[search_start:search_end]
            non_blank_probs = segment_emission[:, 1:].max(dim=1).values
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
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "processor"):
            del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("강제 정렬 모델 해제 완료")
