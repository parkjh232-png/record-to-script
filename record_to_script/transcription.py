"""음성 전사 - faster-whisper (CTranslate2) 기반 고속 전사."""

import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch

from .config import DEFAULT_SAMPLE_RATE, DiarizedSegment, TranscribedSegment, WHISPER_MODEL_MAP

logger = logging.getLogger(__name__)

# Whisper가 환각을 일으키기 쉬운 패턴들
_HALLUCINATION_PATTERNS = [
    "MBC 뉴스",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "자막 제공",
    "Thanks for watching",
    "Subscribe",
    "Thank you for watching",
    "Please subscribe",
    "좋아요와 구독",
    "다음 시간에 만나요",
    "오늘 영상은 여기까지입니다",
]

# Whisper 내부 토큰이 텍스트에 누출되는 패턴
_WHISPER_TOKEN_RE = re.compile(r"<\|[a-z]{2}\|>|<\|[a-z_]+\|>")

# 외국어 문자 범위 (한국어/영어가 아닌 문자 감지용)
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF]"    # 키릴 문자 (러시아어 등)
    r"|[\u3040-\u309F]"   # 히라가나
    r"|[\u30A0-\u30FF]"   # 가타카나
    r"|[\u4E00-\u9FFF]"   # CJK 한자
    r"|[\u0600-\u06FF]"   # 아랍 문자
    r"|[\u0E00-\u0E7F]"   # 태국 문자
    r"|[\u00C0-\u024F]{3,}"  # 연속 라틴 확장 문자 3개 이상
)


class Transcriber:
    """faster-whisper 기반 고속 음성 전사."""

    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cpu",
    ):
        from faster_whisper import WhisperModel

        # 사용자 친화적 이름을 HuggingFace 모델 ID로 변환
        resolved_name = WHISPER_MODEL_MAP.get(model_name, model_name)
        logger.info("faster-whisper 모델 로드 중: %s", resolved_name)

        # faster-whisper 디바이스 설정
        if device == "cuda":
            compute_type = "int8_float16"
            fw_device = "cuda"
        else:
            compute_type = "int8"
            fw_device = "cpu"

        self.model = WhisperModel(
            resolved_name,
            device=fw_device,
            compute_type=compute_type,
        )
        self.device = device
        logger.info(
            "faster-whisper: %s 사용 (compute: %s)",
            "GPU" if device == "cuda" else "CPU",
            compute_type,
        )

    def transcribe_full_audio(
        self,
        audio_path: Path,
        segments: List[DiarizedSegment],
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        word_confidence_threshold: float = 0.10,
        speaker_merge_gap: float = 0.8,
        log_prob_threshold: Optional[float] = None,
        compression_ratio_threshold: Optional[float] = None,
        uncertain_threshold: float = 0.3,
        vad_filter: bool = True,
        speaker_max_distance: float = 2.0,
        condition_on_previous_text: bool = True,
        hotwords: Optional[str] = None,
    ) -> Tuple[List[TranscribedSegment], List[Tuple[float, float]]]:
        """
        전체 오디오를 한 번에 전사한 후, 화자분리 결과와 매핑한다.

        Returns:
            (전사 세그먼트 리스트, 저신뢰 영역 리스트)
        """
        logger.info("전체 오디오 전사 시작 (faster-whisper)")

        if progress_callback:
            progress_callback("transcription", 0.0)

        # 한국어 최적화 VAD 파라미터
        if vad_filter:
            vad_params = dict(
                min_silence_duration_ms=300,
                speech_pad_ms=300,
                onset=0.35,
                offset=0.25,
            )
        else:
            vad_params = None

        transcribe_kwargs = dict(
            language=language,
            task="transcribe",
            initial_prompt=initial_prompt,
            condition_on_previous_text=condition_on_previous_text,
            word_timestamps=True,
            vad_filter=vad_filter,
            vad_parameters=vad_params,
            no_speech_threshold=0.5,
            log_prob_threshold=log_prob_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            hallucination_silence_threshold=1.5,
            repetition_penalty=1.2,
            prompt_reset_on_temperature=0.5,
        )

        # hotwords: 도메인 용어를 전사 엔진에 직접 전달
        if hotwords:
            transcribe_kwargs["hotwords"] = hotwords
            logger.info("Hotwords 설정: %s", hotwords[:100])

        whisper_segments, info = self.model.transcribe(
            str(audio_path),
            **transcribe_kwargs,
        )

        logger.info("감지된 언어: %s (확률: %.2f)", info.language, info.language_probability)

        # 전사 결과를 리스트로 수집
        transcribed_words = []
        low_conf_regions = []
        seg_list = list(whisper_segments)

        if progress_callback:
            progress_callback("transcription", 0.5)

        low_conf_count = 0
        for seg in seg_list:
            if seg.words:
                for word in seg.words:
                    if word.probability < word_confidence_threshold:
                        low_conf_count += 1
                        low_conf_regions.append((word.start, word.end))
                        logger.debug(
                            "저신뢰 단어 제거 (%.2f): '%s' @ %.1fs",
                            word.probability, word.word, word.start,
                        )
                        continue
                    transcribed_words.append({
                        "start": word.start,
                        "end": word.end,
                        "text": word.word,
                        "probability": word.probability,
                    })

        if low_conf_count > 0:
            logger.info("저신뢰 단어 %d개 제거됨 (threshold: %.2f)", low_conf_count, word_confidence_threshold)

        logger.info("전사 완료: %d개 단어", len(transcribed_words))

        if not transcribed_words:
            logger.warning("전사된 단어가 없습니다.")
            return [], low_conf_regions

        # 강제 정렬로 단어 타임스탬프 보정
        detected_lang = info.language if language is None else language
        transcribed_words = self._refine_timestamps(
            audio_path, transcribed_words, detected_lang,
        )

        # 화자분리 구간과 전사 단어를 매핑
        results = self._assign_speakers(
            transcribed_words, segments, speaker_merge_gap,
            uncertain_threshold=uncertain_threshold,
            speaker_max_distance=speaker_max_distance,
        )

        if progress_callback:
            progress_callback("transcription", 1.0)

        logger.info("화자 매핑 완료: %d개 구간", len(results))
        return results, low_conf_regions

    def _refine_timestamps(
        self,
        audio_path: Path,
        words: List[dict],
        language: str,
    ) -> List[dict]:
        """강제 정렬을 사용하여 단어 타임스탬프를 보정한다."""
        # 긴 오디오(10분 이상)는 forced alignment이 매우 느리므로 건너뜀
        if words:
            audio_duration = words[-1]["end"] - words[0]["start"]
            if audio_duration > 600:
                logger.info(
                    "오디오 길이 %.0f초 > 600초: 강제 정렬 건너뜀 (성능 이슈)",
                    audio_duration,
                )
                return words

        try:
            from .forced_alignment import ForcedAligner
            aligner = ForcedAligner(
                language=language,
                device=self.device,
            )
            if not aligner.available:
                return words

            refined = aligner.align_words(audio_path, words)
            aligner.release()
            logger.info("강제 정렬 완료: %d개 단어 타임스탬프 보정됨", len(refined))
            return refined
        except Exception as e:
            logger.warning("강제 정렬 실패, 원본 타임스탬프 유지: %s", e)
            return words

    def _assign_speakers(
        self,
        words: List[dict],
        diarized: List[DiarizedSegment],
        merge_gap: float = 0.8,
        uncertain_threshold: float = 0.3,
        speaker_max_distance: float = 2.0,
    ) -> List[TranscribedSegment]:
        """전사된 단어들을 화자분리 구간에 매핑한다."""
        if not words or not diarized:
            return []

        results = []

        # 각 단어의 중간점을 기준으로 화자를 할당
        for word in words:
            word_mid = (word["start"] + word["end"]) / 2
            word["speaker"] = self._find_speaker(word_mid, diarized, speaker_max_distance)

        # 연속된 같은 화자의 단어들을 하나의 구간으로 병합
        current_speaker = words[0]["speaker"]
        current_start = words[0]["start"]
        current_end = words[0]["end"]
        current_text_parts = [words[0]["text"]]
        current_probs = [words[0]["probability"]]

        for word in words[1:]:
            gap = word["start"] - current_end
            same_speaker = word["speaker"] == current_speaker

            if same_speaker and gap < merge_gap:
                current_end = word["end"]
                current_text_parts.append(word["text"])
                current_probs.append(word["probability"])
            else:
                # 현재 구간 저장
                text = "".join(current_text_parts).strip()
                text = self._clean_text(text)

                if text and current_speaker and not self._is_hallucination(text) and not self._is_foreign_script(text):
                    avg_prob = sum(current_probs) / len(current_probs) if current_probs else 1.0
                    results.append(TranscribedSegment(
                        start=current_start,
                        end=current_end,
                        speaker=current_speaker,
                        text=text,
                        is_uncertain=avg_prob < uncertain_threshold,
                    ))

                # 새 구간 시작
                current_speaker = word["speaker"]
                current_start = word["start"]
                current_end = word["end"]
                current_text_parts = [word["text"]]
                current_probs = [word["probability"]]

        # 마지막 구간 저장
        text = "".join(current_text_parts).strip()
        text = self._clean_text(text)
        if text and current_speaker and not self._is_hallucination(text) and not self._is_foreign_script(text):
            avg_prob = sum(current_probs) / len(current_probs) if current_probs else 1.0
            results.append(TranscribedSegment(
                start=current_start,
                end=current_end,
                speaker=current_speaker,
                text=text,
                is_uncertain=avg_prob < uncertain_threshold,
            ))

        return results

    @staticmethod
    def _find_speaker(
        time_point: float,
        segments: List[DiarizedSegment],
        max_distance: float = 2.0,
    ) -> Optional[str]:
        """주어진 시점에 해당하는 화자를 찾는다."""
        for seg in segments:
            if seg.start <= time_point <= seg.end:
                return seg.speaker
        # 정확히 겹치는 구간이 없으면 가장 가까운 구간의 화자
        min_dist = float("inf")
        closest_speaker = None
        for seg in segments:
            dist = min(abs(seg.start - time_point), abs(seg.end - time_point))
            if dist < min_dist:
                min_dist = dist
                closest_speaker = seg.speaker
        # max_distance 이상 떨어져 있으면 None
        if min_dist > max_distance:
            return None
        return closest_speaker

    @staticmethod
    def _clean_text(text: str) -> str:
        """Whisper 출력 텍스트를 정리한다."""
        text = _WHISPER_TOKEN_RE.sub("", text)
        cleaned = []
        for ch in text:
            cat = unicodedata.category(ch)
            if cat.startswith(("L", "N", "Z", "P")):
                cleaned.append(ch)
            elif cat.startswith("S") and ch in ".,!?·…-–—''\"\"":
                cleaned.append(ch)
            elif ch in " \t":
                cleaned.append(ch)
        text = "".join(cleaned).strip()
        text = re.sub(r"\s+", " ", text)
        return text

    @staticmethod
    def _is_hallucination(text: str) -> bool:
        """Whisper 환각 패턴을 감지한다."""
        for pattern in _HALLUCINATION_PATTERNS:
            if pattern in text:
                return True
        stripped = text.replace(" ", "")
        if len(stripped) >= 4 and len(set(stripped)) <= 2:
            return True
        words = text.split()
        if len(words) >= 4:
            word_counts = Counter(w.lower() for w in words)
            most_common_count = word_counts.most_common(1)[0][1]
            # 짧은 텍스트(~8단어)는 4회, 긴 텍스트는 50% 비율로 판단
            repeat_threshold = max(4, len(words) * 0.5)
            if most_common_count >= repeat_threshold:
                return True
        if len(stripped) <= 2 and not any(
            "\uAC00" <= ch <= "\uD7A3" for ch in stripped
        ):
            return True
        return False

    @staticmethod
    def _is_foreign_script(text: str) -> bool:
        """한국어/영어가 아닌 외국어 문자가 지배적인지 감지한다."""
        foreign_matches = _FOREIGN_SCRIPT_RE.findall(text)
        if not foreign_matches:
            return False
        total_chars = len(text.replace(" ", ""))
        if total_chars == 0:
            return False
        foreign_count = len("".join(foreign_matches))
        foreign_ratio = foreign_count / total_chars
        if foreign_ratio > 0.15:
            return True
        if foreign_count > 0 and total_chars <= 10:
            return True
        return False

    def release(self) -> None:
        """모델을 메모리에서 해제한다."""
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("faster-whisper 모델 해제 완료")
