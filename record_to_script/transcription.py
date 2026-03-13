"""음성 전사 - faster-whisper (CTranslate2) 기반 고속 전사."""

import logging
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch

from .config import DEFAULT_SAMPLE_RATE, DiarizedSegment, TranscribedSegment, TranscriptionParams, WHISPER_MODEL_MAP
from .utils import find_nearest_speaker, log_fallback

# 긴 오디오 분할 기준 (초) - 30분
_CHUNK_DURATION_SEC = 1800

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

# 환각 감지용 정규식: 같은 글자 5회+ 연속, 같은 음절(2~3자) 5회+ 반복
_HALLUCINATION_CHAR_RE = re.compile(r"(.)\1{4,}")
_HALLUCINATION_SYLLABLE_RE = re.compile(r"(.{2,3})\1{4,}")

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
        params: TranscriptionParams = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        # 개별 파라미터는 하위호환용 (params 미지정 시 사용)
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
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
        # params 객체가 있으면 개별 파라미터를 덮어씀
        if params is not None:
            language = params.language
            initial_prompt = params.initial_prompt
            word_confidence_threshold = params.word_confidence_threshold
            speaker_merge_gap = params.speaker_merge_gap
            log_prob_threshold = params.log_prob_threshold
            compression_ratio_threshold = params.compression_ratio_threshold
            uncertain_threshold = params.uncertain_threshold
            vad_filter = params.vad_filter
            speaker_max_distance = params.speaker_max_distance
            condition_on_previous_text = params.condition_on_previous_text
            hotwords = params.hotwords

        logger.info("전체 오디오 전사 시작 (faster-whisper)")

        if progress_callback:
            progress_callback("transcription", 0.0)

        # 오디오 길이 확인 - 긴 오디오는 청크로 분할
        audio_duration = self._get_wav_duration(audio_path)
        if audio_duration > _CHUNK_DURATION_SEC:
            logger.info(
                "긴 오디오 감지 (%.1f분) - %d초 단위로 분할 전사",
                audio_duration / 60, _CHUNK_DURATION_SEC,
            )
            transcribed_words, low_conf_regions, detected_lang = self._transcribe_chunked(
                audio_path=audio_path,
                audio_duration=audio_duration,
                language=language,
                initial_prompt=initial_prompt,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=vad_filter,
                log_prob_threshold=log_prob_threshold,
                compression_ratio_threshold=compression_ratio_threshold,
                word_confidence_threshold=word_confidence_threshold,
                hotwords=hotwords,
                progress_callback=progress_callback,
            )
        else:
            transcribed_words, low_conf_regions, detected_lang = self._transcribe_single(
                audio_path=audio_path,
                language=language,
                initial_prompt=initial_prompt,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=vad_filter,
                log_prob_threshold=log_prob_threshold,
                compression_ratio_threshold=compression_ratio_threshold,
                word_confidence_threshold=word_confidence_threshold,
                hotwords=hotwords,
                progress_callback=progress_callback,
            )

        logger.info("전사 완료: %d개 단어", len(transcribed_words))

        if not transcribed_words:
            logger.warning("전사된 단어가 없습니다.")
            return [], low_conf_regions

        # 강제 정렬로 단어 타임스탬프 보정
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

    @staticmethod
    def _get_wav_duration(audio_path: Path) -> float:
        """WAV 파일의 길이를 초 단위로 반환한다."""
        try:
            with wave.open(str(audio_path), "r") as wf:
                return wf.getnframes() / wf.getframerate()
        except Exception:
            # WAV가 아닌 경우 0 반환 → 분할하지 않음
            return 0.0

    def _transcribe_single(
        self,
        audio_path: Path,
        language: Optional[str],
        initial_prompt: Optional[str],
        condition_on_previous_text: bool,
        vad_filter: bool,
        log_prob_threshold: Optional[float],
        compression_ratio_threshold: Optional[float],
        word_confidence_threshold: float,
        hotwords: Optional[str],
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[List[dict], List[Tuple[float, float]], str]:
        """단일 오디오 파일을 전사한다 (분할 없음).

        Returns:
            (단어 리스트, 저신뢰 영역 리스트, 감지된 언어 코드)
        """
        transcribe_kwargs = self._build_transcribe_kwargs(
            language, initial_prompt, condition_on_previous_text,
            vad_filter, log_prob_threshold, compression_ratio_threshold, hotwords,
        )

        whisper_segments, info = self.model.transcribe(
            str(audio_path), **transcribe_kwargs,
        )
        detected_language = info.language
        logger.info("감지된 언어: %s (확률: %.2f)", info.language, info.language_probability)

        words, low_conf = self._collect_words(
            whisper_segments, word_confidence_threshold, progress_callback,
        )
        return words, low_conf, detected_language

    def _transcribe_chunked(
        self,
        audio_path: Path,
        audio_duration: float,
        language: Optional[str],
        initial_prompt: Optional[str],
        condition_on_previous_text: bool,
        vad_filter: bool,
        log_prob_threshold: Optional[float],
        compression_ratio_threshold: Optional[float],
        word_confidence_threshold: float,
        hotwords: Optional[str],
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[List[dict], List[Tuple[float, float]], str]:
        """긴 오디오를 청크로 분할하여 전사한다.

        Returns:
            (단어 리스트, 저신뢰 영역 리스트, 감지된 언어 코드)
        """
        from .preprocessing import check_ffmpeg
        ffmpeg_path = check_ffmpeg()

        # 청크 분할
        chunk_overlap = 5  # 5초 오버랩 (경계 단어 누락 방지)
        chunk_starts = []
        t = 0.0
        while t < audio_duration:
            chunk_starts.append(t)
            t += _CHUNK_DURATION_SEC

        num_chunks = len(chunk_starts)
        logger.info("총 %d개 청크로 분할 (각 %.0f분, 오버랩 %ds)", num_chunks, _CHUNK_DURATION_SEC / 60, chunk_overlap)

        all_words = []
        all_low_conf = []
        detected_language = language or "ko"
        transcribe_kwargs = self._build_transcribe_kwargs(
            language, initial_prompt, condition_on_previous_text,
            vad_filter, log_prob_threshold, compression_ratio_threshold, hotwords,
        )

        tmpdir = tempfile.mkdtemp(prefix="rts_chunks_")

        try:
            for i, start_sec in enumerate(chunk_starts):
                # 실제 청크 길이 (오버랩 포함)
                end_sec = min(start_sec + _CHUNK_DURATION_SEC + chunk_overlap, audio_duration)
                chunk_path = Path(tmpdir) / f"chunk_{i:03d}.wav"

                # FFmpeg로 청크 추출
                cmd = [
                    ffmpeg_path, "-y",
                    "-i", str(audio_path),
                    "-ss", str(start_sec),
                    "-to", str(end_sec),
                    "-ac", "1", "-ar", "16000",
                    "-sample_fmt", "s16",
                    str(chunk_path),
                ]
                result = subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120,
                )
                if result.returncode != 0:
                    stderr_msg = result.stderr.decode("utf-8", errors="replace")[:200]
                    logger.warning("청크 %d FFmpeg 실패 (rc=%d): %s", i, result.returncode, stderr_msg)
                    continue

                if not chunk_path.exists():
                    logger.warning("청크 %d 생성 실패, 건너뜀", i)
                    continue

                logger.info(
                    "청크 %d/%d 전사 중 (%.1f분 ~ %.1f분)",
                    i + 1, num_chunks, start_sec / 60, end_sec / 60,
                )

                # 청크 전사
                whisper_segments, info = self.model.transcribe(
                    str(chunk_path), **transcribe_kwargs,
                )

                if i == 0:
                    detected_language = info.language
                    logger.info("감지된 언어: %s (확률: %.2f)", info.language, info.language_probability)

                words, low_conf = self._collect_words(
                    whisper_segments, word_confidence_threshold, progress_callback=None,
                )

                # 타임스탬프 오프셋 적용
                for w in words:
                    w["start"] += start_sec
                    w["end"] += start_sec
                for j in range(len(low_conf)):
                    low_conf[j] = (low_conf[j][0] + start_sec, low_conf[j][1] + start_sec)

                # 오버랩 영역의 중복 단어 제거
                if i > 0 and all_words:
                    overlap_midpoint = start_sec + chunk_overlap / 2
                    # 이전 청크에서 오버랩 중간 이후 단어 제거
                    all_words = [w for w in all_words if w["start"] < overlap_midpoint]
                    # 새 청크에서 오버랩 중간 이전 단어 제거
                    words = [w for w in words if w["start"] >= overlap_midpoint]

                all_words.extend(words)
                all_low_conf.extend(low_conf)

                if progress_callback:
                    progress_callback("transcription", (i + 1) / num_chunks * 0.8)

                # 청크 파일 정리
                chunk_path.unlink(missing_ok=True)

        finally:
            # 임시 디렉토리 정리
            shutil.rmtree(tmpdir, ignore_errors=True)

        # 타임스탬프 기준으로 정렬
        all_words.sort(key=lambda w: w["start"])

        return all_words, all_low_conf, detected_language

    def _build_transcribe_kwargs(
        self,
        language: Optional[str],
        initial_prompt: Optional[str],
        condition_on_previous_text: bool,
        vad_filter: bool,
        log_prob_threshold: Optional[float],
        compression_ratio_threshold: Optional[float],
        hotwords: Optional[str],
    ) -> dict:
        """faster-whisper transcribe 파라미터를 구축한다."""
        if vad_filter:
            vad_params = dict(
                min_silence_duration_ms=300,
                speech_pad_ms=300,
                onset=0.35,
                offset=0.25,
            )
        else:
            vad_params = None

        kwargs = dict(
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

        if hotwords:
            kwargs["hotwords"] = hotwords
            logger.info("Hotwords 설정: %s", hotwords[:100])

        return kwargs

    def _collect_words(
        self,
        whisper_segments,
        word_confidence_threshold: float,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[List[dict], List[Tuple[float, float]]]:
        """whisper 세그먼트에서 단어를 수집한다."""
        transcribed_words = []
        low_conf_regions = []

        # 세그먼트를 하나씩 소비하며 개별 오류를 처리
        # faster-whisper의 generator는 특정 세그먼트에서 오류를 발생시킬 수 있음
        # (예: "The maximum decoding length must be > 0")
        seg_list = []
        seg_iter = iter(whisper_segments)
        while True:
            try:
                seg = next(seg_iter)
                seg_list.append(seg)
            except StopIteration:
                break
            except (ValueError, RuntimeError) as e:
                logger.warning("Whisper 세그먼트 전사 중 오류 (건너뜀): %s", e)
                continue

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

        return transcribed_words, low_conf_regions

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
            log_fallback(logger, "강제 정렬", e)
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
            word["speaker"] = find_nearest_speaker(word_mid, diarized, max_distance=speaker_max_distance)

        def _try_append_segment(start, end, speaker, text_parts, probs):
            """구간을 검증하고 결과 리스트에 추가한다."""
            text = "".join(text_parts).strip()
            text = self._clean_text(text)
            if not text or not speaker or self._is_hallucination(text) or self._is_foreign_script(text):
                return
            seg_dur = end - start
            if seg_dur > 0:
                cps = len(text.replace(" ", "")) / seg_dur
                if cps > 20:
                    logger.warning(
                        "비정상 발화속도 (%.1f자/초), 환각 제거: '%s'",
                        cps, text[:50],
                    )
                    return
            avg_prob = sum(probs) / len(probs) if probs else 1.0
            results.append(TranscribedSegment(
                start=start,
                end=end,
                speaker=speaker,
                text=text,
                is_uncertain=avg_prob < uncertain_threshold,
            ))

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
                _try_append_segment(
                    current_start, current_end, current_speaker,
                    current_text_parts, current_probs,
                )
                # 새 구간 시작
                current_speaker = word["speaker"]
                current_start = word["start"]
                current_end = word["end"]
                current_text_parts = [word["text"]]
                current_probs = [word["probability"]]

        # 마지막 구간 저장
        _try_append_segment(
            current_start, current_end, current_speaker,
            current_text_parts, current_probs,
        )

        return results

    @staticmethod
    def _clean_text(text: str) -> str:
        """Whisper 출력 텍스트를 정리한다."""
        text = _WHISPER_TOKEN_RE.sub("", text)
        cleaned = []
        for ch in text:
            cat = unicodedata.category(ch)
            if cat.startswith(("L", "N", "Z", "P")):
                cleaned.append(ch)
            elif cat.startswith("S") and ch in "·…–—":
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

        # 같은 글자 5회+ 연속 반복 (예: 하하하하하, ㅋㅋㅋㅋㅋ)
        if _HALLUCINATION_CHAR_RE.search(stripped):
            return True

        # 같은 음절(2~3자) 패턴 5회+ 반복 (예: 아니아니아니아니아니)
        if _HALLUCINATION_SYLLABLE_RE.search(stripped):
            return True

        words = text.split()
        if len(words) >= 4:
            word_counts = Counter(w.lower() for w in words)
            most_common_count = word_counts.most_common(1)[0][1]
            # 짧은 텍스트(~8단어)는 4회, 긴 텍스트는 50% 비율로 판단
            repeat_threshold = max(4, len(words) * 0.5)
            if most_common_count >= repeat_threshold:
                return True

        # 단일 글자가 전체 텍스트의 70% 이상 차지
        if len(stripped) >= 4:
            char_counts = Counter(stripped)
            _, top_count = char_counts.most_common(1)[0]
            if top_count / len(stripped) >= 0.7:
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
