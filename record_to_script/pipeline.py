"""파이프라인 오케스트레이터 - 전체 처리 흐름을 관리한다."""

import logging
import math
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import torch

from .alignment import (
    cleanup_transcriptions,
    filter_short_segments,
    handle_overlapping_segments,
    mark_overlapping_transcriptions,
    merge_consecutive_segments,
    merge_minor_speakers,
    remove_hotword_hallucinations,
    remove_repeated_segments,
)
from .config import PipelineConfig, TranscribedSegment, TranscriptionParams, DiarizedSegment, CorrectionLog
from .formatting import assign_speaker_names, format_transcript
from .llm_correction import correct_with_llm
from .utils import find_nearest_speaker
from .postcorrection import (
    apply_corrections,
    build_correction_map,
    build_enhanced_prompt,
    generate_phonetic_corrections,
)
from .preprocessing import check_ffmpeg, get_audio_duration, preprocess_audio, preprocess_audio_for_diarization

logger = logging.getLogger(__name__)


class StallWatchdog:
    """파이프라인 단계별 진행 막힘을 감지하는 워치독.

    각 단계의 진행률(progress)이 일정 시간 동안 변하지 않으면
    막힘으로 판단하고 콜백을 호출한다.
    """

    def __init__(
        self,
        stall_timeout: float = 120.0,
        on_stall: Optional[Callable[[str, str], None]] = None,
    ):
        self._stall_timeout = stall_timeout
        self._on_stall = on_stall  # callback(stage, diagnosis)
        self._current_stage: str = ""
        self._last_progress: float = -1.0
        self._last_progress_time: float = 0.0
        self._stage_start_time: float = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stall_reported_for: Optional[str] = None

    def start(self):
        self._last_progress_time = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def update(self, stage: str, progress: float):
        with self._lock:
            now = time.time()
            if stage != self._current_stage:
                self._current_stage = stage
                self._stage_start_time = now
                self._stall_reported_for = None
            if progress != self._last_progress:
                self._last_progress = progress
                self._last_progress_time = now

    def _monitor(self):
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=10)
            if self._stop_event.is_set():
                break

            with self._lock:
                stage = self._current_stage
                elapsed_since_progress = time.time() - self._last_progress_time
                stall_key = f"{stage}_{self._last_progress}"
                should_report = (
                    stage
                    and elapsed_since_progress > self._stall_timeout
                    and self._stall_reported_for != stall_key
                )
                if should_report:
                    self._stall_reported_for = stall_key

            if not should_report:
                continue

            diagnosis = self._diagnose_stall(stage, elapsed_since_progress)
            if self._on_stall:
                self._on_stall(stage, diagnosis)

    @staticmethod
    def _diagnose_stall(stage: str, elapsed: float) -> str:
        """막힘 원인을 분석하여 진단 메시지를 반환한다."""
        diagnoses = {
            "preprocessing": (
                f"전처리 단계가 {elapsed:.0f}초 동안 멈춰 있습니다.\n"
                "가능한 원인:\n"
                "  - FFmpeg 변환이 매우 큰 파일을 처리 중일 수 있습니다\n"
                "  - 오디오 파일이 손상되었을 수 있습니다\n"
                "  - 디스크 공간이 부족할 수 있습니다"
            ),
            "diarization": (
                f"화자 분리 단계가 {elapsed:.0f}초 동안 멈춰 있습니다.\n"
                "가능한 원인:\n"
                "  - pyannote 모델 다운로드가 진행 중일 수 있습니다 (최초 실행 시)\n"
                "  - HuggingFace 토큰이 올바르지 않을 수 있습니다\n"
                "  - GPU 메모리 부족으로 처리가 지연될 수 있습니다\n"
                "  - 긴 오디오 파일의 경우 화자 분리에 시간이 오래 걸릴 수 있습니다"
            ),
            "transcription": (
                f"전사 단계가 {elapsed:.0f}초 동안 멈춰 있습니다.\n"
                "가능한 원인:\n"
                "  - Whisper 모델 다운로드가 진행 중일 수 있습니다 (최초 실행 시)\n"
                "  - GPU 메모리 부족으로 CPU 전환이 필요할 수 있습니다\n"
                "  - 매우 긴 오디오 파일을 처리 중일 수 있습니다"
            ),
            "llm_correction": (
                f"LLM 교정 단계가 {elapsed:.0f}초 동안 멈춰 있습니다.\n"
                "가능한 원인:\n"
                "  - API 호출이 타임아웃되었을 수 있습니다\n"
                "  - API 키가 유효하지 않거나 할당량(quota)을 초과했을 수 있습니다\n"
                "  - 네트워크 연결 문제가 있을 수 있습니다"
            ),
        }
        # stage 이름에서 base stage 추출 (예: "diarization: segmentation" → "diarization")
        base_stage = stage.split(":")[0].strip()
        return diagnoses.get(
            base_stage,
            f"'{stage}' 단계가 {elapsed:.0f}초 동안 멈춰 있습니다. 시스템 리소스를 확인해주세요."
        )


def resolve_device(device: str) -> str:
    """디바이스 설정을 확인한다."""
    if device == "auto":
        if torch.cuda.is_available():
            logger.info("CUDA GPU 감지됨: %s", torch.cuda.get_device_name(0))
            return "cuda"
        else:
            logger.info("GPU 없음, CPU 모드로 실행")
            return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA를 사용할 수 없습니다. CPU로 전환합니다.")
        return "cpu"
    return device


class TranscriptionPipeline:
    """회의 녹취록 전사 파이프라인."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self._watchdog: Optional[StallWatchdog] = None

    def run(
        self,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        stall_callback: Optional[Callable[[str, str], None]] = None,
    ) -> str:
        """
        전체 파이프라인을 실행한다.

        Args:
            progress_callback: 진행률 콜백 (stage_name, percentage 0.0-1.0)
            stall_callback: 막힘 감지 콜백 (stage_name, diagnosis_message)

        Returns:
            포맷팅된 트랜스크립트 문자열
        """
        # 워치독 시작
        self._watchdog = StallWatchdog(
            stall_timeout=self.config.progress_stall_timeout,
            on_stall=stall_callback,
        )
        self._watchdog.start()

        # 진행률 보고를 워치독과 연동
        original_callback = progress_callback

        def _tracked_progress(stage: str, pct: float):
            self._watchdog.update(stage, pct)
            if original_callback:
                original_callback(stage, pct)

        progress_callback = _tracked_progress

        tmp_dir = None
        try:
            tmp_dir = Path(tempfile.mkdtemp(prefix="record_to_script_"))

            # 1. 전처리 (전사용 + 화자분리용 별도 생성)
            self._report(progress_callback, "preprocessing", 0.0)
            wav_path = preprocess_audio(self.config.audio_path, tmp_dir)
            wav_path_diar = preprocess_audio_for_diarization(
                self.config.audio_path, tmp_dir
            )
            duration = get_audio_duration(wav_path)
            self._report(progress_callback, "preprocessing", 1.0)
            logger.info("오디오 길이: %.1f분", duration / 60)

            # 2. 화자 분리 (공격적 정규화된 오디오 사용)
            self._report(progress_callback, "diarization", 0.0)
            diarized = self._run_diarization(wav_path_diar, progress_callback)
            self._report(progress_callback, "diarization", 1.0)

            if not diarized:
                logger.warning("화자 분리 결과가 없습니다.")
                return "화자 분리 결과가 없습니다. 오디오 파일을 확인해주세요.\n"

            # 3. 전사
            self._report(progress_callback, "transcription", 0.0)
            transcribed = self._run_transcription(
                wav_path, diarized, progress_callback
            )
            self._report(progress_callback, "transcription", 1.0)

            if not transcribed:
                logger.warning("전사 결과가 없습니다.")
                return "전사 결과가 없습니다. 오디오 파일을 확인해주세요.\n"

            # 4. 후처리 (교정 추적 시작)
            correction_log = CorrectionLog()
            self._report(progress_callback, "postprocessing", 0.0)
            result = self._postprocess(transcribed, correction_log)
            self._report(progress_callback, "postprocessing", 1.0)

            # 4.5. LLM 후교정
            if self.config.enable_llm_correction:
                self._report(progress_callback, "llm_correction", 0.0)
                pre_speaker_names = assign_speaker_names(
                    result, user_map=self.config.speaker_map
                )
                result = correct_with_llm(
                    result,
                    domain_terms=self.config.domain_terms,
                    speaker_names=pre_speaker_names,
                    speaker_titles=self.config.speaker_titles,
                    meeting_context=self.config.meeting_context,
                    language=self.config.language,
                    progress_callback=progress_callback,
                    api_key=self.config.api_key,
                    api_provider=self.config.api_provider,
                    correction_log=correction_log,
                )
                self._report(progress_callback, "llm_correction", 1.0)

            # 5. 포맷팅
            speaker_names = assign_speaker_names(
                result, user_map=self.config.speaker_map
            )
            num_speakers = len(speaker_names)

            output = format_transcript(
                result,
                output_format=self.config.output_format,
                audio_filename=self.config.audio_path.name,
                duration_sec=duration,
                num_speakers=num_speakers,
                model_name=self.config.whisper_model,
                speaker_names=speaker_names,
            )

            # 6. 파일 출력
            if self.config.output_path:
                self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
                self.config.output_path.write_text(output, encoding="utf-8")
                logger.info("결과 저장: %s", self.config.output_path)

                # 교정 이력 저장 (디버깅/감사용)
                if correction_log.entries:
                    import json
                    log_path = self.config.output_path.with_suffix(".corrections.json")
                    log_data = [
                        {
                            "stage": e.stage,
                            "index": e.seg_index,
                            "original": e.original_text,
                            "corrected": e.corrected_text,
                            "rule": e.rule_applied,
                        }
                        for e in correction_log.entries
                    ]
                    log_path.write_text(
                        json.dumps(log_data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    summary = correction_log.summary()
                    logger.info("교정 이력 저장: %s (%s)", log_path.name, summary)

            self._report(progress_callback, "done", 1.0)
            return output

        finally:
            # 워치독 종료
            if self._watchdog:
                self._watchdog.stop()
            # 임시 파일 정리
            if tmp_dir and tmp_dir.exists():
                try:
                    shutil.rmtree(tmp_dir)
                    logger.debug("임시 디렉토리 정리: %s", tmp_dir)
                except Exception as e:
                    logger.warning("임시 디렉토리 정리 실패 (수동 삭제 필요): %s - %s", tmp_dir, e)

    def _run_diarization(self, wav_path, progress_callback):
        """화자 분리를 수행하고 모델을 해제한다."""
        from .diarization import Diarizer

        diarizer = Diarizer(
            hf_token=self.config.hf_token,
            device=self.device,
            clustering_threshold=self.config.clustering_threshold,
        )

        try:
            segments = diarizer.diarize(
                wav_path,
                num_speakers=self.config.num_speakers,
                min_speakers=self.config.min_speakers,
                max_speakers=self.config.max_speakers,
                progress_callback=progress_callback,
            )
        finally:
            diarizer.release()

        # 짧은 구간 필터링 + 겹침 처리
        segments = filter_short_segments(
            segments, self.config.min_segment_duration
        )
        segments = handle_overlapping_segments(segments)

        # 소수 화자 병합 (과분리 방지)
        segments = merge_minor_speakers(segments)

        return segments

    def _run_transcription(self, wav_path, diarized, progress_callback):
        """전사를 수행하고 모델을 해제한다."""
        from .transcription import Transcriber

        # GPU 메모리 정리 (화자분리 후 잔여 메모리 해제)
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        try:
            transcriber = Transcriber(
                model_name=self.config.whisper_model,
                device=self.device,
            )
        except RuntimeError as e:
            if "CUDA out of memory" in str(e) or "out of memory" in str(e):
                logger.warning("GPU 메모리 부족. CPU로 전환합니다.")
                self.device = "cpu"
                transcriber = Transcriber(
                    model_name=self.config.whisper_model,
                    device="cpu",
                )
            else:
                raise

        # 향상된 프롬프트 구축 (토크나이저로 정확한 토큰 수 제한)
        whisper_tokenizer = getattr(transcriber.model, "hf_tokenizer", None)
        enhanced_prompt = build_enhanced_prompt(
            base_prompt=self.config.initial_prompt,
            domain_terms=self.config.domain_terms,
            language=self.config.language,
            meeting_context=self.config.meeting_context,
            tokenizer=whisper_tokenizer,
        )
        if enhanced_prompt:
            logger.info("향상된 프롬프트: %s", enhanced_prompt[:100])

        # TranscriptionParams 구축
        hotwords = " ".join(self.config.domain_terms) if self.config.domain_terms else None
        tx_params = TranscriptionParams(
            language=self.config.language,
            initial_prompt=enhanced_prompt,
            word_confidence_threshold=self.config.word_confidence_threshold,
            speaker_merge_gap=self.config.speaker_merge_gap,
            log_prob_threshold=self.config.log_prob_threshold,
            compression_ratio_threshold=self.config.compression_ratio_threshold,
            uncertain_threshold=self.config.uncertain_threshold,
            condition_on_previous_text=self.config.condition_on_previous_text,
            hotwords=hotwords,
        )

        try:
            segments, low_conf_regions = transcriber.transcribe_full_audio(
                wav_path, diarized, params=tx_params,
                progress_callback=progress_callback,
            )

            # 전사 실패 시 원본 오디오로 폴백
            if not segments:
                original_path = self.config.audio_path
                logger.warning(
                    "전처리된 WAV 전사 실패, 원본 오디오로 재시도: %s",
                    original_path.name,
                )
                segments, low_conf_regions = transcriber.transcribe_full_audio(
                    original_path, diarized, params=tx_params,
                    progress_callback=progress_callback,
                )

            # 갭 감지 + 재전사
            gaps = self._detect_gaps(segments, min_gap=self.config.min_gap_duration)
            if gaps:
                logger.info("큰 갭 %d개 감지됨, 재전사 시도", len(gaps))
                recovered = self._retranscribe_gaps(
                    transcriber, wav_path, diarized, gaps, tx_params,
                )
                if recovered:
                    segments = self._merge_recovered(segments, recovered)
                    logger.info("갭 복구 완료: %d개 구간 추가됨", len(recovered))

            # 저신뢰 영역 기반 추가 갭 감지 + 재전사
            if low_conf_regions:
                filtered_gaps = self._detect_filtered_gaps(
                    segments, low_conf_regions, min_gap=5.0,
                )
                if filtered_gaps:
                    logger.info(
                        "저신뢰 영역 갭 %d개 감지됨, 완화된 임계값으로 재전사",
                        len(filtered_gaps),
                    )
                    # 완화된 파라미터로 재전사
                    relaxed_params = TranscriptionParams(
                        language=tx_params.language,
                        initial_prompt=tx_params.initial_prompt,
                        word_confidence_threshold=0.01,
                        speaker_merge_gap=tx_params.speaker_merge_gap,
                        log_prob_threshold=tx_params.log_prob_threshold,
                        compression_ratio_threshold=tx_params.compression_ratio_threshold,
                        uncertain_threshold=tx_params.uncertain_threshold,
                        vad_filter=False,
                        speaker_max_distance=60.0,
                    )
                    recovered2 = self._retranscribe_gaps(
                        transcriber, wav_path, diarized, filtered_gaps,
                        relaxed_params,
                    )
                    if recovered2:
                        segments = self._merge_recovered(segments, recovered2)
                        logger.info(
                            "저신뢰 갭 복구 완료: %d개 구간 추가됨", len(recovered2),
                        )
        finally:
            transcriber.release()

        return segments

    @staticmethod
    def _detect_gaps(
        segments: List[TranscribedSegment],
        min_gap: float = 10.0,
    ) -> List[tuple]:
        """전사 결과에서 큰 타임스탬프 갭을 찾는다."""
        if len(segments) < 2:
            return []

        sorted_segs = sorted(segments, key=lambda s: s.start)
        gaps = []
        for i in range(len(sorted_segs) - 1):
            gap_start = sorted_segs[i].end
            gap_end = sorted_segs[i + 1].start
            gap_duration = gap_end - gap_start
            if gap_duration >= min_gap:
                gaps.append((gap_start, gap_end, gap_duration))
                logger.info(
                    "갭 감지: %.1f초 ~ %.1f초 (%.1f초 누락)",
                    gap_start, gap_end, gap_duration,
                )
        return gaps

    @staticmethod
    def _detect_filtered_gaps(
        segments: List[TranscribedSegment],
        low_conf_regions: List[tuple],
        min_gap: float = 5.0,
    ) -> List[tuple]:
        """저신뢰 단어가 필터링되어 생긴 갭을 감지한다."""
        if not segments or not low_conf_regions:
            return []

        sorted_segs = sorted(segments, key=lambda s: s.start)
        gaps = []

        for i in range(len(sorted_segs) - 1):
            gap_start = sorted_segs[i].end
            gap_end = sorted_segs[i + 1].start
            gap_duration = gap_end - gap_start

            if gap_duration < min_gap:
                continue

            # 이 갭 영역에 저신뢰 단어가 있었는지 확인
            low_conf_in_gap = any(
                r[0] >= gap_start - 1.0 and r[1] <= gap_end + 1.0
                for r in low_conf_regions
            )
            if low_conf_in_gap:
                gaps.append((gap_start, gap_end, gap_duration))
                logger.info(
                    "저신뢰 갭 감지: %.1f초 ~ %.1f초 (%.1f초, 저신뢰 단어 존재)",
                    gap_start, gap_end, gap_duration,
                )

        return gaps

    def _retranscribe_gaps(self, transcriber, wav_path, diarized, gaps, tx_params):
        """갭 구간의 오디오를 추출하여 재전사한다."""
        all_recovered = []
        ffmpeg_path = check_ffmpeg()

        for gap_start, gap_end, gap_duration in gaps:
            # 유효성 검증: 유한한 양수인지 확인
            if not (math.isfinite(gap_start) and math.isfinite(gap_end) and 0 <= gap_start < gap_end):
                logger.warning("잘못된 갭 범위, 건너뜀: %.1f-%.1f", gap_start, gap_end)
                continue

            # 전후 1초 마진 추가
            extract_start = max(0, gap_start - 1.0)
            extract_end = gap_end + 1.0

            # FFmpeg로 갭 구간 오디오 추출
            tmp_gap_path = wav_path.parent / "gap_{:.2f}_{:.2f}.wav".format(gap_start, gap_end)
            cmd = [
                ffmpeg_path,
                "-i", str(wav_path),
                "-ss", str(extract_start),
                "-to", str(extract_end),
                "-ac", "1", "-ar", "16000",
                "-y", str(tmp_gap_path),
            ]
            try:
                subprocess.run(
                    cmd, capture_output=True, check=True, timeout=30,
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                logger.warning("갭 오디오 추출 실패 (%.1f-%.1f): %s", gap_start, gap_end, e)
                continue

            if not tmp_gap_path.exists():
                continue

            # 해당 구간의 화자분리 데이터 필터링
            gap_diarized = [
                DiarizedSegment(
                    start=max(0, s.start - extract_start),
                    end=s.end - extract_start,
                    speaker=s.speaker,
                )
                for s in diarized
                if s.end > gap_start and s.start < gap_end
            ]

            if not gap_diarized:
                # 화자분리 데이터 없어도 재전사 시도 (전후 문맥에서 화자 추론)
                logger.info(
                    "갭 구간에 화자분리 데이터 없음, fallback 전사: %.1f-%.1f",
                    gap_start, gap_end,
                )
                # 전후 세그먼트에서 가장 가까운 화자를 추론
                gap_mid = (gap_start + gap_end) / 2
                fallback_speaker = find_nearest_speaker(
                    gap_mid, diarized, prefer_before=True,
                ) or "SPEAKER_UNKNOWN"
                # 갭 전체를 단일 화자 구간으로 생성
                gap_diarized = [
                    DiarizedSegment(
                        start=0.0,
                        end=extract_end - extract_start,
                        speaker=fallback_speaker,
                    )
                ]

            # 재전사 (갭 구간용 파라미터 — VAD 비활성화, 넓은 화자 거리)
            gap_params = TranscriptionParams(
                language=tx_params.language,
                initial_prompt=tx_params.initial_prompt,
                word_confidence_threshold=tx_params.word_confidence_threshold,
                speaker_merge_gap=tx_params.speaker_merge_gap,
                log_prob_threshold=tx_params.log_prob_threshold,
                compression_ratio_threshold=tx_params.compression_ratio_threshold,
                uncertain_threshold=tx_params.uncertain_threshold,
                vad_filter=False,
                speaker_max_distance=60.0,
            )
            try:
                gap_segments, _ = transcriber.transcribe_full_audio(
                    tmp_gap_path, gap_diarized, params=gap_params,
                )
            except Exception as e:
                logger.warning("갭 재전사 실패 (%.1f-%.1f): %s", gap_start, gap_end, e)
                tmp_gap_path.unlink(missing_ok=True)
                continue

            # 타임스탬프를 원본 기준으로 보정
            for seg in gap_segments:
                seg.start += extract_start
                seg.end += extract_start

            all_recovered.extend(gap_segments)
            logger.info(
                "갭 복구 (%.1f-%.1f): %d개 구간 전사됨",
                gap_start, gap_end, len(gap_segments),
            )
            tmp_gap_path.unlink(missing_ok=True)

        return all_recovered

    @staticmethod
    def _merge_recovered(
        original: List[TranscribedSegment],
        recovered: List[TranscribedSegment],
    ) -> List[TranscribedSegment]:
        """원본 전사에 복구된 구간을 병합한다."""
        merged = list(original) + list(recovered)
        merged.sort(key=lambda s: s.start)
        return merged

    def _postprocess(
        self, segments: List[TranscribedSegment],
        correction_log: CorrectionLog = None,
    ) -> List[TranscribedSegment]:
        """후처리: 정리, 환각제거, 반복제거, 교정, 겹침 마킹, 병합."""
        segments = cleanup_transcriptions(segments, language=self.config.language)

        # hotwords 환각 필터: hotword가 단독 세그먼트로 반복 출현 시 제거
        if self.config.domain_terms:
            segments = remove_hotword_hallucinations(
                segments, hotwords=self.config.domain_terms,
                correction_log=correction_log,
            )

        segments = remove_repeated_segments(segments)

        # 도메인 용어 후교정 (사용자 규칙 + 공통 규칙)
        correction_map = build_correction_map(
            domain_terms=self.config.domain_terms,
            user_rules=self.config.correction_rules,
        )

        # 음운 유사도 기반 자동 교정 규칙 생성
        if self.config.domain_terms:
            phonetic_rules = generate_phonetic_corrections(
                domain_terms=self.config.domain_terms,
                segments=segments,
            )
            if phonetic_rules:
                # 사용자 규칙보다 낮은 우선순위로 추가
                for k, v in phonetic_rules.items():
                    if k not in correction_map:
                        correction_map[k] = v

        if correction_map:
            segments = apply_corrections(segments, correction_map, correction_log)

        segments = mark_overlapping_transcriptions(segments)
        segments = merge_consecutive_segments(
            segments,
            max_gap=self.config.merge_gap,
            max_merged_duration=self.config.max_merged_duration,
        )
        return segments

    @staticmethod
    def _report(callback, stage, pct):
        if callback:
            callback(stage, pct)
