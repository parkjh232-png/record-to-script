"""세그먼트 병합 및 겹침 처리."""

import logging
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

from .config import CorrectionLog, DiarizedSegment, TranscribedSegment
from .utils import find_nearest_speaker

logger = logging.getLogger(__name__)

# 한글 문자 포함 여부 검사용
_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u3131-\u3163\u1100-\u11FF]")


def filter_short_segments(
    segments: List[DiarizedSegment],
    min_duration: float = 0.3,
) -> List[DiarizedSegment]:
    """min_duration보다 짧은 구간을 제거한다."""
    filtered = [s for s in segments if s.duration >= min_duration]
    removed = len(segments) - len(filtered)
    if removed > 0:
        logger.info("짧은 구간 %d개 제거됨 (< %.1f초)", removed, min_duration)
    return filtered


def handle_overlapping_segments(
    segments: List[DiarizedSegment],
    overlap_threshold: float = 0.5,
) -> List[DiarizedSegment]:
    """
    겹치는 화자 구간을 처리한다.

    - 겹침 < threshold: 나중에 시작한 구간의 시작점을 앞 구간 끝으로 조정
    - 겹침 >= threshold: 양쪽 모두 유지 (overlap 마킹은 후처리에서)
    """
    if not segments:
        return []

    sorted_segs = sorted(segments, key=lambda s: (s.start, s.end))
    result: List[DiarizedSegment] = [sorted_segs[0]]

    for seg in sorted_segs[1:]:
        prev = result[-1]

        # 겹침이 없는 경우
        if seg.start >= prev.end:
            result.append(seg)
            continue

        overlap_duration = min(prev.end, seg.end) - seg.start

        if overlap_duration < overlap_threshold:
            # 짧은 겹침: 나중 구간의 시작을 앞 구간 끝으로 밀기
            adjusted_start = prev.end
            if adjusted_start < seg.end:
                result.append(
                    DiarizedSegment(
                        start=adjusted_start,
                        end=seg.end,
                        speaker=seg.speaker,
                    )
                )
        else:
            # 긴 겹침: 양쪽 유지
            result.append(seg)

    return result


def mark_overlapping_transcriptions(
    segments: List[TranscribedSegment],
) -> List[TranscribedSegment]:
    """겹치는 전사 구간에 overlap 마커를 설정한다."""
    if len(segments) < 2:
        return segments

    sorted_segs = sorted(segments, key=lambda s: s.start)

    overlap_indices = set()
    for i in range(len(sorted_segs) - 1):
        curr = sorted_segs[i]
        next_seg = sorted_segs[i + 1]

        # 현재 구간의 끝이 다음 구간의 시작보다 뒤라면 겹침
        if curr.end > next_seg.start and curr.speaker != next_seg.speaker:
            overlap_indices.add(i)
            overlap_indices.add(i + 1)

    return [
        TranscribedSegment(
            start=seg.start, end=seg.end, speaker=seg.speaker,
            text=seg.text, is_overlap=True if i in overlap_indices else seg.is_overlap,
            is_uncertain=seg.is_uncertain,
        ) if i in overlap_indices else seg
        for i, seg in enumerate(sorted_segs)
    ]


def merge_consecutive_segments(
    segments: List[TranscribedSegment],
    max_gap: float = 0.5,
    max_merged_duration: float = 30.0,
) -> List[TranscribedSegment]:
    """
    같은 화자의 연속 구간을 병합한다.

    Args:
        segments: 전사된 구간 리스트
        max_gap: 병합 허용 최대 갭 (초)
        max_merged_duration: 병합 결과 최대 길이 (초)

    Returns:
        병합된 구간 리스트
    """
    if not segments:
        return []

    sorted_segs = sorted(segments, key=lambda s: s.start)
    merged: List[TranscribedSegment] = [
        TranscribedSegment(
            start=sorted_segs[0].start,
            end=sorted_segs[0].end,
            speaker=sorted_segs[0].speaker,
            text=sorted_segs[0].text,
            is_overlap=sorted_segs[0].is_overlap,
            is_uncertain=sorted_segs[0].is_uncertain,
        )
    ]

    for seg in sorted_segs[1:]:
        prev = merged[-1]

        gap = seg.start - prev.end
        same_speaker = seg.speaker == prev.speaker
        within_gap = gap <= max_gap
        within_duration = (seg.end - prev.start) <= max_merged_duration
        neither_overlap = not prev.is_overlap and not seg.is_overlap

        if same_speaker and within_gap and within_duration and neither_overlap:
            # 병합 - 둘 중 하나라도 uncertain이면 uncertain
            merged[-1] = TranscribedSegment(
                start=prev.start,
                end=seg.end,
                speaker=prev.speaker,
                text=f"{prev.text} {seg.text}",
                is_overlap=False,
                is_uncertain=prev.is_uncertain or seg.is_uncertain,
            )
        else:
            merged.append(
                TranscribedSegment(
                    start=seg.start,
                    end=seg.end,
                    speaker=seg.speaker,
                    text=seg.text,
                    is_overlap=seg.is_overlap,
                    is_uncertain=seg.is_uncertain,
                )
            )

    before = len(sorted_segs)
    after = len(merged)
    if before != after:
        logger.info("구간 병합: %d → %d개", before, after)

    return merged


def _is_partial_repeat(text_a: str, text_b: str) -> bool:
    """짧은 텍스트가 긴 텍스트에 포함되면 부분 반복으로 판단."""
    a, b = text_a.strip(), text_b.strip()
    if not a or not b:
        return False
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) < 5:
        return False
    return shorter in longer


def remove_repeated_segments(
    segments: List[TranscribedSegment],
    max_repeats: int = 3,
) -> List[TranscribedSegment]:
    """
    동일 텍스트가 연속으로 반복되는 세그먼트를 제거한다.

    Whisper가 무음/소음 구간에서 마지막 인식 문구를 반복 출력하는
    환각 패턴을 제거한다. 정확한 텍스트 일치 + 부분 문자열 반복도 탐지.
    """
    if len(segments) < max_repeats:
        return segments

    # 1단계: 정확한 텍스트 일치 반복 탐지
    result = []
    i = 0
    total_removed = 0

    while i < len(segments):
        text = segments[i].text.strip()
        # 같은 텍스트가 연속으로 몇 개인지 카운트
        j = i + 1
        while j < len(segments) and segments[j].text.strip() == text:
            j += 1

        repeat_count = j - i
        if repeat_count >= max_repeats:
            # max_repeats 이상 반복이면 첫 1개만 남기고 제거
            result.append(segments[i])
            total_removed += repeat_count - 1
            logger.info(
                "반복 환각 제거: '%s' x %d회 (첫 1개 유지)",
                text[:30], repeat_count,
            )
        else:
            # 반복 아님: 전부 유지
            result.extend(segments[i:j])

        i = j

    if total_removed > 0:
        logger.info("반복 환각 세그먼트 총 %d개 제거됨", total_removed)

    # 2단계: 부분 문자열 반복 탐지
    # 짧은 텍스트가 긴 텍스트에 포함되는 연속 반복 패턴 감지
    if len(result) < max_repeats:
        return result

    partial_result = []
    i = 0
    partial_removed = 0

    while i < len(result):
        # 현재 위치부터 부분 반복 그룹 탐색
        # 이전 세그먼트 또는 첫 세그먼트와 부분 반복이면 체인 연장
        j = i + 1
        while j < len(result) and (
            _is_partial_repeat(result[i].text, result[j].text)
            or _is_partial_repeat(result[j - 1].text, result[j].text)
        ):
            j += 1

        repeat_count = j - i
        if repeat_count >= max_repeats:
            # 가장 긴 세그먼트(가장 정보가 많은 것)를 유지
            longest_idx = max(range(i, j), key=lambda k: len(result[k].text))
            partial_result.append(result[longest_idx])
            partial_removed += repeat_count - 1
            logger.info(
                "부분반복 환각 제거: '%s' 포함 %d개 (가장 긴 1개 유지)",
                result[i].text.strip()[:30], repeat_count,
            )
        else:
            partial_result.extend(result[i:j])

        i = j

    if partial_removed > 0:
        logger.info("부분반복 환각 세그먼트 총 %d개 제거됨", partial_removed)

    return partial_result


def cleanup_transcriptions(
    segments: List[TranscribedSegment],
    language: str = None,
) -> List[TranscribedSegment]:
    """빈 전사, 노이즈 등을 정리한다."""
    cleaned = []
    for seg in segments:
        text = seg.text.strip()

        # 빈 텍스트 제거
        if not text:
            continue

        # 공백만 있는 경우
        if not text.replace(" ", ""):
            continue

        # 한국어 모드에서 한글이 전혀 없는 짧은 영어 전용 구간 제거
        # (실제 영어 발화가 아닌 Whisper 환각일 가능성 높음)
        if language == "ko" and not _HANGUL_RE.search(text):
            # 3단어 이하 영어만 있으면 환각으로 판단
            words = text.split()
            if len(words) <= 3:
                logger.debug("영어 환각 구간 제거: '%s'", text)
                continue

        cleaned.append(
            TranscribedSegment(
                start=seg.start,
                end=seg.end,
                speaker=seg.speaker,
                text=text,
                is_overlap=seg.is_overlap,
                is_uncertain=seg.is_uncertain,
            )
        )

    removed = len(segments) - len(cleaned)
    if removed > 0:
        logger.info("노이즈/환각 구간 %d개 제거됨", removed)

    return cleaned


def remove_hotword_hallucinations(
    segments: List[TranscribedSegment],
    hotwords: Optional[List[str]] = None,
    max_word_count: int = 3,
    min_hallucination_count: int = 5,
    correction_log: CorrectionLog = None,
) -> List[TranscribedSegment]:
    """
    hotwords가 단독/짧은 세그먼트로 반복 출현하는 환각을 제거한다.

    Whisper는 hotwords를 과도하게 인식하여 의미 없는 위치에
    단독 단어로 삽입하는 환각 패턴이 있다. 이를 감지하여 제거한다.

    Args:
        segments: 전사된 세그먼트 리스트
        hotwords: hotword로 사용된 단어 리스트
        max_word_count: 이 단어 수 이하인 세그먼트만 환각 후보로 검사
        min_hallucination_count: 이 횟수 이상 단독 출현하면 환각으로 판단
    """
    if not hotwords or not segments:
        return segments

    # hotwords를 정규화 (공백 제거, 소문자)
    hw_set: Set[str] = set()
    for hw in hotwords:
        for word in hw.split():
            normalized = word.strip().lower().replace(" ", "")
            if len(normalized) >= 2:
                hw_set.add(normalized)

    if not hw_set:
        return segments

    # 1단계: 단독/짧은 세그먼트에서 hotword만으로 구성된 것 카운트
    hallucination_counter: Counter = Counter()
    for seg in segments:
        text = seg.text.strip()
        words = text.split()
        if len(words) > max_word_count:
            continue

        # 세그먼트의 모든 단어가 hotword 변형인지 확인
        all_hotword = True
        for w in words:
            w_norm = w.strip().lower().replace(" ", "")
            # 조사 등 제거 후 비교
            matched = False
            for hw in hw_set:
                if hw in w_norm or w_norm in hw:
                    matched = True
                    break
            if not matched:
                all_hotword = False
                break

        if all_hotword:
            key = text.strip().lower()
            hallucination_counter[key] += 1

    # 2단계: 빈도가 높은 패턴을 환각으로 판정
    hallucination_patterns: Set[str] = set()
    for pattern, count in hallucination_counter.items():
        if count >= min_hallucination_count:
            hallucination_patterns.add(pattern)
            logger.info(
                "hotword 환각 패턴 감지: '%s' (%d회 단독 출현)",
                pattern, count,
            )

    if not hallucination_patterns:
        return segments

    # 3단계: 환각 세그먼트 제거
    result = []
    removed = 0
    for i, seg in enumerate(segments):
        text = seg.text.strip()
        words = text.split()

        if len(words) <= max_word_count:
            key = text.strip().lower()
            if key in hallucination_patterns:
                removed += 1
                if correction_log:
                    correction_log.add("hotword", i, text, "", key)
                logger.debug("hotword 환각 제거: '%s' @ %.1fs", text, seg.start)
                continue

        # 긴 세그먼트 끝에 붙은 환각 단어도 제거
        cleaned_text = text
        for pattern in hallucination_patterns:
            # 문장 끝에 불필요하게 반복되는 hotword 제거
            suffix_re = re.compile(
                r"\s+" + re.escape(pattern) + r"$",
                re.IGNORECASE,
            )
            cleaned_text = suffix_re.sub("", cleaned_text)

        if cleaned_text != text:
            logger.debug(
                "hotword 환각 트림: '%s' → '%s'", text[:50], cleaned_text[:50],
            )

        if cleaned_text.strip():
            result.append(TranscribedSegment(
                start=seg.start,
                end=seg.end,
                speaker=seg.speaker,
                text=cleaned_text.strip(),
                is_overlap=seg.is_overlap,
                is_uncertain=seg.is_uncertain,
            ))
        else:
            removed += 1

    if removed > 0:
        logger.info("hotword 환각 세그먼트 %d개 제거됨", removed)

    return result


def merge_minor_speakers(
    segments: List[DiarizedSegment],
    min_speaker_ratio: float = 0.02,
    min_speaker_duration: float = 10.0,
) -> List[DiarizedSegment]:
    """
    발화량이 극히 적은 화자를 인접 화자에 병합한다.

    pyannote가 화자를 과분리(over-segmentation)하는 경우,
    총 발화 시간이 짧은 화자를 가장 가까운 주요 화자로 재할당한다.
    """
    if not segments:
        return segments

    # 화자별 총 발화 시간 계산
    speaker_durations: Dict[str, float] = defaultdict(float)
    for seg in segments:
        speaker_durations[seg.speaker] += seg.duration

    total_duration = sum(speaker_durations.values())
    if total_duration == 0:
        return segments

    # 소수 화자 식별
    minor_speakers: Set[str] = set()
    for speaker, dur in speaker_durations.items():
        ratio = dur / total_duration
        if ratio < min_speaker_ratio and dur < min_speaker_duration:
            minor_speakers.add(speaker)
            logger.info(
                "소수 화자 감지: %s (%.1f초, %.1f%%)",
                speaker, dur, ratio * 100,
            )

    if not minor_speakers:
        return segments

    # 소수 화자의 각 세그먼트를 시간적으로 가장 가까운 주요 화자로 재할당
    major_segments = [s for s in segments if s.speaker not in minor_speakers]
    result = []

    for seg in segments:
        if seg.speaker not in minor_speakers:
            result.append(seg)
            continue

        # 가장 가까운 주요 화자 찾기
        closest_speaker = _find_nearest_major_speaker(
            seg, major_segments,
        )
        if closest_speaker:
            result.append(DiarizedSegment(
                start=seg.start,
                end=seg.end,
                speaker=closest_speaker,
            ))
        else:
            result.append(seg)

    merged_count = len(minor_speakers)
    remaining = len(set(s.speaker for s in result))
    logger.info(
        "소수 화자 %d명 병합 완료: %d명 → %d명",
        merged_count,
        len(speaker_durations),
        remaining,
    )
    return result


def _find_nearest_major_speaker(
    seg: DiarizedSegment,
    major_segments: List[DiarizedSegment],
) -> Optional[str]:
    """주어진 세그먼트에 시간적으로 가장 가까운 주요 화자를 찾는다."""
    seg_mid = (seg.start + seg.end) / 2
    return find_nearest_speaker(seg_mid, major_segments)
