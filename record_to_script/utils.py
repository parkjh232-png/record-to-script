"""공통 유틸리티 — 화자 탐색, 에러 처리 등."""

import logging
from typing import List, Optional

from .config import DiarizedSegment

logger = logging.getLogger(__name__)


# --- 화자 탐색 (통합) ---

def find_nearest_speaker(
    time_point: float,
    segments: List[DiarizedSegment],
    max_distance: float = float("inf"),
    prefer_before: bool = False,
) -> Optional[str]:
    """주어진 시점에 해당하는 화자를 찾는다.

    통합 화자 탐색 함수:
    1. time_point가 구간 안에 있으면 해당 화자 반환
    2. 없으면 max_distance 내에서 가장 가까운 구간의 화자 반환
    3. prefer_before=True이면 시점 이전 구간 우선

    Args:
        time_point: 검색 시점 (초)
        segments: 화자분리 구간 리스트
        max_distance: 최대 허용 거리 (초). 초과 시 None 반환.
        prefer_before: True이면 시점 이전 구간을 우선 반환
    """
    if not segments:
        return None

    # 1) 정확히 포함되는 구간 탐색
    for seg in segments:
        if seg.start <= time_point <= seg.end:
            return seg.speaker

    # 2) 가장 가까운 구간 탐색
    best_before = None
    dist_before = float("inf")
    best_after = None
    dist_after = float("inf")

    for seg in segments:
        dist = min(abs(seg.start - time_point), abs(seg.end - time_point))
        if seg.end <= time_point:
            if dist < dist_before:
                dist_before = dist
                best_before = seg.speaker
        else:
            if dist < dist_after:
                dist_after = dist
                best_after = seg.speaker

    # prefer_before: 이전 구간 우선 (gap 복구 시 유용)
    if prefer_before and best_before and dist_before <= max_distance:
        return best_before
    if best_after and dist_after <= max_distance:
        return best_after
    if best_before and dist_before <= max_distance:
        return best_before
    return None


# --- 표준 에러 처리 ---

def log_fallback(log: logging.Logger, description: str, error: Exception) -> None:
    """표준화된 fallback 경고 로깅."""
    log.warning("%s 실패, 원본 유지: %s", description, error)
