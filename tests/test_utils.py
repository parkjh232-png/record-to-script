"""utils.py 유닛 테스트 — find_nearest_speaker 통합 화자 탐색."""

import pytest

from record_to_script.config import DiarizedSegment
from record_to_script.utils import find_nearest_speaker


# --- 구간 내 정확 매칭 ---

def test_exact_match_inside_segment():
    segs = [DiarizedSegment(1.0, 3.0, "A"), DiarizedSegment(5.0, 8.0, "B")]
    assert find_nearest_speaker(2.0, segs) == "A"
    assert find_nearest_speaker(6.0, segs) == "B"


def test_exact_match_boundary():
    segs = [DiarizedSegment(1.0, 3.0, "A")]
    assert find_nearest_speaker(1.0, segs) == "A"
    assert find_nearest_speaker(3.0, segs) == "A"


# --- 가장 가까운 구간 ---

def test_nearest_after():
    segs = [DiarizedSegment(5.0, 8.0, "A")]
    assert find_nearest_speaker(3.0, segs) == "A"


def test_nearest_before():
    segs = [DiarizedSegment(1.0, 3.0, "A")]
    assert find_nearest_speaker(4.0, segs) == "A"


def test_prefer_before():
    segs = [
        DiarizedSegment(1.0, 3.0, "A"),
        DiarizedSegment(5.0, 8.0, "B"),
    ]
    # 4.0은 A(끝=3.0, 거리=1.0)와 B(시작=5.0, 거리=1.0) 동일 거리
    # prefer_before=True → A 우선
    assert find_nearest_speaker(4.0, segs, prefer_before=True) == "A"
    # prefer_before=False → B 우선 (after 먼저)
    assert find_nearest_speaker(4.0, segs, prefer_before=False) == "B"


# --- max_distance 제한 ---

def test_max_distance_excludes():
    segs = [DiarizedSegment(10.0, 12.0, "A")]
    assert find_nearest_speaker(0.0, segs, max_distance=5.0) is None


def test_max_distance_includes():
    segs = [DiarizedSegment(10.0, 12.0, "A")]
    assert find_nearest_speaker(9.0, segs, max_distance=5.0) == "A"


# --- 빈 리스트 ---

def test_empty_segments():
    assert find_nearest_speaker(1.0, []) is None


# --- 여러 구간 ---

def test_multiple_segments_nearest():
    segs = [
        DiarizedSegment(0.0, 1.0, "A"),
        DiarizedSegment(5.0, 6.0, "B"),
        DiarizedSegment(10.0, 11.0, "C"),
    ]
    assert find_nearest_speaker(3.0, segs) == "B"
    assert find_nearest_speaker(8.0, segs) == "C"
