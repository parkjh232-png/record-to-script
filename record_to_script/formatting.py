"""출력 포맷팅 - txt, srt, json 형식으로 변환."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .config import TranscribedSegment


def format_timestamp(seconds: float) -> str:
    """초를 HH:MM:SS 형식으로 변환한다."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_timestamp_srt(seconds: float) -> str:
    """초를 SRT 형식(HH:MM:SS,mmm)으로 변환한다."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def assign_speaker_names(
    segments: List[TranscribedSegment],
    user_map: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    발화 순서 기준으로 화자 이름을 부여한다.
    SPEAKER_00 (첫 발화) → Speaker1, 다음 → Speaker2, ...

    user_map이 제공되면 SpeakerN → 실명으로 오버라이드한다.
    예: {"Speaker1": "이준수", "Speaker2": "김태호"}
    """
    name_map: Dict[str, str] = {}
    counter = 1
    for seg in segments:
        if seg.speaker not in name_map:
            auto_name = f"Speaker{counter}"
            # user_map에서 SpeakerN에 대한 실명이 있으면 적용
            if user_map and auto_name in user_map:
                name_map[seg.speaker] = user_map[auto_name]
            else:
                name_map[seg.speaker] = auto_name
            counter += 1
    return name_map


def format_transcript_txt(
    segments: List[TranscribedSegment],
    audio_filename: str = "",
    duration_sec: float = 0.0,
    num_speakers: int = 0,
    model_name: str = "",
    speaker_names: Optional[Dict[str, str]] = None,
) -> str:
    """타임스탬프 포함 텍스트 스크립트로 포맷팅한다."""
    if speaker_names is None:
        speaker_names = assign_speaker_names(segments)

    lines = []

    # 헤더
    lines.append("Meeting Transcription")
    if audio_filename:
        lines.append(f"Audio: {audio_filename}")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if duration_sec > 0:
        lines.append(f"Duration: {format_timestamp(duration_sec)}")
    if num_speakers > 0:
        lines.append(f"Speakers: {num_speakers} identified")
    if model_name:
        lines.append(f"Model: whisper {model_name}")
    lines.append("=" * 50)
    lines.append("")

    # 본문
    for seg in segments:
        name = speaker_names.get(seg.speaker, seg.speaker)
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        markers = ""
        if seg.is_overlap:
            markers += " [overlap]"
        if seg.is_uncertain:
            markers += " [불명확]"
        lines.append(f"[{start} → {end}] {name}: {seg.text}{markers}")

    return "\n".join(lines) + "\n"


def format_transcript_srt(
    segments: List[TranscribedSegment],
    speaker_names: Optional[Dict[str, str]] = None,
) -> str:
    """SRT 자막 형식으로 포맷팅한다."""
    if speaker_names is None:
        speaker_names = assign_speaker_names(segments)

    lines = []
    for i, seg in enumerate(segments, 1):
        name = speaker_names.get(seg.speaker, seg.speaker)
        start = format_timestamp_srt(seg.start)
        end = format_timestamp_srt(seg.end)
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(f"[{name}] {seg.text}")
        lines.append("")

    return "\n".join(lines)


def format_transcript_json(
    segments: List[TranscribedSegment],
    audio_filename: str = "",
    duration_sec: float = 0.0,
    num_speakers: int = 0,
    model_name: str = "",
    speaker_names: Optional[Dict[str, str]] = None,
) -> str:
    """JSON 구조화 형식으로 포맷팅한다."""
    if speaker_names is None:
        speaker_names = assign_speaker_names(segments)

    data = {
        "metadata": {
            "audio": audio_filename,
            "date": datetime.now().isoformat(),
            "duration_sec": round(duration_sec, 2),
            "num_speakers": num_speakers,
            "model": model_name,
        },
        "segments": [
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "start_formatted": format_timestamp(seg.start),
                "end_formatted": format_timestamp(seg.end),
                "speaker_id": seg.speaker,
                "speaker": speaker_names.get(seg.speaker, seg.speaker),
                "text": seg.text,
                "is_overlap": seg.is_overlap,
                "is_uncertain": seg.is_uncertain,
            }
            for seg in segments
        ],
    }

    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def format_transcript(
    segments: List[TranscribedSegment],
    output_format: str = "txt",
    **kwargs,
) -> str:
    """지정된 포맷으로 트랜스크립트를 생성한다."""
    formatters = {
        "txt": format_transcript_txt,
        "srt": format_transcript_srt,
        "json": format_transcript_json,
    }

    formatter = formatters.get(output_format)
    if formatter is None:
        raise ValueError(f"지원하지 않는 포맷: {output_format}")

    # srt는 메타데이터 파라미터가 없으므로 필터링
    if output_format == "srt":
        srt_kwargs = {}
        if "speaker_names" in kwargs:
            srt_kwargs["speaker_names"] = kwargs["speaker_names"]
        return formatter(segments, **srt_kwargs)

    return formatter(segments, **kwargs)
