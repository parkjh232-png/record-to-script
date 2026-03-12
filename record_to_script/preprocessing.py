"""오디오 전처리 - 포맷 변환, 정규화."""

import logging
import os
import shutil
import subprocess
import wave
from pathlib import Path

from .config import DEFAULT_SAMPLE_RATE, SUPPORTED_FORMATS

logger = logging.getLogger(__name__)

_ffmpeg_path = ""


def _find_ffmpeg() -> str:
    """FFmpeg 경로를 찾는다. imageio-ffmpeg 패키지도 탐색."""
    global _ffmpeg_path
    if _ffmpeg_path:
        return _ffmpeg_path

    path = shutil.which("ffmpeg")
    if path:
        _ffmpeg_path = path
        return path

    # imageio-ffmpeg 패키지에서 번들된 ffmpeg 검색
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.isfile(path):
            _ffmpeg_path = path
            return path
    except ImportError:
        pass

    return ""


def check_ffmpeg() -> str:
    """FFmpeg 설치 여부를 확인하고 경로를 반환한다."""
    ffmpeg_path = _find_ffmpeg()
    if not ffmpeg_path:
        raise RuntimeError(
            "FFmpeg가 설치되어 있지 않습니다.\n"
            "해결 방법:\n"
            "  1. pip install imageio-ffmpeg  (가장 간편)\n"
            "  2. https://ffmpeg.org/download.html 에서 설치 후 PATH에 추가"
        )
    logger.debug("FFmpeg 경로: %s", ffmpeg_path)
    return ffmpeg_path


def validate_audio_file(audio_path: Path) -> None:
    """오디오 파일 존재 여부 및 포맷을 검증한다."""
    if not audio_path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"지원하지 않는 포맷입니다: {audio_path.suffix}\n"
            f"지원 포맷: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )


def get_audio_duration(audio_path: Path) -> float:
    """WAV 파일의 길이를 초 단위로 반환한다."""
    with wave.open(str(audio_path), "r") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate)


def preprocess_audio(audio_path: Path, output_dir: Path) -> Path:
    """
    오디오 파일을 16kHz mono 16-bit WAV로 변환한다.
    ffmpeg를 직접 subprocess로 호출하여 pydub/ffprobe 의존성을 제거.

    Args:
        audio_path: 원본 오디오 파일 경로
        output_dir: 변환된 파일을 저장할 디렉토리

    Returns:
        변환된 WAV 파일 경로
    """
    ffmpeg = check_ffmpeg()
    validate_audio_file(audio_path)

    logger.info("오디오 전처리 시작: %s", audio_path.name)

    output_path = output_dir / "preprocessed.wav"

    # ffmpeg로 직접 변환: mono, 16kHz, 16-bit PCM, 볼륨 정규화
    # loudnorm은 긴 파일(1시간+)에서 메모리 부족 발생 가능 → volume 필터 사용
    cmd = [
        ffmpeg,
        "-i", str(audio_path),
        "-ac", "1",                    # mono
        "-ar", str(DEFAULT_SAMPLE_RATE),  # 16kHz
        "-sample_fmt", "s16",          # 16-bit
        "-af", "volume=1.5",           # 볼륨 증폭 (loudnorm 대체, 메모리 안전)
        "-y",                          # 덮어쓰기
        str(output_path),
    ]

    logger.debug("FFmpeg 명령: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=1800,  # 긴 파일 대비 30분 타임아웃
    )

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg 변환 실패:\n{stderr}")

    if not output_path.exists():
        raise RuntimeError("FFmpeg 변환 결과 파일이 생성되지 않았습니다.")

    # 노이즈 제거 (회의실 배경 소음 억제) - 긴 파일은 메모리 문제로 건너뜀
    duration_check = get_audio_duration(output_path)
    if duration_check > 3600:
        logger.info("오디오 길이 %.0f분 - 노이즈 제거 건너뜀 (메모리 보호)", duration_check / 60)
    else:
        try:
            output_path = _apply_noise_reduction(output_path)
        except Exception as e:
            logger.warning("노이즈 제거 실패, 원본 사용: %s", e)

    duration = get_audio_duration(output_path)
    logger.info("전처리 완료: %.1f초 (%.1f분)", duration, duration / 60)

    return output_path


def _apply_noise_reduction(wav_path: Path) -> Path:
    """Stationary 노이즈 제거를 적용한다."""
    try:
        import numpy as np
        import noisereduce as nr
    except ImportError:
        logger.debug("noisereduce 미설치, 노이즈 제거 건너뜀")
        return wav_path

    import wave
    import struct

    # WAV 파일 읽기
    with wave.open(str(wav_path), "r") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_data = wf.readframes(n_frames)

    # int16 배열로 변환
    audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)

    # stationary 노이즈 제거 (가벼운 설정 - 음성 왜곡 최소화)
    reduced = nr.reduce_noise(
        y=audio,
        sr=framerate,
        stationary=True,
        prop_decrease=0.6,
        n_fft=1024,
    )

    # 다시 int16으로 변환
    reduced_int16 = np.clip(reduced, -32768, 32767).astype(np.int16)

    # 같은 경로에 덮어쓰기
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(reduced_int16.tobytes())

    logger.info("노이즈 제거 적용 완료")
    return wav_path
