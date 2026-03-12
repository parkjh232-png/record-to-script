"""LLM 기반 전사 후교정 - 맥락 인식 교정, 구두점 삽입, 도메인 용어 교정."""

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from .config import TranscribedSegment

logger = logging.getLogger(__name__)

# 청크당 최대 세그먼트 수 (API 호출 비용/속도 균형)
_CHUNK_SIZE = 30
# 청크 간 오버랩 (맥락 연속성 확보)
_OVERLAP = 3


def _read_api_key_file() -> tuple:
    """프로젝트 디렉토리의 'API key.txt' 파일에서 API 키를 읽는다.

    Returns:
        (api_key, api_provider) 튜플. 파일이 없거나 읽기 실패 시 (None, None).
    """
    key_file = Path(__file__).parent.parent / "API key.txt"
    if not key_file.exists():
        return (None, None)

    try:
        key = key_file.read_text(encoding="utf-8").strip()
        if not key:
            return (None, None)

        # 키 형식으로 provider 자동 감지
        if key.startswith("sk-ant-"):
            logger.info("API key.txt에서 Anthropic API 키 로드")
            return (key, "anthropic")
        elif key.startswith("sk-"):
            logger.info("API key.txt에서 OpenAI API 키 로드")
            return (key, "openai")
        else:
            logger.warning("API key.txt의 키 형식을 인식할 수 없습니다.")
            return (None, None)
    except Exception as e:
        logger.warning("API key.txt 읽기 실패: %s", e)
        return (None, None)


def _get_api_client(api_key: str = None, api_provider: str = None):
    """사용 가능한 LLM API 클라이언트를 반환한다. (anthropic 우선, openai 대안)

    우선순위:
        1. 런타임에 입력받은 API 키 (api_key + api_provider)
        2. 환경변수 (ANTHROPIC_API_KEY / OPENAI_API_KEY)
        3. 프로젝트 디렉토리의 'API key.txt' 파일

    Args:
        api_key: 런타임에 입력받은 API 키 (환경변수보다 우선)
        api_provider: 런타임에 지정된 provider ("anthropic" 또는 "openai")
    """
    # 런타임 키가 있으면 우선 사용
    if api_key and api_provider:
        if api_provider == "anthropic":
            try:
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                return ("anthropic", client)
            except ImportError:
                logger.warning("anthropic 패키지 미설치. pip install anthropic")
        elif api_provider == "openai":
            try:
                import openai
                client = openai.OpenAI(api_key=api_key)
                return ("openai", client)
            except ImportError:
                logger.warning("openai 패키지 미설치. pip install openai")

    # 1) Anthropic Claude (환경변수)
    env_key = os.environ.get("ANTHROPIC_API_KEY")
    if env_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=env_key)
            return ("anthropic", client)
        except ImportError:
            logger.warning("anthropic 패키지 미설치. pip install anthropic")

    # 2) OpenAI (환경변수)
    env_key = os.environ.get("OPENAI_API_KEY")
    if env_key:
        try:
            import openai
            client = openai.OpenAI(api_key=env_key)
            return ("openai", client)
        except ImportError:
            logger.warning("openai 패키지 미설치. pip install openai")

    # 3) API key.txt 파일
    file_key, file_provider = _read_api_key_file()
    if file_key and file_provider:
        if file_provider == "anthropic":
            try:
                import anthropic
                client = anthropic.Anthropic(api_key=file_key)
                return ("anthropic", client)
            except ImportError:
                logger.warning("anthropic 패키지 미설치. pip install anthropic")
        elif file_provider == "openai":
            try:
                import openai
                client = openai.OpenAI(api_key=file_key)
                return ("openai", client)
            except ImportError:
                logger.warning("openai 패키지 미설치. pip install openai")

    return (None, None)


def _build_system_prompt(
    domain_terms: Optional[List[str]] = None,
    speaker_names: Optional[Dict[str, str]] = None,
    speaker_titles: Optional[Dict[str, str]] = None,
    meeting_context: Optional[str] = None,
    language: Optional[str] = None,
) -> str:
    """LLM 후교정용 시스템 프롬프트를 구축한다."""
    prompt = """당신은 한국어 회의 녹취록 전문 교정 편집자입니다.
음성인식(STT) 결과물을 교정하는 것이 당신의 역할입니다.

## 교정 규칙

1. **음성인식 오류 교정**: 문맥상 명백한 오인식을 교정합니다.
   - 예: "배하 선별" → "배아 선별", "알료" → "RUO", "오사이트" → "Oocyte"
   - 예: "키곱스" → "킥오프", "반성리" → "반석이" 또는 문맥에 맞는 이름
   - 한국어-영어 코드스위칭이 자연스러운 회의에서 영어 전문용어를 올바르게 복원
2. **구두점 삽입**: 자연스러운 위치에 마침표(.), 쉼표(,), 물음표(?) 삽입
   - 문장 끝에 적절한 종결부호 추가
   - 나열/접속 위치에 쉼표 추가
3. **환각/노이즈 제거**: STT가 생성한 의미 없는 외국어, 반복, 노이즈 텍스트 제거
   - 빈 발화가 되면 해당 줄을 [REMOVE]로 표시
4. **자연스러운 문장 정리**: 지나치게 파편화된 발화를 자연스럽게 정리
   - 단, 원래 발화의 의미와 뉘앙스를 절대 변경하지 않음
   - 구어체 특유의 표현(~거든요, ~잖아요 등)은 유지
5. **인명 일관성 교정**: 같은 사람을 지칭하는 다양한 오인식을 통일합니다.
   - 화자 이름이 제공된 경우, 음운적으로 유사한 오인식을 올바른 이름으로 교정
   - 예: 화자 "항훈"이 있으면 "항원", "학원", "하원", "황호" → "항훈"으로 통일
   - 예: 화자 "준형"이 있으면 "준영", "주영" → "준형"으로 통일
   - 문맥상 특정 인물을 지칭하는 것이 명확하면 교정
6. **화자 라벨 유지**: 화자 이름/번호는 절대 변경하지 않음
7. **타임스탬프 유지**: 시간 정보는 절대 변경하지 않음

## 출력 형식

입력과 동일한 형식으로 교정된 텍스트만 출력합니다.
각 줄: [시작시간 → 끝시간] 화자: 교정된 텍스트
삭제할 줄: [REMOVE]
추가 설명이나 주석은 절대 붙이지 마세요."""

    if meeting_context:
        prompt += f"\n\n## 회의 맥락\n{meeting_context}"
        prompt += "\n이 맥락을 참고하여 해당 주제와 관련된 용어가 올바르게 교정되도록 하세요."

    if domain_terms:
        terms_str = ", ".join(domain_terms)
        prompt += f"\n\n## 도메인 전문용어 (반드시 이 표기를 사용)\n{terms_str}"

    if speaker_names:
        # 직책 정보가 있으면 이름과 함께 표시
        name_parts = []
        for k, v in speaker_names.items():
            title = speaker_titles.get(v, "") if speaker_titles else ""
            if title:
                name_parts.append(f"{k}={v}({title})")
            else:
                name_parts.append(f"{k}={v}")
        names_str = ", ".join(name_parts)
        prompt += f"\n\n## 화자 정보\n{names_str}"

        if speaker_titles:
            prompt += "\n직책/호칭 관련 오인식도 교정하세요."
            prompt += "\n예: '팀장님'이 '팀정님', '팀짱님'으로 오인식될 수 있습니다."

        # 인명 일관성 교정 힌트
        name_values = list(speaker_names.values())
        if name_values:
            prompt += "\n\n## 인명 교정 힌트"
            prompt += "\n대화 중 다른 참석자를 호칭할 때 STT가 이름을 잘못 인식하는 경우가 많습니다."
            prompt += "\n위 화자 이름 목록을 참고하여, 문맥상 특정 화자를 지칭하는 유사 발음을 올바른 이름으로 교정하세요."
            prompt += f"\n참석자 이름: {', '.join(name_values)}"

    return prompt


def _format_chunk_for_llm(segments: List[TranscribedSegment]) -> str:
    """세그먼트 청크를 LLM 입력 텍스트로 변환한다."""
    lines = []
    for seg in segments:
        start_h = int(seg.start // 3600)
        start_m = int((seg.start % 3600) // 60)
        start_s = int(seg.start % 60)
        end_h = int(seg.end // 3600)
        end_m = int((seg.end % 3600) // 60)
        end_s = int(seg.end % 60)
        ts_start = f"{start_h:02d}:{start_m:02d}:{start_s:02d}"
        ts_end = f"{end_h:02d}:{end_m:02d}:{end_s:02d}"
        lines.append(f"[{ts_start} → {ts_end}] {seg.speaker}: {seg.text}")
    return "\n".join(lines)


def _parse_llm_response(
    response_text: str,
    original_segments: List[TranscribedSegment],
) -> List[TranscribedSegment]:
    """LLM 응답을 파싱하여 교정된 세그먼트 리스트로 변환한다."""
    lines = [l.strip() for l in response_text.strip().split("\n") if l.strip()]

    corrected = []
    # 원본 세그먼트와 1:1 매칭 시도
    seg_idx = 0
    for line in lines:
        if seg_idx >= len(original_segments):
            break

        if line == "[REMOVE]":
            seg_idx += 1
            continue

        # 타임스탬프 + 화자 + 텍스트 패턴 매칭
        match = re.match(
            r"\[[\d:]+\s*→\s*[\d:]+\]\s*([^:]+):\s*(.+)",
            line,
        )
        if match:
            text = match.group(2).strip()
            if text and text != "[REMOVE]":
                orig = original_segments[seg_idx]
                corrected.append(TranscribedSegment(
                    start=orig.start,
                    end=orig.end,
                    speaker=orig.speaker,
                    text=text,
                    is_overlap=orig.is_overlap,
                    is_uncertain=False,  # LLM 교정 후에는 uncertain 해제
                ))
            seg_idx += 1
        else:
            # 패턴 매칭 실패 시 원본 유지
            if seg_idx < len(original_segments):
                corrected.append(original_segments[seg_idx])
                seg_idx += 1

    # 매칭 안 된 나머지 원본 세그먼트 추가
    while seg_idx < len(original_segments):
        corrected.append(original_segments[seg_idx])
        seg_idx += 1

    return corrected


def _call_anthropic(client, system_prompt: str, user_text: str) -> str:
    """Anthropic Claude API를 호출한다."""
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        system=system_prompt,
        messages=[{"role": "user", "content": user_text}],
        temperature=0.1,
        timeout=120.0,
    )
    return response.content[0].text


def _call_openai(client, system_prompt: str, user_text: str) -> str:
    """OpenAI API를 호출한다."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=4096,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content


def correct_with_llm(
    segments: List[TranscribedSegment],
    domain_terms: Optional[List[str]] = None,
    speaker_names: Optional[Dict[str, str]] = None,
    speaker_titles: Optional[Dict[str, str]] = None,
    meeting_context: Optional[str] = None,
    language: Optional[str] = None,
    progress_callback=None,
    api_key: str = None,
    api_provider: str = None,
) -> List[TranscribedSegment]:
    """
    LLM을 사용하여 전사 결과를 교정한다.

    API 키가 없으면 원본을 그대로 반환한다.

    Args:
        api_key: 런타임에 입력받은 API 키
        api_provider: 런타임에 지정된 provider ("anthropic" 또는 "openai")
        speaker_titles: 화자별 직책 (예: {"이준수": "팀장"})
        meeting_context: 회의 주제/맥락 설명
    """
    provider, client = _get_api_client(api_key=api_key, api_provider=api_provider)
    if client is None:
        logger.warning(
            "LLM API 키가 설정되지 않았습니다. 후교정을 건너뜁니다. "
            "ANTHROPIC_API_KEY 또는 OPENAI_API_KEY 환경변수를 설정하세요."
        )
        return segments

    logger.info("LLM 후교정 시작 (provider: %s, segments: %d)", provider, len(segments))

    system_prompt = _build_system_prompt(
        domain_terms=domain_terms,
        speaker_names=speaker_names,
        speaker_titles=speaker_titles,
        meeting_context=meeting_context,
        language=language,
    )

    call_fn = _call_anthropic if provider == "anthropic" else _call_openai

    # 청크 분할 (오버랩 포함 - 맥락 연속성 확보)
    chunks = []
    i = 0
    while i < len(segments):
        end = min(i + _CHUNK_SIZE, len(segments))
        chunks.append((i, end))
        if end >= len(segments):
            break
        i = end - _OVERLAP  # 이전 청크 마지막 _OVERLAP개를 다음 청크에 포함

    all_corrected = []
    total_chunks = len(chunks)

    for chunk_idx, (start_idx, end_idx) in enumerate(chunks):
        chunk_segments = segments[start_idx:end_idx]
        user_text = _format_chunk_for_llm(chunk_segments)

        if progress_callback:
            progress_callback("llm_correction", chunk_idx / total_chunks)

        try:
            response_text = call_fn(client, system_prompt, user_text)
            corrected_chunk = _parse_llm_response(response_text, chunk_segments)

            # 오버랩 영역 중복 제거: 첫 번째 청크가 아니면 앞쪽 오버랩 부분 제거
            if chunk_idx > 0 and _OVERLAP > 0:
                corrected_chunk = corrected_chunk[_OVERLAP:]

            all_corrected.extend(corrected_chunk)
            logger.info(
                "LLM 교정 청크 %d/%d 완료: %d → %d 세그먼트",
                chunk_idx + 1, total_chunks,
                len(chunk_segments), len(corrected_chunk),
            )
        except Exception as e:
            logger.warning(
                "LLM 교정 청크 %d 실패, 원본 유지: %s", chunk_idx + 1, e,
            )
            # 실패 시에도 오버랩 중복 제거
            if chunk_idx > 0 and _OVERLAP > 0:
                all_corrected.extend(chunk_segments[_OVERLAP:])
            else:
                all_corrected.extend(chunk_segments)

    if progress_callback:
        progress_callback("llm_correction", 1.0)

    logger.info("LLM 후교정 완료: %d → %d 세그먼트", len(segments), len(all_corrected))
    return all_corrected
