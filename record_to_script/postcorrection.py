"""후교정 모듈 - 한국어 STT 공통 오인식 패턴 및 도메인 용어 교정."""

import logging
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Set

from .config import CorrectionLog, TranscribedSegment

logger = logging.getLogger(__name__)


# === 음운 유사도 기반 자동 교정 ===

# 한국어 자모 분해 테이블 (초성, 중성, 종성)
_CHOSEONG = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
_JUNGSEONG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
_JONGSEONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

# 음운 유사 자모 그룹 (STT에서 혼동되기 쉬운 자음/모음)
_SIMILAR_CHOSEONG = {
    "ㅂ": {"ㅃ", "ㅍ", "ㅁ"},
    "ㅃ": {"ㅂ", "ㅍ"},
    "ㅍ": {"ㅂ", "ㅃ"},
    "ㅁ": {"ㅂ", "ㅁ"},
    "ㄷ": {"ㄸ", "ㅌ"},
    "ㄸ": {"ㄷ", "ㅌ"},
    "ㅌ": {"ㄷ", "ㄸ"},
    "ㄱ": {"ㄲ", "ㅋ"},
    "ㄲ": {"ㄱ", "ㅋ"},
    "ㅋ": {"ㄱ", "ㄲ"},
    "ㅅ": {"ㅆ", "ㅈ"},
    "ㅆ": {"ㅅ"},
    "ㅈ": {"ㅉ", "ㅊ", "ㅅ"},
    "ㅉ": {"ㅈ", "ㅊ"},
    "ㅊ": {"ㅈ", "ㅉ"},
    "ㅎ": {"ㅇ"},
    "ㅇ": {"ㅎ"},
    "ㄴ": {"ㄹ"},
    "ㄹ": {"ㄴ"},
}

_SIMILAR_JUNGSEONG = {
    "ㅏ": {"ㅑ", "ㅓ"},
    "ㅑ": {"ㅏ"},
    "ㅓ": {"ㅏ", "ㅕ", "ㅗ"},
    "ㅕ": {"ㅓ", "ㅛ"},
    "ㅗ": {"ㅓ", "ㅜ"},
    "ㅜ": {"ㅗ", "ㅡ"},
    "ㅡ": {"ㅜ", "ㅣ"},
    "ㅣ": {"ㅡ", "ㅢ"},
    "ㅐ": {"ㅔ", "ㅏ"},
    "ㅔ": {"ㅐ", "ㅓ"},
    "ㅢ": {"ㅣ", "ㅡ"},
}


def _decompose_hangul(char: str):
    """한글 한 글자를 초성, 중성, 종성으로 분해한다."""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // 588
    jung = (code % 588) // 28
    jong = code % 28
    return (_CHOSEONG[cho], _JUNGSEONG[jung], _JONGSEONG[jong])


def _phonetic_similarity(word_a: str, word_b: str) -> float:
    """
    두 한국어 단어의 음운 유사도를 0.0~1.0으로 계산한다.
    자모 단위로 비교하며, 유사 자모는 부분 점수를 부여한다.
    """
    # 영문자는 대소문자 무시 비교
    if word_a.isascii() and word_b.isascii():
        a_lower, b_lower = word_a.lower(), word_b.lower()
        if len(a_lower) == 0 or len(b_lower) == 0:
            return 0.0
        matches = sum(1 for ca, cb in zip(a_lower, b_lower) if ca == cb)
        return matches / max(len(a_lower), len(b_lower))

    # 한글 자모 분해
    jamo_a = []
    jamo_b = []
    for ch in word_a:
        d = _decompose_hangul(ch)
        if d:
            jamo_a.extend(d)
        else:
            jamo_a.append(ch)
    for ch in word_b:
        d = _decompose_hangul(ch)
        if d:
            jamo_b.extend(d)
        else:
            jamo_b.append(ch)

    if not jamo_a or not jamo_b:
        return 0.0

    max_len = max(len(jamo_a), len(jamo_b))

    score = 0.0
    for ja, jb in zip(jamo_a, jamo_b):
        if ja == jb:
            score += 1.0
        elif ja in _SIMILAR_CHOSEONG and jb in _SIMILAR_CHOSEONG.get(ja, set()):
            score += 0.6
        elif ja in _SIMILAR_JUNGSEONG and jb in _SIMILAR_JUNGSEONG.get(ja, set()):
            score += 0.6
        # 종성 유무 차이는 가벼운 감점
        elif ja == "" or jb == "":
            score += 0.3

    return score / max_len


def generate_phonetic_corrections(
    domain_terms: List[str],
    segments: List[TranscribedSegment],
    similarity_threshold: float = 0.65,
    min_occurrences: int = 2,
) -> Dict[str, str]:
    """
    전사 결과에서 도메인 용어와 음운적으로 유사한 오인식 단어를 찾아
    자동 교정 규칙을 생성한다.

    예: domain_terms에 "PSF"가 있고 전사에 "PCF"가 반복 출현 → "PCF" → "PSF"
    예: domain_terms에 "수차"가 있고 전사에 "숫차"가 반복 출현 → "숫차" → "수차"
    """
    if not domain_terms or not segments:
        return {}

    # 한국어 조사 패턴 (단어 뒤에 붙는 조사를 분리하기 위함)
    _JOSA_RE = re.compile(
        r"^(.+?)(은|는|이|가|을|를|의|에|에서|으로|로|와|과|도|만|까지|부터|에게|한테|께|처럼|보다|라고|이라고|라는|이라는|랑|이랑|하고|해서|니까|거든|잖아|라서|이라서|이면|면)$"
    )

    # 전사 텍스트에서 단어 빈도 추출 (조사 분리)
    word_counter: Counter = Counter()
    for seg in segments:
        # 공백, 쉼표, 마침표 기준 분리
        words = re.split(r"[\s,.\?!]+", seg.text)
        for w in words:
            w = w.strip()
            if len(w) < 2:
                continue
            # 조사 분리: 어근 형태로 카운트 (원형은 중복 카운트하지 않음)
            m = _JOSA_RE.match(w)
            if m:
                stem = m.group(1)
                if len(stem) >= 2 and stem != w:
                    word_counter[stem] += 1
                else:
                    word_counter[w] += 1
            else:
                word_counter[w] += 1

    corrections = {}

    for term in domain_terms:
        term_clean = term.strip()
        if len(term_clean) < 2:
            continue

        for word, count in word_counter.items():
            # 이미 정확히 일치하면 스킵
            if word == term_clean or word.lower() == term_clean.lower():
                continue

            # 길이 차이가 너무 크면 스킵
            if abs(len(word) - len(term_clean)) > 2:
                continue

            sim = _phonetic_similarity(word, term_clean)
            if sim >= similarity_threshold and count >= min_occurrences:
                # 이미 다른 term에 매핑되어 있으면 유사도 높은 쪽 우선
                if word not in corrections:
                    # 정규식으로 조사 포함 형태도 교정
                    # "숫차" → "수차" 뿐 아니라 "숫차를", "숫차의" 등도 교정
                    pattern = re.escape(word)
                    corrections[pattern] = term_clean
                    logger.info(
                        "음운 유사 자동 교정: '%s' → '%s' (유사도: %.2f, 출현: %d회)",
                        word, term_clean, sim, count,
                    )

    return corrections

# 한국어 Whisper 공통 오인식 패턴 (음가 유사 오류)
# key: 오인식 패턴 (regex), value: 교정값
_COMMON_CORRECTIONS = {
    # 비즈니스/회의 용어
    r"페이로그": "회의록",
    r"원더(?=\s|$|를|가|의|에)": "언더",
    r"킹오프": "킥오프",
    r"킹 오프": "킥오프",
    r"키호프": "킥오프",
    r"킵오프": "킥오프",
    r"키워프": "킥오프",
    r"키오프": "킥오프",
    r"겨포(?=\s*하)": "킥오프",
    r"키보드(?=\s*때)": "킥오프",
    r"큐브(?=\s*판담)": "킥오프",
    r"터칭": "코칭",
    r"시코젝트": "프로젝트",
    # 조사/어미 오인식
    r"거든여": "거든요",
    r"했구여": "했구요",
    r"인거져": "인거죠",
    r"그쵸": "그죠",
    # 숫자+단위 오인식
    r"(\d+)\s*억\s*원더": r"\1억 언더",
}

# 한국어 의료/IVF 도메인 오인식 패턴
_MEDICAL_CORRECTIONS = {
    r"배하\s*선물": "배아 선별",
    r"배아\s*선물": "배아 선별",
    r"배하\s*선별": "배아 선별",
    r"란저\s*선물": "난자 선별",
    r"난저\s*선물": "난자 선별",
    r"란저\s*선별": "난자 선별",
    r"체외\s*수정": "체외수정",
    r"시험관\s*아기": "시험관 아기",
    r"배란\s*유도": "배란유도",
    r"냉동\s*배아": "냉동배아",
    r"착상\s*전\s*유전": "착상전 유전",
    r"자궁\s*내막": "자궁내막",
    r"호르몬\s*주사": "호르몬 주사",
    r"에이엠에이치": "AMH",
    r"아이비에프": "IVF",
    r"아이 비 에프": "IVF",
    r"FUTILITY": "Fertility",
    r"futility": "fertility",
    r"란저\s*선멸": "난자 선별",
    r"메아\s*선멸": "배아 선별",
    r"배하\s*선병": "배아 선별",
    r"버틸이": "Fertility",
    r"포틸리티": "Fertility",
    r"피트로와이프": "Vitrolife",
}


def build_correction_map(
    domain_terms: Optional[List[str]] = None,
    user_rules: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    교정 규칙 맵을 구축한다.

    공통 교정 + 도메인 용어 기반 자동 생성 + 사용자 직접 규칙 병합.
    사용자 규칙이 가장 높은 우선순위를 가짐.
    """
    rules = {}

    # 1. 공통 오인식 패턴
    rules.update(_COMMON_CORRECTIONS)

    # 2. 의료 도메인 패턴 (도메인 용어에 의료 관련 키워드 포함 시 활성화)
    if domain_terms:
        terms_str = " ".join(domain_terms).lower()
        medical_keywords = ["ivf", "배아", "난자", "체외수정", "시험관", "의료", "병원", "진료"]
        if any(kw in terms_str for kw in medical_keywords):
            rules.update(_MEDICAL_CORRECTIONS)
            logger.info("의료 도메인 교정 규칙 활성화됨")

    # 3. 도메인 용어로부터 자동 교정 규칙 생성
    # 도메인 용어를 initial_prompt와 함께 사용하여 Whisper가 올바르게 인식하도록 유도
    # 추가로, 공백 포함/미포함 변형을 자동 생성
    if domain_terms:
        for term in domain_terms:
            # 2글자 이상 한국어 용어에 대해 공백 변형 교정
            clean = term.strip()
            if len(clean) >= 4 and " " in clean:
                # "배아 선별" → "배아선별"도 허용, 반대도
                no_space = clean.replace(" ", "")
                # 이미 교정 규칙에 없으면 추가 (정규화)
                if no_space not in rules and no_space != clean:
                    rules[re.escape(no_space)] = clean

    # 4. 사용자 직접 규칙 (최우선)
    if user_rules:
        rules.update(user_rules)
        logger.info("사용자 교정 규칙 %d개 적용", len(user_rules))

    return rules


def apply_corrections(
    segments: List[TranscribedSegment],
    correction_map: Dict[str, str],
    correction_log: CorrectionLog = None,
) -> List[TranscribedSegment]:
    """
    전사 결과에 교정 규칙을 적용한다.

    Args:
        segments: 전사된 세그먼트 리스트
        correction_map: {패턴: 교정값} 딕셔너리

    Returns:
        교정된 세그먼트 리스트
    """
    if not correction_map:
        return segments

    # 정규식 패턴 사전 컴파일
    compiled_rules = []
    for pattern, replacement in correction_map.items():
        try:
            compiled_rules.append((re.compile(pattern), replacement))
        except re.error as e:
            logger.warning(
                "잘못된 교정 패턴 무시 (교정 '%s'→'%s' 미적용): %s",
                pattern, replacement, e,
            )

    total_corrections = 0
    corrected_segments = []

    for i, seg in enumerate(segments):
        new_text = seg.text
        seg_corrections = 0

        for regex, replacement in compiled_rules:
            new_text, count = regex.subn(replacement, new_text)
            seg_corrections += count

        if seg_corrections > 0:
            total_corrections += seg_corrections
            if correction_log:
                correction_log.add("rule", i, seg.text, new_text)
            logger.debug(
                "교정 적용 (%d건): '%s' → '%s'",
                seg_corrections, seg.text[:50], new_text[:50],
            )

        corrected_segments.append(TranscribedSegment(
            start=seg.start,
            end=seg.end,
            speaker=seg.speaker,
            text=new_text,
            is_overlap=seg.is_overlap,
            is_uncertain=seg.is_uncertain,
        ))

    if total_corrections > 0:
        logger.info("총 %d건의 교정 적용됨", total_corrections)

    return corrected_segments


def _count_tokens(text: str, tokenizer) -> int:
    """Whisper 토크나이저로 정확한 토큰 수를 반환한다."""
    try:
        encoded = tokenizer.encode(text)
        return len(encoded.ids)
    except Exception as e:
        # fallback: 한국어 ~1.0 토큰/글자, 영어/숫자 ~0.4 토큰/글자
        logger.debug("토크나이저 사용 불가, 문자 기반 추정 사용: %s", e)
        korean_count = sum(1 for c in text if '\uAC00' <= c <= '\uD7A3')
        other_count = len(text) - korean_count
        return int(korean_count * 1.0 + other_count * 0.4)


def build_enhanced_prompt(
    base_prompt: Optional[str] = None,
    domain_terms: Optional[List[str]] = None,
    language: Optional[str] = None,
    meeting_context: Optional[str] = None,
    max_tokens: int = 200,
    tokenizer=None,
) -> Optional[str]:
    """
    도메인 용어를 포함한 향상된 initial_prompt를 구축한다.

    Whisper의 initial_prompt는 이전 발화 맥락처럼 작동하므로,
    도메인 용어를 자연스러운 문장 형태로 포함시켜야 효과적이다.

    max_tokens: Whisper 디코더의 최대 위치 인코딩은 448이며,
    생성 여유를 남기기 위해 프롬프트는 200토큰 이내로 제한한다.
    tokenizer: faster-whisper의 hf_tokenizer (정확한 토큰 수 카운팅용)
    """
    base_parts = []

    # 한국어 맥락 기본 프레임 - Whisper에 한국어 문맥을 강하게 제공
    if language == "ko" or language is None:
        base_parts.append("이것은 한국어 회의 녹취록입니다. 참석자들이 업무에 대해 논의합니다.")

    # 회의 맥락 (Whisper에 주제 힌트 제공)
    if meeting_context:
        base_parts.append(meeting_context)

    # 사용자가 직접 지정한 프롬프트
    if base_prompt:
        base_parts.append(base_prompt)

    # 도메인 용어 — 토큰 한도 내에서 최대한 포함
    terms_to_use = list(domain_terms) if domain_terms else []

    def _build_prompt(terms):
        parts = list(base_parts)
        if terms:
            parts.append(f"주요 용어와 고유명사: {', '.join(terms)}.")
            if len(terms) >= 2:
                parts.append(f"{terms[0]}에 대해서 {terms[1]} 관련 논의를 진행합니다.")
        return " ".join(parts) if parts else None

    prompt = _build_prompt(terms_to_use)
    if not prompt:
        return None

    # 토큰 수 제한 — 초과 시 도메인 용어를 뒤에서부터 제거
    def _token_count(text):
        if tokenizer:
            return _count_tokens(text, tokenizer)
        return int(len(text) * 0.7)  # fallback 추정

    token_count = _token_count(prompt)
    if token_count > max_tokens and terms_to_use:
        logger.warning(
            "Initial prompt 토큰 초과 (%d > %d), 도메인 용어 축소 중...",
            token_count, max_tokens,
        )
        # 도메인 용어를 뒤에서부터 하나씩 제거
        while terms_to_use and _token_count(_build_prompt(terms_to_use)) > max_tokens:
            terms_to_use.pop()
        prompt = _build_prompt(terms_to_use)
        if not prompt:
            prompt = " ".join(base_parts)
        logger.info("축소 후 도메인 용어 %d개 유지, 토큰 수: %d", len(terms_to_use), _token_count(prompt))

    # 도메인 용어 전부 제거해도 초과하면 글자 단위 truncation (최후 수단)
    if _token_count(prompt) > max_tokens:
        max_chars = max_tokens * 3 // 2  # 보수적: 1.5자/토큰
        logger.warning("기본 프롬프트도 토큰 초과, %d자로 잘라냅니다.", max_chars)
        prompt = prompt[:max_chars]

    return prompt
