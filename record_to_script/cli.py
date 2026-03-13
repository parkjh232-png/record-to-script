"""CLI 진입점 - 대화형 + argparse 기반 명령줄 인터페이스."""

import argparse
import getpass
import logging
import os
import sys
import time
from pathlib import Path

from .config import OUTPUT_FORMATS, PipelineConfig, SUPPORTED_FORMATS, WHISPER_MODELS
from .llm_correction import read_api_key_file

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="record-to-script",
        description="회의 녹음을 화자분리 타임스탬프 스크립트로 변환합니다.",
    )

    # 필수 인자
    parser.add_argument(
        "audio",
        type=Path,
        nargs="?",
        default=None,
        help="오디오 파일 경로 (wav, mp3, m4a, ogg, flac, wma, aac)",
    )

    # 출력 옵션
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="출력 파일 경로 (미지정 시 자동 생성)",
    )
    parser.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        default="txt",
        dest="output_format",
        help="출력 포맷 (기본: txt)",
    )

    # Whisper 옵션
    parser.add_argument(
        "--model",
        choices=WHISPER_MODELS,
        default=None,
        help="Whisper 모델 크기",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="오디오 언어 코드 (예: ko, en). 미지정 시 자동감지",
    )
    parser.add_argument(
        "--initial-prompt",
        default=None,
        help="Whisper 초기 프롬프트 (도메인 용어 인식 향상용)",
    )

    # 화자분리 옵션
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace 토큰 (또는 HF_TOKEN 환경변수 사용)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="정확한 화자 수 (화자분리 정확도 향상)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="최소 화자 수",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="최대 화자 수",
    )

    # 화자 이름 매핑
    parser.add_argument(
        "--speaker-map",
        default=None,
        help="화자 이름 매핑 (예: 'Speaker1=이준수,Speaker2=김태호')",
    )

    # 도메인 용어 및 교정
    parser.add_argument(
        "--domain-terms",
        default=None,
        help="도메인 전문 용어 목록 (쉼표 구분, 예: '배아 선별,난자 선별,체외수정,IVF')",
    )
    parser.add_argument(
        "--terms-file",
        type=Path,
        default=None,
        help="도메인 용어 파일 경로 (terms_*.txt). --domain-terms와 병합됨",
    )
    parser.add_argument(
        "--context",
        default=None,
        help="회의 주제/맥락 설명 (예: 'HT-X1 신제품 출시 관련 기술 검토')",
    )
    parser.add_argument(
        "--correction-rules",
        default=None,
        help="사용자 교정 규칙 (쉼표 구분, 예: '배하선물=배아 선별,란저선물=난자 선별')",
    )

    # 처리 옵션
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="처리 디바이스 (기본: auto)",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.0,
        help="같은 화자 구간 병합 최대 갭 (초, 기본: 1.0)",
    )

    # 클러스터링 옵션
    parser.add_argument(
        "--clustering-threshold",
        type=float,
        default=None,
        help="pyannote 클러스터링 임계값 (기본: None=자동). 0.5-0.6은 화자 분리를 세밀하게 함",
    )

    # LLM 후교정 옵션
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="LLM 후교정 비활성화 (ANTHROPIC_API_KEY 또는 OPENAI_API_KEY 필요)",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Whisper condition_on_previous_text 비활성화 (환각 많을 때 사용)",
    )

    # 모드 옵션
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="대화형 모드 비활성화 (모든 옵션을 인자로 전달)",
    )

    # 로깅
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="상세 로그 출력",
    )

    return parser


def _prompt(question: str, default: str = "", options: list = None) -> str:
    """대화형 프롬프트. Enter로 기본값 선택."""
    if options:
        opt_str = " / ".join(options)
        suffix = f" [{opt_str}]"
    elif default:
        suffix = f" [{default}]"
    else:
        suffix = ""

    try:
        answer = input(f"  {question}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return answer if answer else default


def _setup_api_key(args) -> tuple:
    """API 키를 확인/입력받아 (enable_llm, api_key, api_provider) 튜플을 반환한다.

    우선순위:
    1. --no-llm 플래그 → LLM 비활성화
    2. 환경변수 ANTHROPIC_API_KEY / OPENAI_API_KEY → 자동 사용
    3. 대화형 입력 → 사용자가 직접 키 입력 또는 스킵
    """
    if args.no_llm:
        return False, None, None

    # 환경변수 확인
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("  [OK] ANTHROPIC_API_KEY 환경변수 감지 → LLM 교정 활성화")
        return True, None, None  # 환경변수 사용
    if os.environ.get("OPENAI_API_KEY"):
        print("  [OK] OPENAI_API_KEY 환경변수 감지 → LLM 교정 활성화")
        return True, None, None

    # API key.txt 파일 확인
    file_key, file_provider = read_api_key_file()
    if file_key and file_provider:
        provider_name = "Anthropic" if file_provider == "anthropic" else "OpenAI"
        print(f"  [OK] API key.txt 파일 감지 ({provider_name}) → LLM 교정 활성화")
        return True, file_key, file_provider

    # 대화형 입력
    print("  LLM 후교정을 사용하면 전사 품질이 크게 향상됩니다.")
    print("  지원 API: Anthropic Claude (권장) / OpenAI GPT")
    print()
    print("    1) Anthropic API 키 입력")
    print("    2) OpenAI API 키 입력")
    print("    3) LLM 없이 진행 (기본 전사만)")
    choice = _prompt("선택", "3", ["1", "2", "3"])

    if choice == "1":
        key = getpass.getpass("  Anthropic API Key (입력 시 표시되지 않음): ").strip()
        if key:
            if not key.startswith("sk-ant-"):
                print("  [!] Anthropic API 키는 보통 'sk-ant-'로 시작합니다. 키를 확인해주세요.")
                retry = _prompt("그래도 이 키를 사용할까요? (Y/n)", "n")
                if retry.lower() not in ("y", "yes"):
                    print("  → LLM 교정 없이 진행")
                    return False, None, None
            print("  [OK] Anthropic API 키 설정 완료")
            return True, key, "anthropic"
        else:
            print("  → 키 미입력, LLM 교정 없이 진행")
            return False, None, None
    elif choice == "2":
        key = getpass.getpass("  OpenAI API Key (입력 시 표시되지 않음): ").strip()
        if key:
            if key.startswith("sk-ant-"):
                print("  [!] Anthropic API 키로 보입니다. OpenAI 키를 입력해주세요.")
            elif not key.startswith("sk-"):
                print("  [!] OpenAI API 키는 보통 'sk-'로 시작합니다. 키를 확인해주세요.")
                retry = _prompt("그래도 이 키를 사용할까요? (Y/n)", "n")
                if retry.lower() not in ("y", "yes"):
                    print("  → LLM 교정 없이 진행")
                    return False, None, None
            print("  [OK] OpenAI API 키 설정 완료")
            return True, key, "openai"
        else:
            print("  → 키 미입력, LLM 교정 없이 진행")
            return False, None, None
    else:
        print("  → LLM 교정 없이 진행")
        return False, None, None


def _interactive_setup(args) -> PipelineConfig:
    """대화형으로 설정을 수집한다."""
    print()
    print("=" * 50)
    print("  Record to Script - 회의 녹취록 변환")
    print("=" * 50)
    print()

    # 0. API 키 설정 (가장 먼저)
    enable_llm, api_key, api_provider = _setup_api_key(args)
    print()

    # 1. 오디오 파일
    audio_path = args.audio
    if not audio_path:
        raw = _prompt("오디오 파일 경로")
        if not raw:
            print("오류: 오디오 파일을 지정해주세요.", file=sys.stderr)
            sys.exit(1)
        # 따옴표 제거 (드래그 앤 드롭 시 붙는 경우)
        audio_path = Path(raw.strip("\"'"))

    if not audio_path.exists():
        print(f"오류: 파일을 찾을 수 없습니다: {audio_path}", file=sys.stderr)
        sys.exit(1)

    print(f"  파일: {audio_path.name}")
    print()

    # 2. 모델 선택
    if args.model:
        model = args.model
    else:
        print("  모델 선택:")
        print("    1) small       - 빠름 (~2분), 품질 보통")
        print("    2) medium      - 균형 (~5분), 품질 양호")
        print("    3) large-v3    - 느림 (~8분), 최고 품질")
        print("    4) large-v3-turbo - 빠름 (~2분), 고품질  [기본]")
        print("    5) large-v3-turbo-ko - 빠름 (~2분), 한국어 특화")
        choice = _prompt("선택", "4", ["1", "2", "3", "4", "5"])
        model_map = {"1": "small", "2": "medium", "3": "large-v3", "4": "large-v3-turbo", "5": "large-v3-turbo-ko"}
        model = model_map.get(choice, "large-v3-turbo")
    print(f"  → 모델: {model}")
    print()

    # 3. 언어
    if args.language:
        language = args.language
    else:
        lang_input = _prompt(
            "주요 언어 (ko=한국어, en=영어, 빈칸=자동감지)", "ko"
        )
        language = lang_input if lang_input else None
    print(f"  → 언어: {language or '자동감지'}")
    print()

    # 4. 참가자 수
    if args.num_speakers:
        num_speakers = args.num_speakers
    else:
        num_input = _prompt("참가자 수 (모르면 빈칸)")
        num_speakers = int(num_input) if num_input.isdigit() else None
    if num_speakers:
        print(f"  → 참가자: {num_speakers}명")
    else:
        print("  → 참가자: 자동 감지")
    print()

    # 5. 용어 파일 + 도메인 용어
    initial_prompt = args.initial_prompt or None
    domain_terms = _parse_domain_terms(args.domain_terms) if args.domain_terms else []
    meeting_context = args.context or ""
    speaker_titles = {}
    terms_file_speaker_map = {}

    # 5a. 용어 파일 로딩 (--terms-file 또는 자동 탐색)
    # terms_common.txt는 항상 자동 병합
    selected_files = []
    terms_file = args.terms_file

    if terms_file:
        selected_files.append(terms_file)
    else:
        # 오디오 파일 주변에서 자동 탐색
        auto_found = _find_terms_files(audio_path)
        # common 파일은 분리 (항상 자동 로드 대상)
        common_files = [f for f in auto_found if f.name == "terms_common.txt"]
        chooseable = [f for f in auto_found if f.name != "terms_common.txt"]

        if chooseable:
            print("  용어 파일 감지:")
            for i, f in enumerate(chooseable, 1):
                desc = _read_terms_desc(f)
                if desc:
                    print(f"    {i}) {f.name}  - {desc}")
                else:
                    print(f"    {i}) {f.name}")
            print("  (복수 선택: 쉼표 구분, 예: 2,5)")
            choice = _prompt("사용할 파일 번호 (빈칸=사용 안 함)")
            if choice.strip():
                for num_str in choice.split(","):
                    num_str = num_str.strip()
                    if num_str.isdigit():
                        idx = int(num_str)
                        if 1 <= idx <= len(chooseable):
                            selected_files.append(chooseable[idx - 1])

        # common 파일은 다른 파일이 선택되었을 때 자동 병합
        if selected_files and common_files:
            selected_files = common_files + selected_files

    # 선택된 파일들 모두 로드 & 병합
    loaded_names = []
    all_names = []  # 참여자 명단 표시용
    for tf in selected_files:
        if not tf.exists():
            continue
        parsed = _parse_terms_file(tf)
        if parsed["terms"]:
            domain_terms = list(dict.fromkeys(domain_terms + parsed["terms"]))
        if parsed["context"] and not meeting_context:
            meeting_context = parsed["context"]
        if parsed["speaker_titles"]:
            speaker_titles.update(parsed["speaker_titles"])
        if parsed["speaker_map"]:
            terms_file_speaker_map.update(parsed["speaker_map"])
        for name_entry in parsed["names"]:
            name = name_entry.split("/")[0].strip()
            if name and name not in domain_terms:
                domain_terms.append(name)
            if name_entry not in all_names:
                all_names.append(name_entry)
        loaded_names.append(tf.name)

    if loaded_names:
        print(f"  [OK] 용어 파일 로드: {', '.join(loaded_names)}")
        if all_names:
            names_display = [n.split("/")[0] for n in all_names]
            print(f"    참여자: {', '.join(names_display)}")
        if meeting_context:
            print(f"    맥락: {meeting_context[:60]}...")
        print(f"    용어: {len(domain_terms)}개")
        print()

        # 5a-2. 추가 참여자 질문
        print("  이번 미팅에 추가 참여자가 있으면 입력하세요.")
        print("  (예: 김철수/SW팀, 이영희/광학팀)")
        extra = _prompt("추가 참여자 (없으면 빈칸)")
        if extra:
            for entry in extra.split(","):
                entry = entry.strip()
                if not entry:
                    continue
                if "/" in entry:
                    name, title = entry.split("/", 1)
                    name, title = name.strip(), title.strip()
                    if title:
                        speaker_titles[name] = title
                else:
                    name = entry
                if name and name not in domain_terms:
                    domain_terms.append(name)
                print(f"    + {entry}")
            print()

    # 5b. 용어 파일 없으면 직접 입력
    if not domain_terms and not initial_prompt:
        print("  전문 용어 / 고유명사를 입력하면 인식 정확도가 올라갑니다.")
        print("  (제품명, 사람이름, 약어 등을 쉼표로 구분)")
        terms_input = _prompt("도메인 용어 (없으면 빈칸)")
        if terms_input:
            domain_terms = _parse_domain_terms(terms_input)
    if domain_terms:
        print(f"  → 도메인 용어: {', '.join(domain_terms[:10])}", end="")
        if len(domain_terms) > 10:
            print(f" 외 {len(domain_terms) - 10}개")
        else:
            print()
    if initial_prompt:
        print(f"  → 프롬프트: {initial_prompt}")
    print()

    # 6. 회의 맥락
    if not meeting_context:
        print("  회의 주제/맥락을 한줄로 설명하면 LLM 교정 품질이 향상됩니다.")
        ctx_input = _prompt("회의 맥락 (없으면 빈칸)")
        if ctx_input:
            meeting_context = ctx_input
    if meeting_context:
        print(f"  → 맥락: {meeting_context}")
        print()

    # 사용자 교정 규칙
    correction_rules = _parse_speaker_map(args.correction_rules) if args.correction_rules else {}

    # 7. 출력 경로
    if args.output:
        output_path = args.output
    else:
        # 자동 생성: 입력파일명_script.txt
        default_output = audio_path.with_name(
            audio_path.stem + "_script." + args.output_format
        )
        out_input = _prompt(f"출력 파일 경로", str(default_output))
        output_path = Path(out_input)

    # 자동 권한 처리: 디렉토리 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 자동 권한 처리: 기존 파일 덮어쓰기 알림 (차단하지 않음)
    if output_path.exists():
        print(f"  [!] 기존 파일 덮어쓰기: {output_path}")
    print(f"  → 출력: {output_path}")
    print()

    # 8. 화자 이름 매핑 (직책 포함)
    speaker_map, cli_titles = _parse_speaker_with_titles(args.speaker_map)
    speaker_titles.update(cli_titles)

    # 용어 파일에서 가져온 speaker_map 병합 (CLI가 우선)
    for k, v in terms_file_speaker_map.items():
        if k not in speaker_map:
            speaker_map[k] = v

    if not speaker_map:
        print("  화자 이름과 직책을 지정하면 정확도가 향상됩니다.")
        print("  (예: Speaker1=이준수/팀장,Speaker2=김태호/대리)")
        print("  직책 생략 가능: Speaker1=이준수,Speaker2=김태호")
        map_input = _prompt("화자 매핑 (없으면 빈칸)")
        if map_input:
            speaker_map, input_titles = _parse_speaker_with_titles(map_input)
            speaker_titles.update(input_titles)
    if speaker_map:
        for k, v in speaker_map.items():
            title = speaker_titles.get(v, "")
            if title:
                print(f"  → {k} = {v} ({title})")
            else:
                print(f"  → {k} = {v}")
    print()

    # 설정 요약 후 자동 진행
    print("-" * 50)
    print("  설정 완료. 자동으로 처리를 시작합니다...")
    print()

    return PipelineConfig(
        audio_path=audio_path,
        output_path=output_path,
        whisper_model=model,
        device=args.device,
        hf_token=args.hf_token,
        num_speakers=num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        language=language,
        output_format=args.output_format,
        merge_gap=args.merge_gap,
        initial_prompt=initial_prompt,
        speaker_map=speaker_map if speaker_map else None,
        speaker_titles=speaker_titles if speaker_titles else None,
        domain_terms=domain_terms if domain_terms else None,
        correction_rules=correction_rules if correction_rules else None,
        meeting_context=meeting_context if meeting_context else None,
        clustering_threshold=args.clustering_threshold,
        enable_llm_correction=enable_llm,
        condition_on_previous_text=not args.no_context,
        api_key=api_key,
        api_provider=api_provider,
    )


def _parse_domain_terms(raw: str) -> list:
    """쉼표 구분 도메인 용어를 리스트로 파싱한다."""
    if not raw:
        return []
    return [t.strip() for t in raw.split(",") if t.strip()]


def _parse_terms_file(file_path: Path) -> dict:
    """용어 파일을 파싱한다.

    지원 형식:
        # 주석
        ## 섹션명 (용어/인명/회의 맥락 등)
        용어1, 용어2       (쉼표 구분)
        용어3              (줄 단위)

    Returns:
        {
            "terms": ["용어1", "용어2", ...],
            "names": ["이름1/직책", ...],
            "context": "회의 맥락 문장",
            "speaker_map": {"Speaker1": "이름", ...},
            "speaker_titles": {"이름": "직책", ...},
        }
    """
    result = {
        "terms": [],
        "names": [],
        "context": "",
        "speaker_map": {},
        "speaker_titles": {},
    }

    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            text = file_path.read_text(encoding="cp949")
        except (UnicodeDecodeError, OSError) as e:
            logger.warning("용어 파일 읽기 실패 (%s): %s", file_path.name, e)
            return result
    except OSError as e:
        logger.warning("용어 파일 열기 실패 (%s): %s", file_path.name, e)
        return result

    current_section = "terms"  # 기본 섹션
    _SECTION_MAP = {
        "용어": "terms", "terms": "terms", "키워드": "terms", "keywords": "terms",
        "제품": "terms", "기술": "terms", "product": "terms",
        "인명": "names", "참여자": "names", "참석자": "names",
        "names": "names", "participants": "names", "speakers": "names",
        "맥락": "context", "회의 맥락": "context", "context": "context",
        "주제": "context", "topic": "context",
        "화자": "speaker_map", "speaker map": "speaker_map",
    }

    for line in text.splitlines():
        line = line.strip()

        # 빈 줄 스킵
        if not line:
            continue

        # 주석 (# 으로 시작하지만 ## 아닌 것)
        if line.startswith("#") and not line.startswith("##"):
            continue

        # 섹션 헤더 (## ...)
        if line.startswith("##"):
            section_name = line.lstrip("#").strip().lower()
            # 부분 매칭으로 섹션 결정
            matched = False
            for key, val in _SECTION_MAP.items():
                if key in section_name:
                    current_section = val
                    matched = True
                    break
            if not matched:
                current_section = "terms"  # 모르는 섹션은 용어로
            continue

        # 내용 파싱
        if current_section == "terms":
            # 쉼표로 구분된 여러 용어 또는 줄 단위
            for term in line.split(","):
                term = term.strip()
                if term:
                    result["terms"].append(term)

        elif current_section == "names":
            # 형식: 이름/직책 또는 이름 또는 쉼표 구분
            for entry in line.split(","):
                entry = entry.strip()
                if not entry:
                    continue
                result["names"].append(entry)
                # 이름/직책 분리
                if "/" in entry:
                    name, title = entry.split("/", 1)
                    name, title = name.strip(), title.strip()
                    if name and title:
                        result["speaker_titles"][name] = title

        elif current_section == "context":
            # 회의 맥락은 줄을 연결
            if result["context"]:
                result["context"] += " " + line
            else:
                result["context"] = line

        elif current_section == "speaker_map":
            # Speaker1=이름 형식
            if "=" in line:
                for pair in line.split(","):
                    pair = pair.strip()
                    if "=" in pair:
                        key, value = pair.split("=", 1)
                        result["speaker_map"][key.strip()] = value.strip()

    # 중복 제거
    result["terms"] = list(dict.fromkeys(result["terms"]))
    return result


def _find_terms_files(audio_path: Path) -> list:
    """오디오 파일 주변에서 용어 파일을 자동 탐색한다.

    탐색 위치 (순서대로):
        1. 오디오 파일과 같은 디렉토리
        2. 프로젝트 루트 디렉토리
        3. 프로젝트 루트의 terms/ 디렉토리
    패턴: terms.txt, terms_*.txt
    """
    found = []
    search_dirs = [audio_path.parent]

    # 프로젝트 루트 (record_to_script 패키지의 부모)
    project_root = Path(__file__).parent.parent
    if project_root.resolve() != audio_path.parent.resolve():
        search_dirs.append(project_root)

    # terms/ 서브디렉토리
    terms_dir = project_root / "terms"
    if terms_dir.is_dir():
        search_dirs.append(terms_dir)

    for d in search_dirs:
        for pattern in ["terms.txt", "terms_*.txt"]:
            found.extend(sorted(d.glob(pattern)))

    # 중복 제거
    seen = set()
    unique = []
    for f in found:
        resolved = f.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(f)
    return unique


def _read_terms_desc(file_path: Path) -> str:
    """용어 파일의 첫 줄 주석에서 설명을 추출한다."""
    try:
        with open(file_path, encoding="utf-8") as f:
            first_line = f.readline().strip()
        if first_line.startswith("#"):
            return first_line.lstrip("#").strip()
    except OSError:
        pass
    return ""


def _parse_key_value_pairs(raw: str, separator: str = "=") -> list:
    """'key=value,key=value' 형식을 [(key, value), ...] 리스트로 파싱한다."""
    if not raw:
        return []
    pairs = []
    for pair in raw.split(","):
        pair = pair.strip()
        if separator not in pair:
            continue
        key, value = pair.split(separator, 1)
        pairs.append((key.strip(), value.strip()))
    return pairs


def _parse_speaker_map(raw: str) -> dict:
    """'Speaker1=이준수,Speaker2=김태호' 형식을 dict로 파싱한다."""
    return dict(_parse_key_value_pairs(raw))


def _parse_speaker_with_titles(raw: str) -> tuple:
    """'Speaker1=이준수/팀장,Speaker2=김태호/대리' 형식을 파싱한다.

    Returns:
        (speaker_map, speaker_titles) 튜플
    """
    pairs = _parse_key_value_pairs(raw)
    speaker_map = {}
    speaker_titles = {}
    for key, value in pairs:
        if "/" in value:
            name, title = value.split("/", 1)
            name, title = name.strip(), title.strip()
            speaker_map[key] = name
            if title:
                speaker_titles[name] = title
        else:
            speaker_map[key] = value
    return speaker_map, speaker_titles


def _direct_setup(args) -> PipelineConfig:
    """인자만으로 설정을 구성한다 (비대화형)."""
    if not args.audio:
        print("오류: 오디오 파일을 지정해주세요.", file=sys.stderr)
        sys.exit(1)

    audio_path = Path(args.audio) if not isinstance(args.audio, Path) else args.audio
    if not audio_path.exists():
        print("오류: 오디오 파일을 찾을 수 없습니다: %s" % audio_path, file=sys.stderr)
        sys.exit(1)
    if audio_path.suffix.lower() not in SUPPORTED_FORMATS:
        print(
            "오류: 지원하지 않는 파일 형식입니다: %s\n지원 형식: %s"
            % (audio_path.suffix, ", ".join(sorted(SUPPORTED_FORMATS))),
            file=sys.stderr,
        )
        sys.exit(1)

    output_path = args.output
    if not output_path:
        output_path = args.audio.with_name(
            args.audio.stem + "_script." + args.output_format
        )

    speaker_map, speaker_titles = _parse_speaker_with_titles(args.speaker_map)
    domain_terms = _parse_domain_terms(args.domain_terms) if args.domain_terms else []
    correction_rules = _parse_speaker_map(args.correction_rules) if args.correction_rules else None
    meeting_context = args.context or None

    # API 키 확인 (환경변수 없으면 파일에서 로드)
    api_key = None
    api_provider = None
    if not args.no_llm and not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        api_key, api_provider = read_api_key_file()

    # 용어 파일 로딩 (지정된 파일 + common 자동 병합)
    selected_files = []
    if args.terms_file:
        selected_files.append(args.terms_file)
    else:
        auto_found = _find_terms_files(args.audio)
        # 비대화형에서는 common만 자동 로드
        for f in auto_found:
            if f.name == "terms_common.txt":
                selected_files.append(f)

    for tf in selected_files:
        if not tf.exists():
            continue
        parsed = _parse_terms_file(tf)
        if parsed["terms"]:
            domain_terms = list(dict.fromkeys(domain_terms + parsed["terms"]))
        if parsed["context"] and not meeting_context:
            meeting_context = parsed["context"]
        if parsed["speaker_titles"]:
            speaker_titles.update(parsed["speaker_titles"])
        if parsed["speaker_map"]:
            for k, v in parsed["speaker_map"].items():
                if k not in speaker_map:
                    speaker_map[k] = v
        for name_entry in parsed["names"]:
            name = name_entry.split("/")[0].strip()
            if name and name not in domain_terms:
                domain_terms.append(name)

    # 비대화형에서도 출력 디렉토리 자동 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    return PipelineConfig(
        audio_path=args.audio,
        output_path=output_path,
        whisper_model=args.model or "large-v3-turbo",
        device=args.device,
        hf_token=args.hf_token,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        language=args.language,
        output_format=args.output_format,
        merge_gap=args.merge_gap,
        initial_prompt=args.initial_prompt,
        speaker_map=speaker_map if speaker_map else None,
        speaker_titles=speaker_titles if speaker_titles else None,
        domain_terms=domain_terms if domain_terms else None,
        correction_rules=correction_rules,
        meeting_context=meeting_context,
        clustering_threshold=args.clustering_threshold,
        enable_llm_correction=not args.no_llm,
        condition_on_previous_text=not args.no_context,
        api_key=api_key,
        api_provider=api_provider,
    )


def _progress_reporter(stage: str, pct: float) -> None:
    """CLI 진행률 출력."""
    stage_names = {
        "preprocessing": "전처리",
        "diarization": "화자 분리",
        "transcription": "전사",
        "postprocessing": "후처리",
        "llm_correction": "LLM 교정",
        "done": "완료",
    }
    display = stage_names.get(stage, stage)

    if pct >= 1.0:
        print(f"\r  [{display}] 완료", file=sys.stderr)
    else:
        bar_len = 30
        filled = int(bar_len * pct)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(
            f"\r  [{display}] {bar} {pct*100:.0f}%",
            end="",
            file=sys.stderr,
        )


def _format_elapsed(seconds: float) -> str:
    """초를 mm:ss 형식으로 변환."""
    m, s = divmod(int(seconds), 60)
    return f"{m}분 {s}초"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # 로깅 설정
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    # 설정 수집
    if args.no_interactive:
        config = _direct_setup(args)
    else:
        config = _interactive_setup(args)

    # 파이프라인 실행
    from .pipeline import TranscriptionPipeline

    start_time = time.time()

    def _stall_handler(stage: str, diagnosis: str):
        """막힘 감지 시 사용자에게 상태를 알린다."""
        print(file=sys.stderr)
        print("=" * 50, file=sys.stderr)
        print("  [!] 진행 막힘 감지!", file=sys.stderr)
        print("=" * 50, file=sys.stderr)
        print(diagnosis, file=sys.stderr)
        print(file=sys.stderr)
        print("  처리는 계속 진행 중입니다. Ctrl+C로 중단할 수 있습니다.", file=sys.stderr)
        print("  문제가 지속되면 다음을 확인해주세요:", file=sys.stderr)
        print("    - 네트워크 연결 상태", file=sys.stderr)
        print("    - GPU/CPU 사용률 (작업 관리자)", file=sys.stderr)
        print("    - 디스크 여유 공간", file=sys.stderr)
        print("=" * 50, file=sys.stderr)
        print(file=sys.stderr)

    try:
        pipeline = TranscriptionPipeline(config)
        pipeline.run(
            progress_callback=_progress_reporter,
            stall_callback=_stall_handler,
        )

        elapsed = time.time() - start_time
        print(f"\n  처리 완료! ({_format_elapsed(elapsed)})", file=sys.stderr)
        print(f"  결과 저장: {config.output_path}", file=sys.stderr)
        print(file=sys.stderr)

    except KeyboardInterrupt:
        print("\n\n중단되었습니다.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logging.getLogger(__name__).error("오류 발생: %s", e)
        if args.verbose:
            raise
        print(f"\n오류: {e}", file=sys.stderr)
        print(file=sys.stderr)
        print("  문제 해결 도움:", file=sys.stderr)
        _print_error_help(e)
        sys.exit(1)


def _print_error_help(error: Exception):
    """오류 유형별 해결 가이드를 출력한다."""
    msg = str(error).lower()
    if "ffmpeg" in msg:
        print("    → FFmpeg 설치: pip install imageio-ffmpeg", file=sys.stderr)
    elif "hf_token" in msg or "huggingface" in msg or "token" in msg:
        print("    → HuggingFace 토큰 설정: --hf-token 또는 HF_TOKEN 환경변수", file=sys.stderr)
        print("    → 토큰 발급: https://huggingface.co/settings/tokens", file=sys.stderr)
    elif "cuda" in msg or "out of memory" in msg:
        print("    → GPU 메모리 부족: --device cpu 옵션으로 재시도", file=sys.stderr)
        print("    → 또는 더 작은 모델 사용: --model small", file=sys.stderr)
    elif "api" in msg or "key" in msg or "anthropic" in msg or "openai" in msg:
        print("    → API 키 확인: ANTHROPIC_API_KEY 또는 OPENAI_API_KEY 환경변수", file=sys.stderr)
        print("    → LLM 없이 실행: --no-llm 옵션", file=sys.stderr)
    elif "permission" in msg or "access" in msg:
        print("    → 파일 접근 권한을 확인해주세요", file=sys.stderr)
    else:
        print("    → -v 옵션으로 상세 로그를 확인하세요", file=sys.stderr)


if __name__ == "__main__":
    main()
