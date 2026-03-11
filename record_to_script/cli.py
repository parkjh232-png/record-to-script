"""CLI 진입점 - 대화형 + argparse 기반 명령줄 인터페이스."""

import argparse
import getpass
import logging
import os
import sys
import time
from pathlib import Path

from .config import OUTPUT_FORMATS, PipelineConfig, SUPPORTED_FORMATS, WHISPER_MODELS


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
        print("  ✓ ANTHROPIC_API_KEY 환경변수 감지 → LLM 교정 활성화")
        return True, None, None  # 환경변수 사용
    if os.environ.get("OPENAI_API_KEY"):
        print("  ✓ OPENAI_API_KEY 환경변수 감지 → LLM 교정 활성화")
        return True, None, None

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
                print("  ⚠ Anthropic API 키는 보통 'sk-ant-'로 시작합니다. 키를 확인해주세요.")
                retry = _prompt("그래도 이 키를 사용할까요? (Y/n)", "n")
                if retry.lower() not in ("y", "yes"):
                    print("  → LLM 교정 없이 진행")
                    return False, None, None
            print("  ✓ Anthropic API 키 설정 완료")
            return True, key, "anthropic"
        else:
            print("  → 키 미입력, LLM 교정 없이 진행")
            return False, None, None
    elif choice == "2":
        key = getpass.getpass("  OpenAI API Key (입력 시 표시되지 않음): ").strip()
        if key:
            if not key.startswith("sk-"):
                print("  ⚠ OpenAI API 키는 보통 'sk-'로 시작합니다. 키를 확인해주세요.")
                retry = _prompt("그래도 이 키를 사용할까요? (Y/n)", "n")
                if retry.lower() not in ("y", "yes"):
                    print("  → LLM 교정 없이 진행")
                    return False, None, None
            print("  ✓ OpenAI API 키 설정 완료")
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

    # 5. 도메인 용어
    if args.initial_prompt:
        initial_prompt = args.initial_prompt
    else:
        initial_prompt = None

    domain_terms = _parse_domain_terms(args.domain_terms) if args.domain_terms else []
    if not domain_terms and not initial_prompt:
        print("  전문 용어 / 고유명사를 입력하면 인식 정확도가 올라갑니다.")
        print("  (제품명, 사람이름, 약어 등을 쉼표로 구분)")
        terms_input = _prompt("도메인 용어 (없으면 빈칸)")
        if terms_input:
            domain_terms = _parse_domain_terms(terms_input)
    if domain_terms:
        print(f"  → 도메인 용어: {', '.join(domain_terms)}")
    if initial_prompt:
        print(f"  → 프롬프트: {initial_prompt}")
    print()

    # 사용자 교정 규칙
    correction_rules = _parse_speaker_map(args.correction_rules) if args.correction_rules else {}

    # 6. 출력 경로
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
        print(f"  ⚠ 기존 파일 덮어쓰기: {output_path}")
    print(f"  → 출력: {output_path}")
    print()

    # 7. 화자 이름 매핑
    speaker_map = _parse_speaker_map(args.speaker_map)
    if not speaker_map:
        print("  화자 이름을 미리 지정하면 결과에 실명이 표시됩니다.")
        print("  (예: Speaker1=이준수,Speaker2=김태호)")
        map_input = _prompt("화자 매핑 (없으면 빈칸)")
        if map_input:
            speaker_map = _parse_speaker_map(map_input)
    if speaker_map:
        for k, v in speaker_map.items():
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
        speaker_map=speaker_map,
        domain_terms=domain_terms if domain_terms else None,
        correction_rules=correction_rules if correction_rules else None,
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


def _parse_speaker_map(raw: str) -> dict:
    """'Speaker1=이준수,Speaker2=김태호' 형식을 dict로 파싱한다."""
    if not raw:
        return {}
    result = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if "=" in pair:
            key, value = pair.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def _direct_setup(args) -> PipelineConfig:
    """인자만으로 설정을 구성한다 (비대화형)."""
    if not args.audio:
        print("오류: 오디오 파일을 지정해주세요.", file=sys.stderr)
        sys.exit(1)

    output_path = args.output
    if not output_path:
        output_path = args.audio.with_name(
            args.audio.stem + "_script." + args.output_format
        )

    speaker_map = _parse_speaker_map(args.speaker_map)
    domain_terms = _parse_domain_terms(args.domain_terms) if args.domain_terms else None
    correction_rules = _parse_speaker_map(args.correction_rules) if args.correction_rules else None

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
        speaker_map=speaker_map,
        domain_terms=domain_terms,
        correction_rules=correction_rules,
        clustering_threshold=args.clustering_threshold,
        enable_llm_correction=not args.no_llm,
        condition_on_previous_text=not args.no_context,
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


def main():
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
        print("  ⚠ 진행 막힘 감지!", file=sys.stderr)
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
        result = pipeline.run(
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
