"""CLI 진입점 - 대화형 + argparse 기반 명령줄 인터페이스."""

import argparse
import logging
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


def _interactive_setup(args) -> PipelineConfig:
    """대화형으로 설정을 수집한다."""
    print()
    print("=" * 50)
    print("  Record to Script - 회의 녹취록 변환")
    print("=" * 50)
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

    # 확인
    print("-" * 50)
    confirm = _prompt("위 설정으로 시작할까요? (Y/n)", "Y")
    if confirm.lower() not in ("y", "yes", ""):
        print("취소되었습니다.")
        sys.exit(0)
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
        enable_llm_correction=not args.no_llm,
        condition_on_previous_text=not args.no_context,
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

    try:
        pipeline = TranscriptionPipeline(config)
        result = pipeline.run(progress_callback=_progress_reporter)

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
        sys.exit(1)


if __name__ == "__main__":
    main()
