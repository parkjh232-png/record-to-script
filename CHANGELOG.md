# Changelog

All notable changes to this project will be documented in this file.

Format based on [Keep a Changelog](https://keepachangelog.com/), versioning follows [SemVer](https://semver.org/).

---

## [0.3.0] - 2026-03-12

### Added
- **용어 파일 시스템 (`--terms-file`)**: 프로젝트별 terms 파일로 도메인 용어/참여자/회의 맥락을 관리
  - 섹션 기반 파서 (`## 용어`, `## 참여자`, `## 회의 맥락`, `## 화자`)
  - 자동 탐색: 오디오 파일 디렉토리, 프로젝트 루트, `terms/` 서브디렉토리
  - `terms_common.txt` 자동 병합: 다른 파일 선택 시 공통 파일 항상 로드
  - 복수 파일 선택 (쉼표 구분, 예: `2,5`)
  - 추가 참여자 실시간 입력 (`이름/직책` 형식)
- **회의 맥락 (`--context`)**: LLM 시스템 프롬프트 + Whisper initial_prompt에 맥락 전달
- **화자 직책 정보**: `이름/직책` 형식으로 파싱, LLM 프롬프트에 반영하여 호칭 오인식 교정
- **API key.txt 파일 로딩**: 프로젝트 디렉토리의 `API key.txt`에서 키 자동 감지 (키 prefix로 provider 판별)
- **terms/ 디렉토리**: 10개 프로젝트별 용어 파일 (공통, 팀미팅, HT-X1 MAX, Select-O, BMOL, 외부 IVF, 외부 일반, 1on1, 임시, 전사 인원)
  - 한영 코드스위칭 용어, 경쟁사/비교 장비명, 영업/비즈니스 용어, 임상 워크플로우 용어 등

### Changed
- `_build_system_prompt()`: `speaker_titles`, `meeting_context` 파라미터 추가, 인명 교정 힌트 섹션 추가
- `build_enhanced_prompt()`: `meeting_context` 파라미터 추가, Whisper에 주제 힌트 전달
- `_direct_setup()`: 비대화형 모드에서도 API key.txt 로드 및 `terms_common.txt` 자동 로드
- Unicode 호환: `✓` → `[OK]`, `⚠` → `[!]` (Windows cp949 인코딩 호환)

### Fixed
- **LLM 청크 오버랩 미적용**: `_OVERLAP=3` 상수가 정의만 되고 사용되지 않던 버그 수정 → 청크 간 3개 세그먼트 오버랩 + 중복 제거
- **terms 파일 이중 파싱**: 참여자 표시를 위해 같은 파일을 두 번 파싱하던 비효율 수정
- **위험한 교정 규칙 제거**: "수영장"→"수정사항" 오교정 규칙 삭제
- **음운 유사 테이블 수정**: `_SIMILAR_CHOSEONG`에서 ㅍ의 자기참조 제거
- **파일 읽기 최적화**: `_read_terms_desc()`가 전체 파일 대신 첫 줄만 읽도록 변경

---

## [0.2.0] - 2026-03-12

### Added
- **API 키 초기 프롬프트**: 실행 시 가장 먼저 LLM API 키를 확인/입력받아 LLM 교정 여부를 결정
  - 환경변수 자동 감지 (ANTHROPIC_API_KEY, OPENAI_API_KEY)
  - 대화형 입력 시 getpass로 키 마스킹
  - Anthropic / OpenAI 선택 가능
- **진행 막힘 감지 (StallWatchdog)**: 별도 스레드로 파이프라인 단계별 진행률 모니터링
  - 120초간 진행률 변화 없으면 막힘으로 판단
  - 단계별 원인 분석 + 해결 가이드 자동 출력 (전처리/화자분리/전사/LLM 교정)
- **에러 해결 가이드**: 오류 발생 시 유형별 해결 방법 안내 (`_print_error_help`)
- PipelineConfig에 `api_key`, `api_provider`, `step_timeout`, `progress_stall_timeout` 필드 추가

### Changed
- **자동 권한 처리**: 설정 완료 후 확인 프롬프트 제거 → 자동 진행
  - 출력 디렉토리 자동 생성 (mkdir parents=True)
  - 기존 파일 덮어쓰기 알림만 표시 (차단하지 않음)
- `llm_correction._get_api_client()`: 런타임 API 키를 환경변수보다 우선 사용하도록 변경
- `correct_with_llm()`: api_key, api_provider 파라미터 추가

### Fixed
- **`transcription.py` info 변수 스코프 버그**: `transcribe_full_audio()`에서 `info.language` 참조 시 NameError 발생하던 버그 수정
  - `_transcribe_single`, `_transcribe_chunked`가 감지된 언어 코드를 3번째 반환값으로 전달하도록 수정

---

## [0.1.0] - 2026-03-06

### Added
- 초기 구현
- faster-whisper 기반 음성 전사 (CTranslate2)
- pyannote-audio 3.x 기반 화자 분리
- LLM 후교정 (Anthropic Claude / OpenAI GPT 지원)
- 대화형 CLI + argparse 비대화형 모드
- 도메인 용어 핫워드 지원
- 음운 유사도 기반 자동 교정
- 환각 패턴 감지 및 제거
- 갭 구간 자동 재전사
- 저신뢰 단어 필터링 및 복구
- 노이즈 제거 (noisereduce)
- 강제 정렬 타임스탬프 보정
- 긴 오디오 청크 분할 전사 (30분 단위)
- 출력 포맷: txt, srt, json
