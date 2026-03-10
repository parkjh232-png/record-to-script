# record-to-script

**Convert meeting audio recordings into speaker-diarized, timestamped transcripts.**

**회의 녹음 파일을 화자분리 타임스탬프 스크립트로 변환합니다.**

---

## Features

- **Speech-to-Text (STT)**: High-accuracy transcription powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2 backend)
- **Speaker Diarization**: Automatic speaker identification using [pyannote-audio](https://github.com/pyannote/pyannote-audio) 3.x
- **LLM Post-Correction**: Context-aware transcript correction via Claude Sonnet or OpenAI GPT (punctuation, misrecognition fixes, name consistency)
- **Korean-Optimized**: Tuned VAD parameters, hallucination filtering for Korean, and Korean-specific Whisper model support (`large-v3-turbo-ko`)
- **Domain Terms / Hotwords**: Supply domain-specific vocabulary to boost recognition accuracy
- **Phonetic Auto-Correction**: Automatically detects and corrects phonetically similar misrecognitions based on provided domain terms
- **Gap Detection & Re-transcription**: Detects large timestamp gaps and low-confidence regions, then re-transcribes those segments
- **Forced Alignment**: wav2vec2-based word-level timestamp refinement for precise speaker mapping
- **Noise Reduction**: Optional stationary noise suppression for cleaner meeting audio
- **Multiple Output Formats**: `txt` (timestamped script), `srt` (subtitles), `json` (structured data)
- **Interactive & Non-Interactive CLI**: Guided setup mode or fully scriptable command-line flags
- **GPU Acceleration**: Automatic CUDA detection with CPU fallback; graceful GPU OOM recovery
- **Speaker Name Mapping**: Map auto-detected speaker labels to real names
- **Hallucination Filtering**: Multi-layer hallucination detection (repeated text, foreign script, Whisper artifacts, hotword over-generation)

## Requirements

- **Python**: 3.8 or higher
- **FFmpeg**: Required for audio preprocessing. Install via `pip install imageio-ffmpeg` (easiest) or [download from ffmpeg.org](https://ffmpeg.org/download.html)
- **GPU**: NVIDIA GPU with CUDA recommended for reasonable processing speed. CPU mode is supported but significantly slower.
- **HuggingFace Token**: Required for pyannote speaker diarization models.
  1. Create a token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
  2. Accept the model license at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  3. Pass via `--hf-token` flag or `HF_TOKEN` environment variable

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/record-to-script.git
cd record-to-script

# Install the package
pip install .

# Or install with LLM post-correction support
pip install ".[llm]"
```

### Install from requirements.txt (alternative)

```bash
pip install -r requirements.txt
pip install -e .
```

### Optional dependencies

```bash
# Noise reduction (recommended for meeting recordings)
pip install noisereduce numpy

# Forced alignment for Korean (improved timestamp precision)
pip install transformers

# FFmpeg bundled binary (if FFmpeg is not installed system-wide)
pip install imageio-ffmpeg
```

## Quick Start

### Interactive Mode (Guided Setup)

Simply run the command with an audio file. The interactive wizard will guide you through model selection, language, speaker count, and other options:

```bash
record-to-script meeting.wav
```

```
==================================================
  Record to Script - 회의 녹취록 변환
==================================================

  파일: meeting.wav

  모델 선택:
    1) small       - 빠름 (~2분), 품질 보통
    2) medium      - 균형 (~5분), 품질 양호
    3) large-v3    - 느림 (~8분), 최고 품질
    4) large-v3-turbo - 빠름 (~2분), 고품질  [기본]
    5) large-v3-turbo-ko - 빠름 (~2분), 한국어 특화
  선택 [1 / 2 / 3 / 4 / 5]: 4
  ...
```

### Non-Interactive Mode (CLI Flags)

Pass all options as arguments for scripting and automation:

```bash
record-to-script meeting.wav \
  --no-interactive \
  --model large-v3-turbo \
  --language ko \
  --num-speakers 3 \
  --domain-terms "홀로토모그래피,굴절률,PSF,토모큐브" \
  --speaker-map "Speaker1=김철수,Speaker2=이영희,Speaker3=박민수" \
  --format txt \
  -o meeting_script.txt
```

### Run as Python module

```bash
python -m record_to_script meeting.wav --no-interactive --language ko
```

## Configuration Options

| Flag | Description | Default |
|------|-------------|---------|
| `audio` | Audio file path (wav, mp3, m4a, ogg, flac, wma, aac) | *(required)* |
| `-o`, `--output` | Output file path (auto-generated if not specified) | `<input>_script.<format>` |
| `--format` | Output format: `txt`, `srt`, `json` | `txt` |
| `--model` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, `large-v3-turbo-ko` | `large-v3-turbo` |
| `--language` | Audio language code (e.g., `ko`, `en`). Auto-detected if omitted | auto |
| `--initial-prompt` | Whisper initial prompt for domain context | `None` |
| `--hf-token` | HuggingFace token (or use `HF_TOKEN` env var) | `None` |
| `--num-speakers` | Exact number of speakers (improves diarization) | auto |
| `--min-speakers` | Minimum number of speakers | `None` |
| `--max-speakers` | Maximum number of speakers | `None` |
| `--speaker-map` | Speaker name mapping (e.g., `Speaker1=Alice,Speaker2=Bob`) | `None` |
| `--domain-terms` | Comma-separated domain terms for hotwords (e.g., `IVF,배아,PSF`) | `None` |
| `--correction-rules` | Custom correction rules (e.g., `배하선물=배아 선별,란저=난자`) | `None` |
| `--device` | Processing device: `auto`, `cuda`, `cpu` | `auto` |
| `--merge-gap` | Max gap (seconds) for merging same-speaker segments | `1.0` |
| `--clustering-threshold` | pyannote clustering threshold (0.5-0.6 for finer separation) | auto |
| `--no-llm` | Disable LLM post-correction | `False` |
| `--no-context` | Disable Whisper `condition_on_previous_text` (use when hallucinations are frequent) | `False` |
| `--no-interactive` | Disable interactive mode (all options via CLI flags) | `False` |
| `-v`, `--verbose` | Enable detailed logging | `False` |

## Output Format Examples

### TXT Format

```
Meeting Transcription
Audio: meeting.wav
Date: 2026-03-10 14:30:00
Duration: 00:45:23
Speakers: 3 identified
Model: whisper large-v3-turbo
==================================================

[00:00:05 → 00:00:12] Speaker1: 네, 그러면 오늘 회의를 시작하겠습니다. 이번 주 진행 사항을 공유해 주세요.
[00:00:13 → 00:00:25] Speaker2: 저는 이번 주에 PSF 분석 모듈 개발을 완료했고, 테스트 결과도 정리했습니다.
[00:00:26 → 00:00:35] Speaker3: 저는 굴절률 측정 관련해서 프로토콜 문서를 업데이트했습니다. [overlap]
```

### SRT Format

```
1
00:00:05,000 --> 00:00:12,000
[Speaker1] 네, 그러면 오늘 회의를 시작하겠습니다. 이번 주 진행 사항을 공유해 주세요.

2
00:00:13,000 --> 00:00:25,000
[Speaker2] 저는 이번 주에 PSF 분석 모듈 개발을 완료했고, 테스트 결과도 정리했습니다.
```

### JSON Format

```json
{
  "metadata": {
    "audio": "meeting.wav",
    "date": "2026-03-10T14:30:00",
    "duration_sec": 2723.0,
    "num_speakers": 3,
    "model": "large-v3-turbo"
  },
  "segments": [
    {
      "start": 5.0,
      "end": 12.0,
      "start_formatted": "00:00:05",
      "end_formatted": "00:00:12",
      "speaker_id": "SPEAKER_00",
      "speaker": "Speaker1",
      "text": "네, 그러면 오늘 회의를 시작하겠습니다.",
      "is_overlap": false,
      "is_uncertain": false
    }
  ]
}
```

## LLM Post-Correction Setup

LLM post-correction significantly improves transcript quality by fixing STT misrecognitions, adding punctuation, correcting domain terminology, and ensuring name consistency across the transcript.

### Anthropic Claude (Preferred)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
record-to-script meeting.wav --no-interactive --language ko
```

Uses `claude-sonnet-4-20250514` for context-aware correction.

### OpenAI GPT (Alternative)

```bash
export OPENAI_API_KEY="sk-..."
record-to-script meeting.wav --no-interactive --language ko
```

Uses `gpt-4o-mini` as the fallback provider.

### Disable LLM Correction

```bash
record-to-script meeting.wav --no-interactive --no-llm
```

If no API key is set and `--no-llm` is not specified, the pipeline will skip LLM correction with a warning and output the rule-based result.

### Install LLM dependencies

```bash
pip install ".[llm]"
# or individually:
pip install anthropic openai
```

## Pipeline Architecture

```
Audio File
  │
  ├─ 1. Preprocessing     → FFmpeg: 16kHz mono WAV + loudness normalization + noise reduction
  ├─ 2. Speaker Diarization → pyannote-audio: who spoke when
  ├─ 3. Transcription      → faster-whisper: full-audio STT with word timestamps
  │     ├─ Speaker mapping   → assign words to diarized speaker segments
  │     ├─ Gap detection     → find & re-transcribe missing segments
  │     └─ Forced alignment  → wav2vec2 timestamp refinement
  ├─ 4. Post-processing    → cleanup, hallucination removal, phonetic correction, segment merging
  ├─ 5. LLM Correction     → Claude/GPT context-aware error correction (optional)
  └─ 6. Formatting         → output as txt / srt / json
```

## Supported Audio Formats

`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.wma`, `.aac`

All formats are converted to 16kHz mono WAV via FFmpeg before processing.

## Whisper Models

| Model | Speed | Quality | VRAM | Notes |
|-------|-------|---------|------|-------|
| `tiny` | Fastest | Low | ~1 GB | Testing only |
| `base` | Very fast | Fair | ~1 GB | Testing only |
| `small` | Fast (~2 min) | Moderate | ~2 GB | Quick drafts |
| `medium` | Moderate (~5 min) | Good | ~5 GB | Balanced |
| `large-v3` | Slow (~8 min) | Best | ~6 GB | Highest accuracy |
| `large-v3-turbo` | Fast (~2 min) | High | ~6 GB | **Recommended** |
| `large-v3-turbo-ko` | Fast (~2 min) | High | ~6 GB | Korean-specialized fine-tune |

## License

This project is licensed under the [MIT License](LICENSE).

---

*Built with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [pyannote-audio](https://github.com/pyannote/pyannote-audio), and [Anthropic Claude](https://anthropic.com).*
