# DeluGPT

소비자용 GPU 한 장(RTX 3070, 8GB)으로 처음부터 학습한 2.7억 파라미터 한국어·영어 언어 모델입니다.
데이터 준비부터 사전학습, 컨텍스트 확장, 대화형 파인튜닝(SFT), 대화 웹앱까지 전 과정을 담고 있습니다.

## 주요 특징

- **처음부터 학습**: 토크나이저와 모델 모두 직접 학습했습니다. 외부 사전학습 가중치를 쓰지 않습니다.
- **8GB에서 동작**: `torch.compile`, cuDNN 어텐션, 손실 분할 계산으로 초당 1만 5천 토큰(MFU 약 60%)을 냅니다.
- **한국어·영어 대화**: 시스템 프롬프트를 지원하고, 사칙연산은 계산기 도구를 불러 정확하게 답합니다.
- **4096 토큰 컨텍스트**: 2048로 사전학습한 뒤 긴 문서로 추가 학습해 늘렸습니다.
- **웹 서빙**: KV 캐시 재사용과 CUDA 그래프로 GPU에서 초당 약 140토큰을 생성합니다.

## 모델

| 항목 | 값 |
|---|---|
| 파라미터 | 268.6M (임베딩 제외 235M) |
| 구조 | 디코더 트랜스포머, 16층, 폭 1024, 헤드 8개 |
| 컨텍스트 | 4096 토큰 |
| 어휘 | 32,768 (바이트 BPE, 숫자는 한 자리씩) |
| 사전학습 | 105억 토큰, 40,055스텝, 약 7.8일 |
| 데이터 | 한국어 웹·위키·책, 영어 웹·위키, 수학, 교과서, 합성 사칙연산 |

구조는 nanochat / modded-nanogpt 계열입니다. RMSNorm, RoPE, QK-Norm, 어텐션 게이트, value residual, ReLU², logit soft-cap을 쓰고, 옵티마이저는 Muon(NorMuon)과 AdamW, 학습률은 WSD 스케줄입니다.

## 결과

| 단계 | 지표 | 값 |
|---|---|---|
| 사전학습 | 검증 손실 | 2.196 (perplexity 9.0) |
| 컨텍스트 확장 | 문서 뒷부분(3584~4096) 손실 | 2.778 → 2.561 |
| SFT | 문맥 복사 테스트 | 20/20 (학습 중 계속 측정) |

## 시작하기

Windows, Python 3.10 이상, CUDA GPU 기준입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 모델 파일 위치

모델 가중치는 용량(약 1GB) 때문에 저장소에 포함되어 있지 않습니다. [학습](#학습)을 돌리면 아래 위치에 자동으로 저장되고, 다른 곳에서 받은 파일이라면 같은 위치에 같은 이름으로 넣으면 됩니다.

| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `ckpt/sft/model.pt` | 대화 모델 (SFT 완료) | `app/serve.py`, `app/chat.py` |
| `ckpt/long/model.pt` | 컨텍스트 확장까지 마친 베이스 모델 | SFT 시작점 |
| `ckpt/base/model.pt` | 사전학습만 마친 베이스 모델 | `app/generate.py` |

`latest.pt`는 이어서 학습하기 위한 파일(옵티마이저 상태 포함)이라 대화에는 필요 없습니다. 다른 위치의 파일은 `--ckpt`로 지정합니다.

### 대화하기

```powershell
python app/serve.py                    # 웹 대화: http://127.0.0.1:8000
python app/chat.py                     # 터미널 대화
python app/serve.py --ckpt path\to\model.pt   # 다른 위치의 모델
```

같은 네트워크의 다른 기기에서 접속하려면 `python app/serve.py --host 0.0.0.0 --key <비밀번호>`로 실행합니다.

## 학습

| 단계 | 명령 | 결과 | 소요 시간 |
|---|---|---|---|
| 1. 데이터 준비 + 사전학습 | `.\train\train.ps1` | `ckpt/base/` | 약 7.8일 |
| 2. 컨텍스트 확장 + SFT | `.\train\finetune.ps1` | `ckpt/long/`, `ckpt/sft/` | 약 11시간 |

- 모든 단계는 Ctrl+C로 멈추면 저장되고, 같은 명령으로 다시 실행하면 이어서 학습합니다.
- SFT 데이터는 `python prepare/prepare_sft.py download`, `build`로 만듭니다. AI Hub 데이터(일반상식, 감성대화)는 직접 받아 `data/raw/aihub/`에 넣어야 합니다.
- 진행 상황은 `python app/dashboard.py`로 볼 수 있습니다.

## 프로젝트 구조

```
gpt/        모델, 옵티마이저, 토크나이저, 데이터 로더, 생성, 대화 형식
prepare/    데이터 다운로드와 토큰화
train/      사전학습, 컨텍스트 확장, SFT, 평가 스크립트와 설정
app/        웹 대화 서버, 터미널 대화, 대시보드
tokenizer/  학습된 토크나이저
docs/       기술 노트
```

`data/`, `ckpt/`, `logs/`는 용량 때문에 저장소에 포함하지 않습니다.

## 한계

- 작은 모델이라 사실과 다른 말을 자주 합니다. 경우의 수, 확률처럼 여러 단계로 추론해야 하는 문제는 대부분 틀립니다.
- 한국어 대화 데이터의 상당수가 영어 번역본이라 말투가 번역체일 수 있습니다.

## 문서

설계 이유, 속도 최적화 과정, 데이터 구성과 비율, 학습 중 겪은 문제는 [기술 노트](docs/notes.md)에 정리했습니다.

## 참고

[nanochat](https://github.com/karpathy/nanochat), [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), Muon, NorMuon, IMU-1, Gemma 2, Primer.
데이터: FineWeb-Edu, FineWeb-2, FineMath, Cosmopedia-v2, Wikipedia, AI Hub.

## 라이선스

코드는 [MIT 라이선스](LICENSE)를 따릅니다. 학습 데이터는 저장소에 포함되어 있지 않으며 각 출처의 라이선스와 이용 약관을 따릅니다. AI Hub 데이터는 재배포할 수 없습니다.
