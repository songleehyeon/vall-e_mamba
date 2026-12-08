# VALL-E × Mamba

**VALL-E의 Transformer 블록을 Mamba(Selective State Space Model) 블록으로 교체하고, 두 백본을 같은 코드·같은 설정에서 비교하는 실험**입니다.

[enhuiz/vall-e](https://github.com/enhuiz/vall-e)(비공식 PyTorch 구현, EnCodec 토크나이저 기반)를 기반으로 하며, 모델의 시퀀스 믹서만 설정 한 줄(`backbone: transformer | mamba`)로 바꿔 끼울 수 있게 했습니다.

<p align="center">
<img src="./vall-e.png" width="480px"></img>
</p>

## 왜 Mamba인가

VALL-E는 음성을 EnCodec 토큰(75 frame/s × 8 level)으로 바꿔 언어 모델처럼 학습합니다. 10초 음성이 750 frame이므로 **시퀀스가 길고**, self-attention의 O(T²) 연산·메모리가 곧바로 병목이 됩니다.
Mamba는 시퀀스 길이에 **선형(O(T))** 으로 동작하는 인과적(causal) 모델이라, 왼쪽에서 오른쪽으로 토큰을 생성하는 VALL-E의 AR 디코더와 구조적으로 잘 맞습니다.

## 무엇을 바꿨나

| 구성 요소 | Transformer (baseline) | Mamba |
|---|---|---|
| 시퀀스 믹서 | Multi-head self-attention (causal mask) | `mamba_ssm.Mamba` (`d_state=16`, `d_conv=4`, `expand=1`) |
| 블록 구조 | PreNorm → Attention → PreNorm → FFN | PreNorm → Mamba → PreNorm → FFN |
| 정규화 | AR: LayerNorm / NAR: AdaLN | 동일 |
| 임베딩·위치 인코딩·손실 | — | 동일 |
| 패딩 처리 | attention key mask | 마스크 불필요 (패딩이 항상 뒤쪽이라 인과 모델에서는 유효 구간에 영향 없음) |

핵심 코드는 [`vall_e/vall_e/base.py`](vall_e/vall_e/base.py)의 `MambaMixer`, `Block` 입니다.

## 결과

### 연산 비용 (재현 가능: `python -m scripts.benchmark`)

무작위 초기화 모델 + 무작위 토큰으로 **학습 1 step(forward + backward)** 의 시간과 최대 GPU 메모리를 측정했습니다.
`quarter` 프리셋(`d_model=256`, 12 layers), batch 8, text 50 + prompt 225 frame, RTX 3090 Ti, PyTorch 2.4.1, fp32.

**AR (`ar-quarter`)** — 파라미터: Transformer 12.35M / Mamba 11.83M

| 응답 길이 (frame) | Transformer step (ms) | Mamba step (ms) | Transformer 메모리 (MiB) | Mamba 메모리 (MiB) |
|---:|---:|---:|---:|---:|
| 250 (3.3 s) | 69.2 | 62.1 | 892 | 795 |
| 500 (6.7 s) | 120.4 | 60.6 | 1383 | 1115 |
| 1000 (13.3 s) | 255.6 | 79.6 | 2593 | 1761 |
| 2000 (26.7 s) | 703.7 | **139.3** | 5932 | **3075** |

**NAR (`nar-quarter`)** — 파라미터: Transformer 14.00M / Mamba 13.48M

| 응답 길이 (frame) | Transformer step (ms) | Mamba step (ms) | Transformer 메모리 (MiB) | Mamba 메모리 (MiB) |
|---:|---:|---:|---:|---:|
| 250 | 80.0 | 88.0 | 1045 | 948 |
| 500 | 133.0 | 90.8 | 1631 | 1362 |
| 1000 | 274.7 | 101.8 | 3027 | 2193 |
| 2000 | 737.6 | **175.8** | 6741 | **3873** |

- 짧은 시퀀스에서는 차이가 거의 없고, **길어질수록 격차가 벌어집니다** (2000 frame에서 step 시간 약 4~5배, 메모리 약 1.7~1.9배 차이).
- 1회 측정값이며, baseline attention은 원본 구현의 `einsum` 방식이라 Flash Attention 등 최적화된 구현과 비교하면 격차는 줄어들 수 있습니다.
- AR 샘플링 속도는 두 백본이 비슷했습니다 (batch 1, 300 step: Transformer 123.5 / Mamba 109.8 tokens/s). 현재 디코딩이 매 step 전체 prefix를 다시 인코딩하는 방식이라, Mamba의 장점인 **상태 캐싱 기반 O(1) step 추론**은 아직 구현하지 않았기 때문입니다.

<!-- RESULTS:QUALITY — LibriTTS 학습 결과(loss 곡선, 정확도, 음성 샘플 등)를 여기에 추가 -->

## 한계와 배운 점

- **NAR에 단방향 Mamba를 그대로 사용했습니다.** 원래 NAR 모델은 양방향 attention으로 전체 문맥을 보는데, Mamba는 인과적이라 각 위치가 왼쪽만 봅니다. 공정한 비교를 위해서는 양방향 Mamba(정방향 + 역방향)로 바꿔야 합니다.
- **Mamba 실험은 표준 pre-norm과 다른 잔차 연결로 학습되었습니다.** skip이 정규화 *이후* 값에서 시작합니다(`y = n + f(n)`, `n = norm(x)`). 실험 재현을 위해 기본값으로 남겨 두었고, `mamba_legacy_residual=false`로 표준 형태(`y = x + f(norm(x))`)를 쓸 수 있습니다.
- Mamba 블록은 `expand=1`로 두어 파라미터 수를 baseline과 비슷하게 맞췄습니다.

## 사용법

### 설치

```bash
git clone --recurse-submodules https://github.com/songleehyeon/vall-e_mamba.git
cd vall-e_mamba
pip install -e .
pip install -e ".[mamba]"   # Mamba 백본 사용 시 (CUDA 필요)
```

학습기는 [DeepSpeed](https://github.com/microsoft/DeepSpeed) 기반이라 CUDA 컴파일러(`nvcc`)와 `ninja`가 필요합니다.
검증 환경: Python 3.10, PyTorch 2.4.1 (CUDA 12.1), `mamba-ssm` 2.2.4, `deepspeed` 0.14.4.

### 데이터 준비

```bash
python -m vall_e.emb.qnt data/your_data   # .wav            -> EnCodec 토큰 (.qnt.pt)
python -m vall_e.emb.g2p data/your_data   # .normalized.txt -> 음소 (.phn.txt)
```

### 학습

```bash
# Mamba
python -m vall_e.train yaml=config/LibriTTS/ar-quarter-mamba.yml
python -m vall_e.train yaml=config/LibriTTS/nar-quarter-mamba.yml

# Transformer baseline
python -m vall_e.train yaml=config/LibriTTS/ar-quarter-transformer.yml
python -m vall_e.train yaml=config/LibriTTS/nar-quarter-transformer.yml
```

- 모든 설정은 CLI에서 덮어쓸 수 있습니다. 예: `backbone=mamba mamba_expand=2 use_wandb=true`
- 저장소에 포함된 1문장 샘플로 빠르게 동작만 확인: `python -m vall_e.train yaml=config/test/ar-mamba.yml`

### 내보내기 · 합성

```bash
python -m vall_e.export zoo/ar.pt  yaml=config/LibriTTS/ar-quarter-mamba.yml
python -m vall_e.export zoo/nar.pt yaml=config/LibriTTS/nar-quarter-mamba.yml
python -m vall_e "Hello world." reference.wav out.wav --ar-ckpt zoo/ar.pt --nar-ckpt zoo/nar.pt
```

### 테스트 · 벤치마크

```bash
pytest tests/                                             # 두 백본의 학습/생성/인과성 smoke test
python -m scripts.benchmark --model ar-quarter --decode-steps 300
python -m scripts.benchmark --model nar-quarter
```

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `vall_e/vall_e/base.py` | 공통 모델. `Attention`, `MambaMixer`, `Block`(백본 선택) |
| `vall_e/vall_e/ar.py`, `nar.py` | AR(1번째 코드북) / NAR(나머지 7개 코드북) 모델 |
| `vall_e/config.py` | 하이퍼파라미터 (`backbone`, `mamba_*` 포함) |
| `vall_e/train.py` | AR·NAR 공용 학습 스크립트 (DeepSpeed, 선택적 W&B 로깅) |
| `config/` | 백본별 실험 설정 |
| `scripts/benchmark.py` | 백본별 파라미터·속도·메모리 측정 |
| `tests/` | smoke test |

## Acknowledgements

- 기반 코드: [enhuiz/vall-e](https://github.com/enhuiz/vall-e) (MIT License). 데이터 파이프라인·학습기·baseline 모델은 원저자의 구현입니다.
- [state-spaces/mamba](https://github.com/state-spaces/mamba)
- [EnCodec](https://github.com/facebookresearch/encodec)은 CC-BY-NC 4.0 라이선스입니다. 토큰화·디코딩에 사용할 때 해당 라이선스를 따라야 합니다.

```bibtex
@article{wang2023neural,
  title={Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers},
  author={Wang, Chengyi and Chen, Sanyuan and Wu, Yu and Zhang, Ziqiang and Zhou, Long and Liu, Shujie and Chen, Zhuo and Liu, Yanqing and Wang, Huaming and Li, Jinyu and others},
  journal={arXiv preprint arXiv:2301.02111},
  year={2023}
}
@article{gu2023mamba,
  title={Mamba: Linear-Time Sequence Modeling with Selective State Spaces},
  author={Gu, Albert and Dao, Tri},
  journal={arXiv preprint arXiv:2312.00752},
  year={2023}
}
@article{defossez2022highfi,
  title={High Fidelity Neural Audio Compression},
  author={D{\'e}fossez, Alexandre and Copet, Jade and Synnaeve, Gabriel and Adi, Yossi},
  journal={arXiv preprint arXiv:2210.13438},
  year={2022}
}
```
