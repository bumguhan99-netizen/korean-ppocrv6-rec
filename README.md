# General-Purpose Korean PP-OCRv6 Recognizers (`korean-ppocrv6-small-rec` & `korean-ppocrv6-tiny-rec` · v1.0)

[![Small 30d](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FBeeam9%2Fkorean-ppocrv6-small-rec&query=%24.downloads&label=small%20(30d)&color=ffd21e&logo=huggingface)](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) [![Small Total](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FBeeam9%2Fkorean-ppocrv6-small-rec%3Fexpand%5B%5D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=small%20(Total)&color=blue&logo=huggingface)](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) [![Tiny 30d](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FBeeam9%2Fkorean-ppocrv6-tiny-rec&query=%24.downloads&label=tiny%20(30d)&color=ffd21e&logo=huggingface)](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) [![Tiny Total](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FBeeam9%2Fkorean-ppocrv6-tiny-rec%3Fexpand%5B%5D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=tiny%20(Total)&color=blue&logo=huggingface)](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) [![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://www.apache.org/licenses/LICENSE-2.0)

[English](#english) | [한국어](#한국어) | **[프로젝트 포트폴리오 (내부 벤치마크 포함)](./PORTFOLIO.md)**

---

<a id="english"></a>

## English

General-purpose Korean text recognition models built from **`PP-OCRv6_small_rec`** and **`PP-OCRv6_tiny_rec`** (`PaddleOCR`), trained to recognize all **11,172 modern Hangul syllables** alongside English, digits, and punctuation (`ppocrv5_korean_dict.txt`, 11,946 characters).

- **`korean-ppocrv6-small-rec` (`17.80 MB`, High Accuracy)**: Locked Test Macro CER **`1.192%`** (`94.2%` EM) · CPU p50 **`11.19 ms`** · [`Hugging Face`](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) (`sha256:f9b60ad72d5f547f...`)
- **`korean-ppocrv6-tiny-rec` (`6.05 MB`, Ultra-Lightweight)**: Locked Test Macro CER **`2.556%`** (`86.0%` EM) · CPU p50 **`3.91 ms`** (**3.6× faster than PP-OCRv5**) · [`Hugging Face`](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) (`sha256:facee12f70742675...`)

---

### 1. Stage-by-Stage Progression: Base Transfer → 11,172-Syllable Training → Anti-Forgetting `B′` Mix → 1.5M Scale-Up

Official `PP-OCRv6` checkpoints do not ship with Korean Hangul weights, and naive Korean fine-tuning on printed Hangul alone causes severe **non-Hangul forgetting** (D6 symbol error spiking to `33.4%~35.0%`). We solved this systematically across controlled stages on a locked validation set (`9,109` lines, zero leakage across 7 hashes):

| Stage | Model / Recipe | Val Macro CER ↓ | D3 11,172 Syllables CER ↓<br/>*(Common / Rare Acc ↑)* | D6 Symbol Error ↓ |
| :---: | :--- | :---: | :---: | :---: |
| **Ref** | **Official Korean `PP-OCRv5_mobile_rec`** (`13.34 MB`, zero extra tuning) | `3.625%` | `73.75%` *(55.5% / 0.0%)* | `0.720%` |
| **0** | **Head-Transplanted `PP-OCRv6` Init** (`small` / `tiny`, 0 exposures) | `76.79%` / `76.99%` | `111.9%` / `102.2%` | `0.88%` / `0.16%` |
| **1** | **500k Exposures — AI-Hub 81 Only (`Mix A`)** (`small` / `tiny`) | `2.160%` / `3.308%` | `59.45%` / `44.60%` | `33.42%` / `34.96%` *(forgetting)* |
| **2** | **500k Exposures — `B′` 15% Synthetic Mix** (`small` / `tiny`) | `1.142%` / `1.998%` | `61.05%` / `55.75%` | **`0.000%`** / `1.000%` |
| **3** | **Final `v1.0` — 1.5M Exposures (`B′` 15% Mix)** (`small` / `tiny`) | **`1.014%` / `1.918%`** | **`4.00%`** *(98.6/93.4%)* / **`21.25%`** *(79.0/78.5%)* | **`0.000%`** / `1.300%` |

> **Key Takeaway**:
> - **Stage 1 → Stage 2 (`B′` 15% mix)**: Adding 10% Korean Wikipedia sentences + 5% mixed-text templates cut validation macro CER by **`-1.164%p [-1.872, -0.580]`** and eliminated symbol forgetting (`33.42% → 0.000%` on `small`).
> - **Stage 2 → Stage 3 (500k → 1.5M exposures)**: Scaling to 15 epochs unlocked all **11,172 Hangul syllables**, slashing `small` D3 error **`61.05% → 4.00%`** (`98.6%` common / `93.4%` rare accuracy) and `tiny` D3 error **`55.75% → 21.25%`**.

---

### 2. Final Locked Test Benchmark Results (`9,102` Unseen Lines · Zero Leakage)

Evaluated once on the **sealed test set (`9,102` lines**, completely held out from training and checkpoint selection, every image verified by RGB SHA-256). Primary Macro CER is the unweighted mean of `D1, D2, D4, D5, D6`.

| Model | Macro CER ↓ | Overall CER ↓ / **Line EM ↑** | D1 Print Word | D2 Print Sent | D3 11,172 Syllables<br/>*(Common / Rare Acc)* | D4 Real Scene | D5 General Sent | D6 Mixed Text |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PP-OCRv6-small` Init | `78.927%` | `72.15%` / `5.7%` | `103.62%` | `96.21%` | `109.20%` | `64.97%` | `95.15%` | `34.682%` |
| `PP-OCRv6-tiny` Init | `78.167%` | `71.43%` / `5.3%` | `102.24%` | `93.53%` | `101.10%` | `65.19%` | `91.93%` | `37.946%` |
| Official Korean `PP-OCRv5` (`13.34 MB`) | `4.655%` | `5.41%` / `52.7%` | `3.94%` | `2.81%` | `73.55%` *(53.2 / 0.0%)* | `7.74%` | `2.79%` | `6.005%` |
| **`korean-ppocrv6-small-rec` (`17.80 MB`)** | **`1.192%`** | **`0.54%` / `94.2%`** | **`1.02%`** | **`0.30%`** | **`10.40%`** *(92.6 / 86.6%)* | **`4.51%`** | **`0.11%`** | **`0.018%`** |
| **`korean-ppocrv6-tiny-rec` (`6.05 MB`)** | **`2.556%`** | **`1.32%` / `86.0%`** | **`2.05%`** | **`1.78%`** | **`22.60%`** *(80.8 / 74.0%)* | `8.08%` | **`0.19%`** | **`0.686%`** |

- **Paired Group Bootstrap 95% CI (2,000 replicates)**:
  - `korean-ppocrv6-small-rec − official PP-OCRv5`: **`-3.463%p [-4.101, -2.868]`** (**~3.9× lower error**)
  - `korean-ppocrv6-tiny-rec − official PP-OCRv5`: **`-2.100%p [-2.715, -1.543]`** (**~1.8× lower error**)

#### Real-World Scene (`D4`) & Long-Line Document (`D5`) Breakdown (CER ↓ / Line EM ↑)

| Everyday Scenario (Test Split) | Official Korean `PP-OCRv5` | **`korean-ppocrv6-small-rec`** | **`korean-ppocrv6-tiny-rec`** |
| :--- | :---: | :---: | :---: |
| Street Signboards (`500` lines) | `9.59%` (`78.2%`) | **`6.24%` (`84.8%`)** | `10.82%` (`77.0%`) |
| Road / Traffic Signs (`500` lines) | `5.11%` (`88.6%`) | **`3.06%` (`92.8%`)** | **`5.01%` (`89.8%`)** |
| Book Covers (`500` lines) | `9.17%` (`84.6%`) | **`5.05%` (`88.8%`)** | **`7.88%` (`84.4%`)** |
| Product Packaging (`500` lines) | `7.42%` (`83.0%`) | **`3.88%` (`90.6%`)** | `8.61%` (`81.2%`) |
| General Documents ≤50 chars (`1,633` lines) | `2.61%` (`56.6%`) | **`0.14%` (`97.6%`)** | **`0.22%` (`95.7%`)** |
| Long Korean Lines 51–78 chars (`367` lines) | `3.05%` (`4.4%`) | **`0.08%` (`96.2%`)** | **`0.16%` (`90.5%`)** |

#### Model Size & Latency (Batch=1, FP32, 200 Sealed Test Crops)

| Model | Size | GPU p50 / p95 (RTX 5070 Ti) | CPU p50 / p95 (4 threads) |
| :--- | :---: | :---: | :---: |
| Official Korean `PP-OCRv5` | `13.34 MB` | `4.63` / `8.96 ms` | `14.28` / `17.45 ms` |
| **`korean-ppocrv6-small-rec`** | `17.80 MB` | `5.24` / `8.58 ms` | **`11.19` / `15.61 ms`** *(22% faster than v5)* |
| **`korean-ppocrv6-tiny-rec`** | **`6.05 MB`** | **`3.10` / `6.08 ms`** | **`3.91` / `5.13 ms`** *(3.6× faster than v5)* |

---

### 3. Training Datasets & Attributions

Trained on a strictly leakage-audited **100,000-image pool** (15 epochs = 1,500,000 exposures; 0 overlap with validation/test across RGB, phrase, font family, photo pHash cluster, Wikipedia document, and template):

1. **AI-Hub Korean Font Image Dataset (Dataset ID: 81)** — 85% (`85,000` images: printed `02` 42,330 + augmented `03` 12,169 + real-world scene words `04` 30,501)
   - Source: [AI-Hub Dataset 81 (한국어 글자체 이미지)](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=81) (MSIT / NIA, Republic of Korea)
   - Note: Raw AI-Hub images are not redistributed here; only trained model weights and benchmark summaries are provided.
2. **Korean Wikipedia Dump** — 10% (`10,000` synthetic lines: 7,500 short + 2,500 long)
   - Source: [Wikimedia Dumps (`kowiki-latest-pages-articles.xml.bz2`)](https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2) · License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
3. **Rule-Based Synthetic Mixed-Text Templates** — 5% (`5,000` lines covering digits, English, symbols, prices, dates, codes)
4. **Open Fonts Used for Synthetic Rendering** ([Google Fonts](https://github.com/google/fonts), **SIL Open Font License 1.1**):
   - `NanumGothic-Regular.ttf` ([ofl/nanumgothic](https://github.com/google/fonts/tree/main/ofl/nanumgothic))
   - `NanumMyeongjo-Regular.ttf` ([ofl/nanummyeongjo](https://github.com/google/fonts/tree/main/ofl/nanummyeongjo))
   - `GowunBatang-Regular.ttf` ([ofl/gowunbatang](https://github.com/google/fonts/tree/main/ofl/gowunbatang))
5. **Base Architecture & Dictionary**:
   - [PaddlePaddle / PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (`PP-OCRv6_small_rec`, `PP-OCRv6_tiny_rec`, `ppocrv5_korean_dict.txt`, Apache-2.0)

---

### 4. Known Limitations & Usage

- **Single-Line Recognition Only**: Expects horizontally cropped text lines (`height=48`, dynamic width `320~3200`). Pair with a text detector (e.g., `PP-OCRv5_mobile_det` or `PP-OCRv6_medium_det`) for full-page OCR.
- **Specialized Domains**: Trained with zero receipt/handwriting data. Specialized formats (e.g., thermal dot-matrix receipts with comma-no-space amounts or wide-spaced headers) benefit from brief domain fine-tuning.

```python
import math, unicodedata
from pathlib import Path
import cv2, numpy as np, paddle, yaml

def load_recognizer(model_dir: str, use_gpu: bool = False):
    model_dir = Path(model_dir)
    yml = yaml.safe_load((model_dir / "inference.yml").read_text(encoding="utf-8"))
    chars = list(yml["PostProcess"]["character_dict"])
    if chars[-1] != " ":
        chars.append(" ")
    cfg = paddle.inference.Config(str(model_dir / "inference.json"), str(model_dir / "inference.pdiparams"))
    if use_gpu:
        cfg.enable_use_gpu(512, 0)
    else:
        cfg.disable_gpu()
        cfg.set_cpu_math_library_num_threads(4)
    cfg.disable_glog_info()
    predictor = paddle.inference.create_predictor(cfg)
    inp = predictor.get_input_handle(predictor.get_input_names()[0])
    out = predictor.get_output_handle(predictor.get_output_names()[0])

    def recognize(img_bgr: np.ndarray, width_max: int = 3200) -> str:
        h, w = img_bgr.shape[:2]
        cw = min(width_max, max(1, math.ceil(48 * w / h)))
        ch = min(48, max(1, round(h * width_max / w)))
        resized = cv2.resize(img_bgr, (cw, ch))
        W = (max(320, cw) + 31) // 32 * 32
        x = np.zeros((1, 3, 48, W), np.float32)
        top = (48 - ch) // 2
        x[0, :, top : top + ch, :cw] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        inp.reshape(x.shape); inp.copy_from_cpu(x); predictor.run()
        ids = out.copy_to_cpu().argmax(axis=2)[0]
        valid = ids[(ids != 0) & np.r_[True, ids[1:] != ids[:-1]]]
        return unicodedata.normalize("NFC", "".join(chars[j - 1] for j in valid if 1 <= j <= len(chars)))

    return recognize
```

### 5. Included Files & License

- `models/korean-ppocrv6-small-rec/` — Exported Paddle Inference package (`17.80 MB`)
- `models/korean-ppocrv6-tiny-rec/` — Exported Paddle Inference package (`6.05 MB`)
- `benchmarks/locked_test_9102.csv` — Full locked test set benchmark CSV (9,102 lines)
- `scripts/infer_example.py` — Standalone Paddle Inference CLI script
- **License**: **Apache-2.0** (matching PaddleOCR base models). Please comply with the respective licenses of the datasets and fonts cited above.

---

<a id="한국어"></a>

## 한국어

**`PP-OCRv6_small_rec`** 및 **`PP-OCRv6_tiny_rec`** (`PaddleOCR`) 기반으로 구축한 **범용 한국어 한 줄 문자 인식기** 저장소입니다. 현대 한글 **11,172음절 전체**와 영문·숫자·기호(`ppocrv5_korean_dict.txt`, 총 11,946자)를 지원합니다.

- **`korean-ppocrv6-small-rec` (`17.80 MB`, 고정확도)**: 봉인 시험 매크로 CER **`1.192%`** (줄 완전일치 **`94.2%`**) · CPU p50 **`11.19 ms`** · [`Hugging Face`](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) (`sha256:f9b60ad72d5f547f...`)
- **`korean-ppocrv6-tiny-rec` (`6.05 MB`, 초경량·고속)**: 봉인 시험 매크로 CER **`2.556%`** (줄 완전일치 **`86.0%`**) · CPU p50 **`3.91 ms`** (**PP-OCRv5 대비 CPU 3.6배 속도**) · [`Hugging Face`](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) (`sha256:facee12f70742675...`)

---

### 1. 단계별 성능 개선 과정: 초기 이식 → 11,172음절 학습 → 비한글 망각 방지(`B′`) → 150만 노출 확대

공식 `PP-OCRv6` 가중치에는 한국어(한글) 사전 가중치가 포함되어 있지 않으며, AI-Hub 인쇄체만으로 단순 튜닝하면 **비한글 망각**(D6 기호 오류율 `33.4%~35.0%` 급등)이 발생합니다. 이를 7개 항목 누수 0건으로 잠근 고정 검증셋(`9,109`줄)에서 단계적으로 해결했습니다.

| 단계 | 모델 / 학습 구성 | 검증 매크로 CER ↓ | D3 11,172음절 CER ↓<br/>*(상용 / 희소 정확도 ↑)* | D6 기호 오류율 ↓ |
| :---: | :--- | :---: | :---: | :---: |
| **기준** | **공식 한국어 `PP-OCRv5_mobile_rec`** (`13.34 MB`, 미튜닝) | `3.625%` | `73.75%` *(55.5% / 0.0%)* | `0.720%` |
| **0** | **한국어 헤드 이식 직후 `PP-OCRv6`** (`small` / `tiny`, 0노출) | `76.79%` / `76.99%` | `111.9%` / `102.2%` | `0.88%` / `0.16%` |
| **1** | **50만 노출 — AI-Hub 81 단독 (`배합 A`)** (`small` / `tiny`) | `2.160%` / `3.308%` | `59.45%` / `44.60%` | `33.42%` / `34.96%` *(망각 발생)* |
| **2** | **50만 노출 — `B′` 15% 합성 배합** (`small` / `tiny`) | `1.142%` / `1.998%` | `61.05%` / `55.75%` | **`0.000%`** / `1.000%` |
| **3** | **최종 `v1.0` — 150만 노출 (`B′` 15% 배합)** (`small` / `tiny`) | **`1.014%` / `1.918%`** | **`4.00%`** *(98.6/93.4%)* / **`21.25%`** *(79.0/78.5%)* | **`0.000%`** / `1.300%` |

> **핵심 요약**:
> 1. **1단계 → 2단계 (`B′` 15% 합성 배합)**: 한국어 위키 문장 10% + 혼합 문자열 5%를 조합해 두 모델 평균 매크로 CER을 **`-1.164%p [-1.872, -0.580]`** 유의미하게 낮추고, `small` 기준 D6 기호 오류를 **`33.42% → 0.000%`**로 완전 해소했습니다.
> 2. **2단계 → 3단계 (50만 → 150만 노출 확대)**: 15에폭 확대 학습으로 희소 음절까지 충분히 수렴시키며 `small`의 D3 11,172음절 오류율을 **`61.05% → 4.00%`**(상용 `98.6%` / 희소 `93.4%`), `tiny`를 **`55.75% → 21.25%`**로 대폭 개선했습니다.

---

### 2. 최종 봉인 시험 성적표 (`9,102`줄 · 학습·선택 전 과정 미노출)

학습 및 체크포인트 선택 과정에서 단 한 번도 열지 않은 **봉인 시험셋(`9,102`줄, 전량 RGB SHA-256 무결성 검증)**에서 1회 최종 평가한 결과입니다. 주 매크로 CER은 `D1·D2·D4·D5·D6` 5개 영역의 산술평균입니다.

| 모델 | 주 매크로 CER ↓ | 전체 CER ↓ / **줄 완전일치 ↑** | D1 인쇄단어 | D2 인쇄문장 | D3 11,172음절<br/>*(상용 / 희소 정확도)* | D4 실사 | D5 일반문장 | D6 혼합문 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PP-OCRv6-small` 초기 | `78.927%` | `72.15%` / `5.7%` | `103.62%` | `96.21%` | `109.20%` | `64.97%` | `95.15%` | `34.682%` |
| `PP-OCRv6-tiny` 초기 | `78.167%` | `71.43%` / `5.3%` | `102.24%` | `93.53%` | `101.10%` | `65.19%` | `91.93%` | `37.946%` |
| 공식 한국어 `PP-OCRv5` (`13.34 MB`) | `4.655%` | `5.41%` / `52.7%` | `3.94%` | `2.81%` | `73.55%` *(53.2 / 0.0%)* | `7.74%` | `2.79%` | `6.005%` |
| **`korean-ppocrv6-small-rec` (`17.80 MB`)** | **`1.192%`** | **`0.54%` / `94.2%`** | **`1.02%`** | **`0.30%`** | **`10.40%`** *(92.6 / 86.6%)* | **`4.51%`** | **`0.11%`** | **`0.018%`** |
| **`korean-ppocrv6-tiny-rec` (`6.05 MB`)** | **`2.556%`** | **`1.32%` / `86.0%`** | **`2.05%`** | **`1.78%`** | **`22.60%`** *(80.8 / 74.0%)* | `8.08%` | **`0.19%`** | **`0.686%`** |

- **그룹 단위 쌍대 부트스트랩 95% 신뢰구간 (2,000회)**:
  - `korean-ppocrv6-small-rec − 공식 PP-OCRv5`: **`-3.463%p [-4.101, -2.868]`** (오류율 약 **3.9배 감소**)
  - `korean-ppocrv6-tiny-rec − 공식 PP-OCRv5`: **`-2.100%p [-2.715, -1.543]`** (오류율 약 **1.8배 감소**)

#### 일상 실사(`D4`) · 문서/긴 문장(`D5`) 세부 비교 (CER ↓ / 줄 완전일치율 ↑)

| 일상 활용 시나리오 (봉인 시험셋) | 공식 한국어 `PP-OCRv5` | **`korean-ppocrv6-small-rec`** | **`korean-ppocrv6-tiny-rec`** |
| :--- | :---: | :---: | :---: |
| 거리 간판 (`500`줄) | `9.59%` (`78.2%`) | **`6.24%` (`84.8%`)** | `10.82%` (`77.0%`) |
| 도로 표지판 (`500`줄) | `5.11%` (`88.6%`) | **`3.06%` (`92.8%`)** | **`5.01%` (`89.8%`)** |
| 책 표지 (`500`줄) | `9.17%` (`84.6%`) | **`5.05%` (`88.8%`)** | **`7.88%` (`84.4%`)** |
| 상품 패키지 (`500`줄) | `7.42%` (`83.0%`) | **`3.88%` (`90.6%`)** | `8.61%` (`81.2%`) |
| 일반 문서 ≤50자 (`1,633`줄) | `2.61%` (`56.6%`) | **`0.14%` (`97.6%`)** | **`0.22%` (`95.7%`)** |
| 긴 문장 51~78자 (`367`줄) | `3.05%` (`4.4%`) | **`0.08%` (`96.2%`)** | **`0.16%` (`90.5%`)** |

#### 모델 크기 및 실사용 응답 속도 (배치 1, FP32, 시험셋 200줄 실측)

| 모델 | 크기 | GPU p50 / p95 (RTX 5070 Ti) | CPU p50 / p95 (4스레드) |
| :--- | :---: | :---: | :---: |
| 공식 한국어 `PP-OCRv5` | `13.34 MB` | `4.63` / `8.96 ms` | `14.28` / `17.45 ms` |
| **`korean-ppocrv6-small-rec`** | `17.80 MB` | `5.24` / `8.58 ms` | **`11.19` / `15.61 ms`** *(v5 대비 22% 빠름)* |
| **`korean-ppocrv6-tiny-rec`** | **`6.05 MB`** | **`3.10` / `6.08 ms`** | **`3.91` / `5.13 ms`** *(v5 대비 3.6배 빠름)* |

---

### 3. 학습 데이터셋 및 원천 출처

검증·시험셋과 7개 항목(이미지 RGB, 문구, 글꼴 계열, 사진 pHash 그룹, 위키 원문서, 템플릿 계열) 교집합 **0건**이 검증된 **100,000장 학습 풀**(15에폭 = 1,500,000 노출)을 사용했습니다.

1. **AI-Hub 한국어 글자체 이미지 (Dataset ID: 81)** — 85% (`85,000`장: 인쇄체 `02` 42,330장 + 증강 `03` 12,169장 + 실사 단어 `04` 30,501장)
   - 출처: [AI-Hub 한국어 글자체 이미지 (Dataset 81)](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=81) (과학기술정보통신부 · 한국지능정보사회진흥원(NIA))
   - 참고: 원천 데이터 재배포 제한에 따라 본 저장소에는 학습된 모델 가중치와 평가 요약만 포함합니다.
2. **한국어 위키백과 덤프 (Korean Wikipedia)** — 10% (`10,000`장: 단문 7,500 + 장문 2,500)
   - 출처: [Wikimedia Dumps (`kowiki-latest-pages-articles.xml.bz2`)](https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2) · 라이선스: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
3. **자체 규칙 기반 혼합 문자열 합성 (Synthetic Mixed-Text Templates)** — 5% (`5,000`장: 숫자·영문·기호·가격·날짜·코드 혼합)
4. **합성 렌더링 오픈 폰트** ([Google Fonts](https://github.com/google/fonts), **SIL Open Font License 1.1**):
   - `NanumGothic-Regular.ttf` ([ofl/nanumgothic](https://github.com/google/fonts/tree/main/ofl/nanumgothic))
   - `NanumMyeongjo-Regular.ttf` ([ofl/nanummyeongjo](https://github.com/google/fonts/tree/main/ofl/nanummyeongjo))
   - `GowunBatang-Regular.ttf` ([ofl/gowunbatang](https://github.com/google/fonts/tree/main/ofl/gowunbatang))
5. **베이스 모델 및 문자 사전**:
   - [PaddlePaddle / PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (`PP-OCRv6_small_rec`, `PP-OCRv6_tiny_rec`, `ppocrv5_korean_dict.txt`, Apache-2.0)

---

### 4. 알려진 한계 및 사용 방법

- **단일 줄 인식기(Rec)**: 가로로 크롭된 한 줄 이미지(`height=48`, 동적 폭 `320~3200`)를 입력으로 받습니다. 전체 페이지 OCR에는 별도의 텍스트 검출기(`PP-OCRv5_mobile_det`, `PP-OCRv6_medium_det` 등)와 조합해 사용하세요.
- **특수 도메인 안내**: 손글씨·영수증 데이터는 0건으로 학습된 순수 범용 모델입니다. 열전사 도트 폰트 영수증처럼 특수한 띄어쓰기·글꼴 분포가 있는 환경에서는 소량의 도메인 파인튜닝을 권장합니다.

```python
import math, unicodedata
from pathlib import Path
import cv2, numpy as np, paddle, yaml

def load_recognizer(model_dir: str, use_gpu: bool = False):
    model_dir = Path(model_dir)
    yml = yaml.safe_load((model_dir / "inference.yml").read_text(encoding="utf-8"))
    chars = list(yml["PostProcess"]["character_dict"])
    if chars[-1] != " ":
        chars.append(" ")
    cfg = paddle.inference.Config(str(model_dir / "inference.json"), str(model_dir / "inference.pdiparams"))
    if use_gpu:
        cfg.enable_use_gpu(512, 0)
    else:
        cfg.disable_gpu()
        cfg.set_cpu_math_library_num_threads(4)
    cfg.disable_glog_info()
    predictor = paddle.inference.create_predictor(cfg)
    inp = predictor.get_input_handle(predictor.get_input_names()[0])
    out = predictor.get_output_handle(predictor.get_output_names()[0])

    def recognize(img_bgr: np.ndarray, width_max: int = 3200) -> str:
        h, w = img_bgr.shape[:2]
        cw = min(width_max, max(1, math.ceil(48 * w / h)))
        ch = min(48, max(1, round(h * width_max / w)))
        resized = cv2.resize(img_bgr, (cw, ch))
        W = (max(320, cw) + 31) // 32 * 32
        x = np.zeros((1, 3, 48, W), np.float32)
        top = (48 - ch) // 2
        x[0, :, top : top + ch, :cw] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        inp.reshape(x.shape); inp.copy_from_cpu(x); predictor.run()
        ids = out.copy_to_cpu().argmax(axis=2)[0]
        valid = ids[(ids != 0) & np.r_[True, ids[1:] != ids[:-1]]]
        return unicodedata.normalize("NFC", "".join(chars[j - 1] for j in valid if 1 <= j <= len(chars)))

    return recognize
```

### 5. 포함 파일 및 라이선스

- `models/korean-ppocrv6-small-rec/` — Paddle Inference 추론 패키지 (`17.80 MB`)
- `models/korean-ppocrv6-tiny-rec/` — Paddle Inference 추론 패키지 (`6.05 MB`)
- `benchmarks/locked_test_9102.csv` — 봉인 시험셋 9,102줄 전체 벤치마크 CSV
- `scripts/infer_example.py` — 단독 실행 가능한 Paddle Inference 추론 예제
- **라이선스**: 베이스 모델(`PP-OCRv6` / PaddleOCR)과 동일한 **Apache-2.0** 라이선스를 따릅니다. 학습에 사용된 데이터셋 및 폰트는 각 원천 라이선스를 준수합니다.
