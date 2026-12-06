# Korean PP-OCRv6 Recognition (`korean-ppocrv6-small-rec` & `korean-ppocrv6-tiny-rec`)

General-purpose **Korean OCR text recognition** models built on **PP-OCRv6 (`small` & `tiny`)**, trained to recognize all **11,172 modern Hangul syllables** along with English, digits, and symbols.

## Pretrained Models (Hugging Face)
- **High Accuracy (`small`, 17.80 MB)**: [`Beeam9/korean-ppocrv6-small-rec`](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) — Locked Test Macro CER **1.192%** (CPU p50 **11.19 ms**)
- **Ultra-Lightweight (`tiny`, 6.05 MB)**: [`Beeam9/korean-ppocrv6-tiny-rec`](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) — Locked Test Macro CER **2.556%** (CPU p50 **3.91 ms**, 3.6× faster than PP-OCRv5 on CPU)

## Benchmark Results (봉인 시험셋 9,102줄 · 영수증 미포함)

학습 및 체크포인트 선택 과정에서 한 번도 노출되지 않은 봉인 시험셋 9,102줄(이미지 전량 RGB SHA-256 검증) 기준 결과입니다. 주 매크로 CER은 D1·D2·D4·D5·D6의 산술평균입니다.

| Model | Macro CER | Overall CER / EM | D1 인쇄단어 | D2 인쇄문장 | D3 11,172음절 (상용/희소) | D4 실사 | D5 일반문장 | D6 혼합문 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PP-OCRv5` (official Korean) | 4.655% | 5.41% / 52.7% | 3.94% | 2.81% | 73.55% (53.2 / 0.0%) | 7.74% | 2.79% | 6.005% |
| **`korean-ppocrv6-small-rec`** | **1.192%** | **0.54% / 94.2%** | **1.02%** | **0.30%** | **10.40% (92.6 / 86.6%)** | **4.51%** | **0.11%** | **0.018%** |
| **`korean-ppocrv6-tiny-rec`** | **2.556%** | **1.32% / 86.0%** | **2.05%** | **1.78%** | **22.60% (80.8 / 74.0%)** | **8.08%** | **0.19%** | **0.686%** |

### Latency & Model Size (Batch=1, FP32, 200 Test Crops)

| Model | Size | GPU p50 / p95 (RTX 5070 Ti) | CPU p50 / p95 (4 threads) |
|---|---:|---:|---:|
| `PP-OCRv5` (official Korean) | 13.34 MB | 4.63 / 8.96 ms | 14.28 / 17.45 ms |
| **`korean-ppocrv6-small-rec`** | 17.80 MB | 5.24 / 8.58 ms | **11.19 / 15.61 ms** |
| **`korean-ppocrv6-tiny-rec`** | **6.05 MB** | **3.10 / 6.08 ms** | **3.91 / 5.13 ms** |


## Training Datasets & Attributions (학습 데이터셋 및 출처)

본 모델은 아래의 공개·허가 데이터셋과 오픈 폰트를 조합한 100,000장 학습 풀(15에폭 = 1,500,000 노출, 평가셋과 7개 항목 누수 0건 검증)로 학습되었습니다.

1. **AI-Hub 한국어 글자체 이미지 (Dataset ID: 81)** — 전체 학습 풀의 85% (85,000장)
   - 출처: [AI-Hub 한국어 글자체 이미지](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=81) (과학기술정보통신부 · 한국지능정보사회진흥원(NIA))
   - 사용 범위: 인쇄체 음절·단어·문장(`02`, 42,330장), 증강(`03`, 12,169장), 실사 단어(`04`, 30,501장) — KS X 1001 상용 2,350자 포함 한글 전체 11,172음절 커버
   - 참고: AI-Hub 데이터셋은 원천 데이터 재배포가 제한되므로, 본 저장소에는 학습된 모델 가중치와 평가 요약만 포함합니다.
2. **한국어 위키백과 (Korean Wikipedia Dump)** — 전체 학습 풀의 10% (10,000장, 단문 7,500 + 장문 2,500)
   - 출처: [Wikimedia Dumps (`kowiki-latest-pages-articles.xml.bz2`)](https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2)
   - 라이선스: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
3. **규칙 기반 혼합 문자열 합성 데이터 (Synthetic Mixed-Text Templates)** — 전체 학습 풀의 5% (5,000장)
   - 숫자·영문·기호·한글 혼합 패턴(가격·날짜·코드·단위 등)에 대한 비한글 망각 방지용 자체 합성 데이터
4. **합성 렌더링 폰트 (Google Fonts, SIL Open Font License 1.1)**
   - `NanumGothic-Regular.ttf` ([google/fonts - ofl/nanumgothic](https://github.com/google/fonts/tree/main/ofl/nanumgothic))
   - `NanumMyeongjo-Regular.ttf` ([google/fonts - ofl/nanummyeongjo](https://github.com/google/fonts/tree/main/ofl/nanummyeongjo))
   - `GowunBatang-Regular.ttf` ([google/fonts - ofl/gowunbatang](https://github.com/google/fonts/tree/main/ofl/gowunbatang))
5. **베이스 모델 및 문자 사전**
   - [PaddlePaddle / PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (`PP-OCRv6_small_rec`, `PP-OCRv6_tiny_rec`, `ppocrv5_korean_dict.txt`, Apache-2.0 License)


## Quickstart

```bash
python scripts/infer_example.py models/korean-ppocrv6-small-rec path/to/line_crop.png
```

## Repository Structure
- `models/korean-ppocrv6-small-rec/` — Exported Paddle Inference package (`inference.json`, `inference.pdiparams`, `inference.yml`)
- `models/korean-ppocrv6-tiny-rec/` — Exported Paddle Inference package (`inference.json`, `inference.pdiparams`, `inference.yml`)
- `benchmarks/locked_test_9102.csv` — Full locked test set metrics (9,102 rows)
- `scripts/infer_example.py` — Standalone Paddle Inference script

## License
- Model weights and code are released under the **Apache-2.0 License** (following PaddleOCR).
- Please follow the respective licenses of the training datasets and fonts listed above.
