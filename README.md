# 피부암 병변 분류 (HAM10000) - CNN + Transformer

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python Version"/>
  <img src="https://img.shields.io/badge/Colab-GPU-yellow?logo=googlecolab" alt="Colab"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Task-Skin%20Lesion%20Classification-9cf" alt="Task"/>
</p>

> HAM10000 피부병변 이미지와 메타데이터를 이용해 7개 클래스를 분류하는 CNN+Transformer 기반 멀티모달 모델입니다. EDA → 전처리 → 학습 → (옵션) 튜닝 → 평가 흐름을 하나의 노트북으로 구성했습니다.

---

## 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 데이터 | HAM10000 (이미지 + 메타데이터) |
| 목표 | 7개 병변 클래스 다중분류 |
| 모델 | ResNet 백본 + Transformer Decoder + 메타 특성 결합 |
| 노트북 | `CNN+Transformer.ipynb` (통합) |
| 산출물 | `cnn_tf_mm_best.pth`, `cnn_tf_mm_tuned_best.pth` |

## 노트북 구성

- `CNN+Transformer.ipynb` : EDA → 전처리 → 학습 → (옵션) Optuna 튜닝 → 평가
- `CNN+Transformer_testset.ipynb` : Train/Val/Test(8:1:1) 분리 버전
- `CNN+Transformer_testset_TF32.ipynb` : TF32 활성화 버전

## 데이터 구조

```
project006_SkinCancer/
└─ data/
   ├─ HAM10000_metadata.csv
   ├─ HAM10000_images_part_1/
   └─ HAM10000_images_part_2/
```

## 실행 환경 (Google Colab)

- 실행 환경: Google Colab GPU 런타임
- GPU: NVIDIA A100 (Colab Pro/Pro+ 환경 기준, T4/V100에서도 동작)
- CPU/RAM: Colab 기본 제공 사양 (런타임에 따라 변동)
- OS: Ubuntu (Colab 기본 이미지)

### Python 및 주요 라이브러리 (Colab 기본 런타임 기준)

| 항목 | 버전 |
|------|------|
| Python | 3.12.x |
| PyTorch | 2.x |
| torchvision | 0.18.x |
| numpy | 2.0.x |
| pandas | 2.2.x |
| scikit-learn | 1.4.x |
| matplotlib | 3.8.x |
| seaborn | 0.13.x |
| optuna | (옵션) |

> Colab 런타임은 수시 업데이트됩니다. 정확한 버전 확인은 아래 코드를 Colab에서 실행하세요.

```python
import sys
import torch
import torchvision
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import seaborn

print("Python:", sys.version)
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("matplotlib:", matplotlib.__version__)
print("seaborn:", seaborn.__version__)
```

## 실행 방법 (Colab 권장)

1. Colab에서 본 저장소 업로드 또는 Google Drive 마운트
2. `data/` 경로에 HAM10000 데이터셋 배치
3. `CNN+Transformer.ipynb`를 순서대로 실행

## 참고

- 데이터 출처: HAM10000 (ISIC)
- 클래스 불균형 대응: WeightedRandomSampler 사용
- GPU 메모리에 따라 자동으로 batch size/backbone을 조정

---

## License

- 본 저장소는 교육/연구 목적의 예제입니다. 데이터 사용 정책은 HAM10000/ISIC 규정을 따릅니다.
