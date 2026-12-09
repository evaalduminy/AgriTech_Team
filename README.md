# AgriTech — Coffee Leaf Disease Classifier (v5 + TTA)
## نظام تشخيص أمراض أوراق البن — الإصدار النهائي v5 مع التحقق الثنائي و 5x TTA

A two-stage, edge-ready Deep Learning inference system built on **MobileNetV2** with a **Cascaded OOD Gatekeeper (`0.25`)**, **Smart Rejection (`0.85`)**, and **5x Test-Time Augmentation (TTA)** for coffee leaf diagnosis across cross-continental field conditions (Uganda and Brazil).

---

## Architecture Overview

```text
Input Image
   │
   ▼  1:1 Center-Crop -> 224x224 RGB -> Normalize [-1.0, 1.0]
┌──────────────────────────────────────────────────────────┐
│ Stage 1: Gatekeeper Leaf Filter                          │
│ Model: gatekeeper_leaf_filter.tflite (2.20 MB, Float16)  │
│ Threshold: P(Leaf) >= 0.25                               │
└──────────────────────────────────────────────────────────┘
   │ < 0.25                              │ >= 0.25
   ▼                                     ▼
REJECT ("Not_A_Leaf")     ┌──────────────────────────────────────────────────────────┐
                          │ Stage 2: 4-Class Disease Classifier + 5x TTA             │
                          │ Model: coffee_model_adapted_v5.tflite (4.89 MB, Float16) │
                          │ TTA: Original, H-Flip, V-Flip, Rotate +10°, 90% Crop     │
                          │ Averaged Softmax -> Smart Rejection Threshold >= 0.85    │
                          └──────────────────────────────────────────────────────────┘
                             │ < 0.85                              │ >= 0.85
                             ▼                                     ▼
                   REJECT ("Uncertain")                  ACCEPT (Confirmed Diagnosis)
```

---

## Supported Classes (`labels.txt`)

| Index | Class Label |
| :---: | :--- |
| `0` | `Fungal_Disease` |
| `1` | `Healthy` |
| `2` | `Miner` |
| `3` | `Phoma` |

---

## Verified Benchmark Results (v5 + 5x TTA)

Evaluated on **SHA-256 deduplicated, zero-leakage** holdout sets (`0` SHA-256 overlap and `0` path overlap against the 1,800-image training/validation pool):

| Metric | Uganda Clean Test (`N = 1,208`) | Brazil Blind Test (`N = 612`) |
| :--- | :---: | :---: |
| **Overall Accuracy (v5 + 5x TTA)** | **90.89%** | **86.44%** |
| **Accepted-Decision Accuracy (`>= 0.85`)** | **98.66%** | **95.32%** |
| **Raw Single-Crop Baseline (v5)** | 88.82% | 86.27% |

- **Non-Miner to Miner False Positive Rate (Brazil, single-crop audit):** `3.80%` (`20 / 526`, below the `< 5.0%` acceptance target).
- **Training Configuration:** Unfroze last `40` MobileNetV2 layers, `10` epochs, Adam (`lr = 1e-5`), batch size `16`, trained on `1,800` balanced images (`600` clean Uganda + `1,200` Brazil across all 4 classes).

---

## Final Repository Artifacts

| File | Description | Size / SHA-256 |
| :--- | :--- | :--- |
| `coffee_model_adapted_v5.tflite` | Stage 2 4-class Float16 TFLite disease classifier | `5,131,248` B (`4.89 MB`) / `ADEB1F5F11D8E6BBC8AEB249415D605127800AE43ABBC7BD802FE70545048F8C` |
| `gatekeeper_leaf_filter.tflite` | Stage 1 binary OOD leaf filter (Float16 TFLite) | `2,307,440` B (`2.20 MB`) / `77594F2AD6BB19D04C33D831E24F5C09E97CD384644A06DF5817BEFD19D2B0FF` |
| `labels.txt` | Official 4-class index mapping | `Fungal_Disease`, `Healthy`, `Miner`, `Phoma` |
| `final_pipeline.py` | Reference Python TFLite inference pipeline with 5x TTA | Thresholds: `0.25` / `0.85` |
| `coffee_classifier_service.dart` | Flutter / Dart production service with 5x TTA (`tflite_flutter`, `image`) | Thresholds: `0.25` / `0.85` |
| `enhanced_adaptation_v5_report.json` | Complete SHA-256 leakage audit and v5 training/evaluation JSON | `0` overlap verified |
| `requirements.txt` | Python dependencies for reference TFLite evaluation | `tensorflow`, `numpy`, `pillow`, `scikit-learn` |

---

## Quick Start

### Python Inference (`final_pipeline.py`)
```python
from final_pipeline import TFLiteClassifier, predict_with_gatekeeper, DEFAULT_GATEKEEPER_TFLITE, DEFAULT_DISEASE_TFLITE

gatekeeper = TFLiteClassifier(DEFAULT_GATEKEEPER_TFLITE)
disease_model = TFLiteClassifier(DEFAULT_DISEASE_TFLITE)

result = predict_with_gatekeeper(
    "path/to/coffee_leaf.jpg",
    gatekeeper,
    disease_model,
    gk_thresh=0.25,
    conf_thresh=0.85,
    use_tta=True,
)
print(result["status"], result["decision"])
```

### Flutter / Dart Integration (`coffee_classifier_service.dart`)
1. Copy `coffee_model_adapted_v5.tflite`, `gatekeeper_leaf_filter.tflite`, and `labels.txt` into your Flutter `assets/` directory and declare them in `pubspec.yaml`.
2. Add `coffee_classifier_service.dart` to `lib/services/` with `tflite_flutter` and `image` dependencies.
3. Call `await service.loadModels();` and `service.predict(imageFile);`.

---

## Known Limitations
- **`Phoma` Recall (Uganda):** `77.47%` under 5x TTA (`76.28%` raw single-crop) on `N = 253` unseen clean samples.
- **External `Miner` Web Samples (`N = 5`):** `4/5` top-1 (`3/5` accepted at `>= 0.85`) single-crop; extreme coalescing `Miner` lesions resembling fungal blight or border lesions can trigger Smart Rejection under `0.85`.
- **Domain Shift:** Field lighting, backgrounds, and sensors outside Brazilian BRACOL and Ugandan datasets may trigger Smart Rejection (`< 0.85`) to prevent misdiagnosis.
