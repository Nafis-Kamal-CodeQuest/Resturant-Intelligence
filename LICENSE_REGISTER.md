# License Register — Restaurant Intelligence System

Last updated: Dec 2026. All versions confirmed from `pip show` or
`importlib.metadata` on the active `.venv` on 2026-12-13.

**How to verify:** run `python scripts/check_licenses.py` and
`python scripts/check_weights_meta.py` from the project root (`.venv` active,
`$env:PYTHONPATH = "src"`).

---

## Status key

| Status | Meaning |
|---|---|
| ✅ Approved | Licence text read and confirmed permissive for closed-source commercial use |
| ⚠️ Unverified | pip metadata or package files are blank / missing; needs manual check before shipping |
| ❌ Excluded | Known incompatible; must never be added |

---

## Runtime dependencies

| Component | Version installed | Used for | Licence (source) | Status | Where to verify |
|---|---|---|---|---|---|
| **RF-DETR code** (`rfdetr`) | 1.12.1 | Person detection backbone, training | Apache 2.0 (`pip show rfdetr`) | ✅ Approved | [github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr) — check `LICENSE` in repo root |
| **RF-DETR pretrained weights** (`rf-detr-nano.pth`) | — | Person detection inference | ⚠️ Unverified | ⚠️ Unverified — do not ship | No `LICENSE` file ships with the `rfdetr` package; no licence declaration found at the download URL. Check [github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr) model card and contact Roboflow before distributing a product that includes or depends on these weights. RF-DETR XL/2XL are additionally excluded pending their own check. |
| **MobileNetV3-Small code** (`torchvision`) | 0.29.2+cpu | Classifier feature extractor | BSD (string from `pip show torchvision`) | ✅ Approved for code | [github.com/pytorch/vision/blob/main/LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE) |
| **MobileNetV3-Small weights** (`IMAGENET1K_V1`) | — | Classifier feature extractor | ⚠️ Unverified | ⚠️ Unverified — do not ship | `w.meta` dict has no `"license"` key. Weights served from `https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth`. Check [github.com/pytorch/vision/tree/main/references/classification](https://github.com/pytorch/vision/tree/main/references/classification) for model card and any accompanying licence. The backbone is **swappable by configuration** (`backbone_fn` parameter in `CleaningClassifier` and `train_cleaning.py`) — if licence cannot be confirmed, replace with a verified alternative. |
| **PyTorch** (`torch`) | 2.15.0+cpu | Tensor ops, model inference | Composite: Apache-2.0, BSD-2-Clause, BSD-3-Clause, MIT, ISC, BSL-1.0, Zlib, LLVM-exception (`importlib.metadata`) | ✅ All listed licences are permissive | [github.com/pytorch/pytorch/blob/main/LICENSE](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| **OpenCV** (`opencv-python`) | 5.1.0.95 | Video I/O, image processing, crop extraction | Apache 2.0 for OpenCV itself; bundled FFmpeg binary is **LGPL-2.1** | ✅ Approved with shipping obligation | Licence text confirmed from `cv2/LICENSE-3RD-PARTY.txt` in the installed wheel. LGPL-2.1 permits closed-source products **provided**: (a) FFmpeg is dynamically linked — the wheel DLL satisfies this; (b) users can relink with a modified FFmpeg. **Shipping obligation:** include the LGPL notice and make `opencv_videoio_ffmpeg510_64.dll` replaceable. Do not statically link OpenCV with FFmpeg in any build. |
| **supervision** | 0.32.0 | Detection result handling (dependency of rfdetr/trackers) | MIT (`importlib.metadata`) | ✅ Approved | [github.com/roboflow/supervision/blob/develop/LICENSE.md](https://github.com/roboflow/supervision/blob/develop/LICENSE.md) — verify the metadata matches the repo |
| **trackers** (ByteTrack) | 2.7.0 | Multi-object tracking | Apache 2.0 (`pip show trackers`) | ✅ Approved | [github.com/roboflow/trackers](https://github.com/roboflow/trackers) — check `LICENSE` in repo root |
| **scikit-learn** | 1.9.1 | LogisticRegression, StandardScaler, metrics | BSD-3-Clause (`importlib.metadata`) | ✅ Approved | [github.com/scikit-learn/scikit-learn/blob/main/COPYING](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| **joblib** | 1.6.0 | Model serialisation (`joblib.dump/load`) | BSD-3-Clause (`importlib.metadata`) | ✅ Approved | [github.com/joblib/joblib/blob/main/LICENSE.txt](https://github.com/joblib/joblib/blob/main/LICENSE.txt) |
| **numpy** | 2.4.6 | Array ops throughout | Composite: BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 (`importlib.metadata`) | ✅ All listed licences are permissive | [github.com/numpy/numpy/blob/main/LICENSE.txt](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| **cloudpickle** | 3.1.3 | Serialisation (joblib dependency) | BSD-3-Clause (`importlib.metadata`) | ✅ Approved | [github.com/cloudpipe/cloudpickle/blob/master/LICENSE](https://github.com/cloudpipe/cloudpickle/blob/master/LICENSE) |
| **threadpoolctl** | 3.8.0 | Thread pool control (scikit-learn dependency) | BSD-3-Clause (`importlib.metadata`) | ✅ Approved | [github.com/joblib/threadpoolctl/blob/master/LICENSE](https://github.com/joblib/threadpoolctl/blob/master/LICENSE) |
| **narwhals** | 2.31.0 | Dataframe compatibility layer (scikit-learn dependency) | MIT (`importlib.metadata`) | ✅ Approved | [github.com/narwhals-dev/narwhals/blob/main/LICENSE](https://github.com/narwhals-dev/narwhals/blob/main/LICENSE) |

---

## Dev-only dependencies (not shipped to customers)

| Component | Version | Used for | Licence (source) | Status |
|---|---|---|---|---|
| **pytest** | 9.2.0 | Test runner | MIT (`importlib.metadata`) | ✅ Dev only |

---

## Datasets (reviewed)

| Dataset | Source | Licence | Status | Notes |
|---|---|---|---|---|
| Roboflow "Dining table clean / not clean" | Roboflow Universe | CC BY 4.0 (reported on dataset page) | ✅ Approved with attribution | Attribution required in model card and any published results. Images may originate from third parties — review dataset page for provenance before use. |
| Roboflow occupied/empty chair sets | Roboflow Universe | Mixed — some CC BY 4.0 | ⚠️ Review each before use | Licence varies per dataset. Check each dataset's page individually before fine-tuning. |
| Roboflow "Table Status Tracking", "Comptoire / table" | Roboflow Universe | Unknown | ❌ Do not use | Licence not verified. Do not train on these until each page's licence is read and approved. |

---

## Excluded components

| Component | Reason |
|---|---|
| **Ultralytics YOLO** | AGPL-3.0 — incompatible with closed-source commercial deployment |
| **RF-DETR XL / 2XL weights** | Licence of these specific weight files not verified; believed to differ from Nano–Large. Do not use until confirmed. |
| **FFmpeg standalone binary** | GPL-2.0+ — dev-only test tool (MediaMTX / FFmpeg RTSP rig). Must never be added to the project dependencies, the Python package, or the edge Docker image. OpenCV's bundled FFmpeg (LGPL-2.1, dynamically linked) is a separate tracked item above. |

---

## Shipping checklist (before any customer deployment)

- [ ] Confirm RF-DETR pretrained weight licence with Roboflow.
- [ ] Confirm MobileNetV3-Small weight licence with PyTorch team, or replace backbone with a verified alternative.
- [ ] Confirm `supervision` MIT licence matches the installed version (metadata was blank in older releases).
- [ ] Include LGPL-2.1 notice for bundled FFmpeg; ensure `opencv_videoio_ffmpeg510_64.dll` is replaceable (not statically linked).
- [ ] Attribution for any CC BY 4.0 datasets used in training must appear in the model card.
