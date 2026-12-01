# Bi-Temporal Siamese Deep Learning for Aerial Image Change Detection (LEVIR-CD+)

**Digital Egypt Pioneers Initiative (DEPI) — Artificial Intelligence Track — Graduation Project**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete system for detecting new construction in satellite / aerial imagery: a
Siamese U-Net trained on **LEVIR-CD+**, a tiled inference engine that handles full
1024×1024 scenes, and a browser studio that turns a change mask into physical
measurements (m², hectares, building counts, density class).

Given two images of the same area taken years apart (T1 and T2), the model outputs
a pixel mask of what changed: new buildings, extensions, and demolitions.

---

## Team and engineering ownership

| # | Team member | Role | Owns |
|:-:|---|---|---|
| 1 | **Ahmed Refaat Abd-Elmotelb** | Lead ML Engineer & Pipeline Architect | Training pipeline, tiled inference engine, production web server and REST API, project documentation |
| 2 | **Ahmed Reda Mohamed** | Deep Learning Specialist & Loss Design | Siamese U-Net architecture and the Diff-Cat fusion block, weighted BCE + soft Dice loss, ablation runs |
| 3 | **Raeed Youssef Mahfouz** | Data Systems & Augmentation Specialist | LEVIR-CD+ discovery and zero-leakage splits, synchronized flip/rotation augmentation, bundled demo scenes, morphological post-processing |
| 4 | **Ahmed Mohamed Qotb** | Evaluation Metrics & QA Lead | IoU/F1/precision/recall meters, test-split benchmarks, confusion-matrix and error-map analysis, verification reports |

---

## Results (LEVIR-CD+ official test split, 348 scenes, no test-time augmentation)

| Model | Fusion | Loss | Precision | Recall | IoU | F1 |
|---|---|---|:-:|:-:|:-:|:-:|
| Diff-Cat U-Net (thr 0.5) | Diff-Cat `[A, B, \|A-B\|]` | weighted BCE (w=10) + Dice | 0.515 | 0.831 | 0.466 | 0.636 |
| Diff-Cat U-Net (thr 0.75, chosen on validation) | same | same | 0.613 | 0.749 | 0.509 | 0.674 |
| Siamese baseline (thr 0.5) | channel concat | BCE + soft Dice | 0.435 | 0.821 | 0.397 | 0.569 |
| Ensemble (thr 0.5) | 0.45 x concat + 0.55 x diff-cat | | 0.522 | 0.828 | 0.471 | 0.640 |

The Diff-Cat row was measured on all 348 official test scenes (TP 12,360,974, FP 11,646,485, FN 2,506,438, TN 338,390,551). The Diff-Cat model was trained on 525 scenes and validated on 112 scenes; the test scenes were never used for training. The earlier baseline checkpoint was trained on a different split, so the baseline row comes from the all-in-one Colab notebook, which retrained it on the same split. Baseline, Ensemble and the 0.75 row were taken from an executed Colab run (Dec 1, 2026); Diff-Cat at 0.5 was reproduced there to within 2 pixels. Earlier numbers quoted for 128 scenes could not be reproduced and were removed.

Change pixels are only about 4% of the data (4.1% on the test split), so a model that predicts "nothing changed"
everywhere still scores high accuracy. That is why the project reports IoU and F1
on the change class, and why the loss carries a positive weight on the change class.

---

## Repository layout

```
NHA-5-130/
├── app.py                        # Web studio backend (ThreadingHTTPServer + REST API)
├── predict.py                    # CLI inference on any image pair
├── train.py                      # Training loop (AdamW, AMP, early stopping, LR schedule)
├── evaluate.py                   # Test-split evaluation, threshold sweep, figures
├── diagnose.py                   # Per-scene diagnostics of a trained checkpoint
├── explore_data.py               # Dataset EDA: split sizes, change-ratio statistics
├── smoke_test.py                 # Self-check of dataset, model, loss and metrics (synthetic data)
├── run_production.bat            # One-click Windows launcher for the web studio
├── .github/workflows/ci.yml      # CI: runs smoke_test.py on every push
├── requirements.txt
├── Dockerfile / docker-compose.yml
├── Graduation_Project_Final_Defense.pptx   # 16-slide defense deck
├── LICENSE
├── src/
│   ├── config.py                 # Every hyper-parameter and path in one place
│   ├── checkpoints.py            # Finds and loads weights (models/ first, then best run)
│   ├── data_discovery.py         # KaggleHub download, role-folder detection, splits, mask loading
│   ├── dataset.py                # Training dataset (synchronized augmentation) + tiled eval dataset
│   ├── model.py                  # SiameseUNet with concat / diff / diff_cat fusion
│   ├── losses.py                 # BCEWithLogits (optional pos_weight) + soft Dice
│   └── metrics.py                # Confusion meter: IoU, F1, precision, recall, kappa, mIoU
├── static/
│   ├── index.html                # Studio UI (swipe comparison, error maps, geospatial stats)
│   ├── style.css
│   ├── app.js
│   └── presentation.html         # Slide deck in the browser (← → to navigate, F for fullscreen)
├── notebooks/
│   ├── 00_setup.ipynb
│   ├── 01_data_exploration.ipynb
│   ├── 02_training.ipynb
│   ├── 03_evaluation.ipynb
│   └── 04_colab_full_run.ipynb   # All-in-one Colab run that produced the results table
├── demo_samples/                 # 8 bundled scenes (A.png, B.png, label.png) for an offline demo
├── documentation/                # Six DEPI milestone reports (.docx), Arabic defense script, figures/
└── models/                       # Production weights live here (see models/README.md)
```

---

## Quick start

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 2. PyTorch first (CUDA build for your GPU, or the CPU build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**Trained weights.** `models/best_concat_model.pt` and `models/best_diffcat_model.pt`
are not in the repository (each is over GitHub's 25 MB limit). Copy them into
`models/`, or retrain them with the two commands further down. See
[`models/README.md`](models/README.md). Without weights the studio still opens, but
prediction returns a clear error.

```bash
# 3. Run the web studio
python app.py                     # then open http://localhost:5000
run_production.bat                # or: one click on Windows
docker compose up --build         # or: container with GPU

# 4. CLI inference on any pair of images
python predict.py --before demo_samples/scene_01_train_638/A.png \
                  --after  demo_samples/scene_01_train_638/B.png \
                  --output change_mask.png --overlay change_overlay.png
```

---

## Training and evaluation

```bash
python train.py --fusion concat    --epochs 60     # baseline
python train.py --fusion diff_cat  --epochs 60     # Diff-Cat

python evaluate.py --run-dir outputs/run_<timestamp>   # single model on the test split
python evaluate.py --ensemble                          # 0.45 concat + 0.55 diff-cat
python diagnose.py                                     # per-scene diagnostics
python smoke_test.py                                   # fast self-check, no dataset needed
```

The dataset downloads automatically through KaggleHub
(`mdrifaturrahman33/levir-cd-change-detection`) on the first run. Splits are the
official train/val/test folders, used as-is, so no image can appear in two splits.

Every run writes to `outputs/run_<timestamp>/`: `best_model.pt`, `last_model.pt`,
`config.json`, `history.csv`, `curves.png` and a log file.

---

## Documentation

| File | Contents |
|---|---|
| `documentation/01_Project_Planning_and_Management.docx` | Scope, objectives, deliverables schedule, WBS, risk register, governance |
| `documentation/02_Literature_Review.docx` | Problem domain, mathematical formulation, related work, imbalance strategies |
| `documentation/03_Requirements_Gathering.docx` | Stakeholders, functional / non-functional requirements, use cases, acceptance criteria |
| `documentation/04_System_Analysis_and_Design.docx` | System and data architecture, split design, network and loss design, web architecture |
| `documentation/05_Implementation_Source_Code_and_Execution.docx` | Environment, repository layout, execution workflow, training runs, results |
| `documentation/06_Final_Presentation_Testing_and_Reports.docx` | Test plan, verification levels, threshold sensitivity, error analysis |
| `Graduation_Project_Final_Defense.pptx` | 16-slide defense deck with timing and Arabic speaker notes on every slide |

The web studio serves all of these from its Documentation tab, and
`static/presentation.html` runs the deck in the browser.

---

## Notes and limitations

* Change pixels are about 4% of the dataset, so precision/recall on the change class
  matter more than overall pixel accuracy.
* The bundled `demo_samples/` are eight LEVIR-CD+ scenes, included so the studio can
  be demonstrated offline without downloading the dataset.
* The CLI default threshold is 0.50; the web studio starts at 0.75, the value chosen on the validation split. `evaluate.py --threshold auto` sweeps the validation
  split and reports the best operating point.
* The 0.5 m GSD ground-area conversion (0.25 m² per pixel) is specific to LEVIR-CD+.
  For imagery with a different GSD, change `est_ground_area_m2` in `app.py`.
* Training needs a GPU to be practical; inference runs on CPU for a single scene.

---

## النسخة العربية — ملخص سريع

نظام متكامل لرصد التغير العمراني من صور الأقمار الصناعية والطائرات: شبكة **Siamese U-Net**
مدرَّبة على **LEVIR-CD+**، تستقبل صورتين لنفس المنطقة (قبل / بعد) وتُخرج خريطة بكسلية
للمباني الجديدة والتوسعات والإزالة، ثم تحوّلها لواجهة ويب إلى أرقام فعلية (متر مربع، هكتار،
عدد المباني، كثافة التغير).

**الفريق:** أحمد رفعت (مهندس خط الأنابيب والاستدلال والخادم)، أحمد رضا (المعمارية ودالة الفقد)،
رائد يوسف (البيانات والـ Augmentation)، أحمد قطب (التقييم وضمان الجودة).

**التشغيل:**

1. `pip install torch torchvision` ثم `pip install -r requirements.txt`
2. ضع ملفات الأوزان في مجلد `models/` أو درّبها: `python train.py --fusion diff_cat`
3. `python app.py` وافتح `http://localhost:5000`
4. أو من الطرفية: `python predict.py --before A.png --after B.png --output mask.png`

**النتائج:** موديل Diff-Cat حقق IoU = 0.466 و F1 = 0.636 على 348 مشهد اختبار رسمي (العتبة 0.5)، وIoU = 0.509 و F1 = 0.674 بالعتبة 0.75 المختارة على التحقق.

**التوثيق:** ستة تقارير مراحل في مجلد `documentation/`، وعرض المناقشة في
`Graduation_Project_Final_Defense.pptx` مع سكربت الإلقاء بالعربي في ملاحظات كل شريحة.

---

## Development and AI assistance

An AI assistant was used during the final preparation of this repository: a code review and
cleanup pass, bug fixes (checkpoint discovery, path handling in the web server, documentation
links), rewriting the README and milestone reports so every reported number matches the measured
results, and preparing the defense deck and Arabic speaker script. The reported metrics are not
AI estimates: they come from running the code in this repository on the official LEVIR-CD+ test
split (see `notebooks/04_colab_full_run.ipynb`). The project idea, model design decisions,
training runs and the final review remain the team's responsibility.

---

## Citation

```bibtex
@misc{depi_aerial_change_detection_2026,
  author = {Abd-Elmotelb, Ahmed Refaat and Mohamed, Ahmed Reda and Mahfouz, Raeed Youssef and Qotb, Ahmed Mohamed},
  title = {Bi-Temporal Siamese Deep Learning for High-Resolution Aerial Image Change Detection on LEVIR-CD+},
  year = {2026},
  howpublished = {\url{https://github.com/nhahub/NHA-5-130}}
}
```

Licensed under the MIT License — see [LICENSE](LICENSE).
