<h1 align="center">KPlaceNet</h1>

<p align="center">Visual geolocation at two scales: the world, and Kerala.</p>

<p align="center">
  <a href="https://github.com/Asterisk-Hunter/KPlaceNet/releases/tag/weights-v1"><strong>Model weights</strong></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/implementation_plan.md">Research plan</a> ·
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <a href="./.github/readme/hero.webp">
    <img src="./.github/readme/hero.webp" width="100%" alt="KPlaceNet demo predicting a Kerala location from a backwater photograph, with a regional cell map and raw model score" />
  </a>
</p>

KPlaceNet predicts where a photograph was taken using only its visual content. It learns a coarse 300-cell geographic classification with a ResNet-50 backbone, then studies a region-specialized model for Kerala. The repository covers the full research path from baseline and data-efficiency experiments to calibrated uncertainty, adaptive cells, and an interactive demo.

## What you get

- **Global visual geolocation.** The L2 winner is a ResNet-50 initialized from ImageNet and fine-tuned at `layer4` + head on 100% of the training subset, with 300 quad-tree cells.
- **Calibrated uncertainty.** L3 adds temperature scaling, split-conformal prediction sets, and confidence-based abstention on top of the global model. The demo uses an abstention threshold of 0.5.
- **Kerala Pinpoint mode.** L5 warm-starts the global backbone and fine-tunes it on a Kerala slice with 300 equal-area k-means cells drawn from training coordinates only.
- **A two-mode demo.** Upload a street scene, choose **World** or **Kerala**, and inspect the predicted cell on a map, raw/calibrated confidence details, and cell bounds.
- **A GeoGuessr-style game.** `demo/geoguessr.py` pits you against the model on the OSV-5M test set using distance error and GeoGuessr-style points.
- **Released weights.** Checkpoints and cell metadata are attached to the [`weights-v1` release](https://github.com/Asterisk-Hunter/KPlaceNet/releases/tag/weights-v1); large datasets and checkpoints stay out of Git.

## Results

### Kerala Pinpoint mode (L5)

Warm-started from the L2 global model and fine-tuned for 10 epochs on 300 train-only Kerala cells. Values compare the global model before fine-tuning with the Kerala specialist after.

| Split | Median error | @1 km | @25 km | @200 km |
| --- | ---: | ---: | ---: | ---: |
| Validation (1,000) — before | 6,253 km | 0.0% | 0.0% | 14.7% |
| Validation (1,000) — after | **7.0 km** | 8.4% | **64.6%** | 92.9% |
| Official test (357) — before | 6,330 km | 0.0% | 0.0% | 7.6% |
| Official test (357) — after | **42.1 km** | 0.6% | **41.2%** | **80.1%** |

The best predictions cluster around Kochi and Kottayam; the far south around Thiruvananthapuram is weakest. The random validation holdout is optimistic because street-level images can share streets; **42.1 km median on the official 357-image test split is the honest headline number**.

### Adaptive cells (L4)

Three cell-building methods at K=300 using the L2 winner backbone:

| Method | @1 km | @25 km | @200 km | Mean distance | Gini |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quad_tree` | 0.00% | 0.27% | 3.33% | 6,025 km | 0.370 |
| `kmeans` | 0.00% | 0.17% | **4.07%** | 6,058 km | **0.324** |
| `dbscan` | 0.00% | 0.07% | 3.47% | 6,084 km | 0.559 |

`kmeans` is the recommended default: it has the highest within-200 km rate and the most balanced cells. All three methods remain coarse global predictors; the gain comes from specializing for a region.

### Other findings

- **L2 data efficiency:** checkpoints and metrics for 12 fraction × initialization × regime combinations are in `checkpoints/l2_*`; the selected winner is `l2_imagenet_1.0_layer4`.
- **L3 uncertainty:** calibration uses the first 1,000 rows of the OSV test subset and evaluates on the remaining 2,000, so calibration examples never contribute to reported metrics.
- **Full write-ups:** [L1 baseline](docs/results/l1_baseline.md), [L2 data efficiency](docs/results/l2_data_efficiency.md), [L3 uncertainty](docs/results/l3_uncertainty.md), [L4 adaptive cells](docs/results/l4_adaptive_cells.md), and [L5 Kerala Pinpoint](docs/results/l5_kerala_pinpoint.md).

## How it works

1. **Cells.** Coordinates are partitioned into 300 geographic cells — quad-tree boxes for the global model, equal-area k-means clusters for Kerala. A prediction is a cell centroid, so every estimate is regional, not a pinpoint.
2. **Backbone.** A ResNet-50 encodes each 224 px image. Global training fine-tunes `layer4` and the classification head; L5 warm-starts those weights and trains a new 300-way Kerala head.
3. **Uncertainty.** Global mode applies temperature scaling and conformal prediction to produce confidence details and an `ACCEPT` / `ABSTAIN` verdict. Kerala mode uses raw softmax scores; no calibration or abstention threshold was fitted for that checkpoint.
4. **Evaluation.** Accuracy is measured as haversine error (`@1 km`, `@25 km`, `@200 km`) on held-out splits. Uploaded photos have no ground truth, so the demo reports a cell estimate and raw/calibrated confidence only.

Data is the [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m) street-imagery dataset (CC-BY-SA-4.0). The Kerala slice has 15,939 training, 1,000 seeded validation, and 357 official test images. Evaluation also references IM2GPS3k as an eval-only set. No images or checkpoints are committed.

## Quick start

Requires Python 3.10+ (tested with PyTorch 2.x on an RTX 4050). The demo uses Gradio and Plotly.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install gradio plotly
python scripts/download_weights.py
python demo/app.py
```

Open the local Gradio URL printed in the terminal. Choose **Kerala · regional model** or **World · global model**, upload a photograph, and select **Locate photo →**. Built-in examples require the corresponding dataset images under `data/`; without them, upload any image.

### GeoGuessr game

```powershell
python demo/geoguessr.py
```

The game uses the 3,000-image OSV test set when present. A mystery photograph appears, you place a guess on the map, lock it, and reveal ground truth, the model's prediction, distances, and GeoGuessr-style points. A headless probe is available without launching the UI:

```powershell
python -c "from demo.geoguessr import selftest; selftest()"
```

## Experiments

Place datasets through [scripts/download_subset.py](scripts/download_subset.py) (`flickr_geo_tiny`, `osv5m` train/test) and [scripts/extract_kerala_osv5m.py](scripts/extract_kerala_osv5m.py). The downloader is safe-by-default: inspect its plan first, then rerun with `--yes`; it never fetches the full ~259 GB repository.

```powershell
# L2: data-efficiency matrix (plan-only by default; add --run to execute)
python scripts/run_l2_experiments.py --plan-only
python scripts/run_l2_experiments.py --run --epochs 10

# L3: temperature scaling + conformal + abstention (plan-only by default)
python scripts/run_l3_uncertainty.py
python scripts/run_l3_uncertainty.py --run

# L4: adaptive cell construction (plan-only by default)
python scripts/run_l4_experiments.py
python scripts/run_l4_experiments.py --run

# L5: Kerala Pinpoint training and evaluation
python scripts/run_l5_kerala.py --phase all
```

Key implementation files are `src/dataset.py`, `src/cells.py`, `src/model.py`, `src/train.py`, `src/eval.py`, and `src/uncertainty.py`. Single-run smoke commands and phase details are in the [implementation walkthrough](docs/implementation_walkthrough.md).

## Documentation

- [Project overview](docs/PROJECT.md)
- [Implementation plan](docs/implementation_plan.md) and [walkthrough](docs/implementation_walkthrough.md)
- [Research gaps](docs/Research_Gaps.md) and [literature review](docs/literature_review.md)
- [Data notes](data/README.md)

## Credits

Street imagery comes from OSV-5M (CC-BY-SA-4.0). The demo hero image uses “Kumarkom.jpg” by Jigyasu Baranwal, CC BY-SA 4.0, via Wikimedia Commons. No license file is included in this repository.
