# Robustness Analysis of Standard CNN and Predictive Coding CNN Models for Image Classification under Gaussian and Salt-and-Pepper Noise

| Part | Section | What it covers |
|---|---|---|
| [**Start**](#start) | [Overview](#overview) | Problem, research question, hypothesis, aim, objectives and scope (from the proposal), main results |
| | [Installation](#installation) | Clone, install, train, evaluate, make the figures |
| | [Project structure](#project-structure) | Where everything is |
| | [Data](#data) | Tiny ImageNet; validation images = test set; data analysis (EDA) |
| [**What the thesis uses**](#what-the-thesis-uses) | [StandardCNN](#standardcnn) | The baseline CNN |
| | [PCCNN](#pccnn) | The predictive-coding CNN |
| | [Experiments Chosen](#experiments-chosen) | Runs, seeds, settings, augmentation pipeline |
| | [Evaluation](#evaluation) | Notebooks, noise, metrics, statistical tests, compute cost |
| [**Results**](#results) | [Training](#training) | Training, validation and clean-training accuracy and loss per epoch (mean and every seed), overfitting gap |
| | [Clean results](#clean-results) | Accuracy, loss, precision, recall, F1, confusion matrices |
| | [Robustness under noise](#robustness-under-noise) | Accuracy, accuracy drop, RRR, loss increase, ECE |
| | [Statistical tests](#statistical-tests) | PCCNN vs StandardCNN: t-test, McNemar, Wilcoxon, bootstrap |
| | [Corruption error](#corruption-error-ce-and-mce) | CE and mCE |
| | [Cycles under noise](#cycles-under-noise) | PCCNN after every cycle: robustness gain, prediction error, learned rates, knockouts |
| | [Compute cost](#compute-cost) | Parameters, FLOPs, time, GPU memory, training time |
| | [Conclusion](#conclusion) | Answer to the research question, the three parts of the hypothesis, limitations, future work |
| [**How the choices were made**](#how-the-choices-were-made) | [StandardCNN Selection](#standardcnn-selection) | Architecture and training settings |
| | [Model Size and Computation Cost](#model-size-and-computation-cost) | Why 2.7M and not 8M parameters or a higher-parameter model |
| | [Augmentation Selection](#augmentation-selection) | Why ResizeMix on 50% of images |

## Start

### Overview

**Problem.** Image classifiers are usually tested on clean images, but real images are often noisy (poor light, low-quality cameras, compression, sensor noise). Noise and other corruptions can make a network wrong, so clean accuracy alone does not show how reliable a model is. A Predictive-Coding CNN (PC-CNN) corrects its features with top-down predictions and bottom-up prediction errors over several steps (iterative inference), which may help with noisy images. But there is little direct comparison of a Standard CNN and a PC-CNN with the same structure, both trained without noise and tested under controlled noise.

**Research question** (from the proposal). How do Standard CNN and Predictive Coding CNN models differ in image classification robustness when Tiny ImageNet validation images are affected by controlled Gaussian noise and Salt-and-Pepper noise during testing?

**Hypothesis** (from the proposal). Gaussian noise and Salt-and-Pepper noise will reduce the image classification results of CNN-based models. Predictive Coding CNN may show different robustness behavior compared to Standard CNN under these noise conditions because it uses prediction error correction and iterative inference.

It is tested in three parts:
1. **Noise:** noise lowers the results of both models.
2. **A difference:** the PC-CNN behaves differently from the Standard CNN under noise.
3. **The reason:** the difference comes from the PC-CNN's prediction-error correction and iterative inference (its 7 cycles).

**Why the hypothesis has no direction** (it does not say which model is more robust): earlier work points both ways. Predictive-coding feedback added to feedforward CNNs made them more robust to noise and other corruptions (Choksi et al., 2021; Alamia et al., 2021), but in Predify the mean corruption error over all corruptions did not improve with its default settings, and most changes to a network's architecture improve corruption robustness mainly through clean accuracy (Hendrycks & Dietterich, 2019). A CNN and a PC-CNN with the same layers, both trained from scratch for classification only, had not been compared, so the direction was left open.

**Aim** (from the proposal). The main aim of this project is to analyze the robustness of Standard CNN and Predictive Coding CNN models for image classification on the Tiny ImageNet dataset under Gaussian noise and Salt-and-Pepper noise.

**Objectives** (from the proposal) **and what we did:**

| # | Objective (from the proposal) | What we did |
|---|---|---|
| 1 | To develop Standard CNN and Predictive Coding CNN models for image classification using the Tiny ImageNet dataset. | Two models with the same layers (2.7M parameters): **StandardCNN** (one feedforward pass) and **PCCNN** (the same CNN + 7 cycles of top-down predictions and bottom-up prediction errors). See [StandardCNN](#standardcnn), [PCCNN](#pccnn). |
| 2 | To train both models using clean Tiny ImageNet training images. | Both trained on the 100,000 training images (200 classes) without noise (with augmentation), with the same settings and 3 seeds each (42, 21, 84). See [Experiments Chosen](#experiments-chosen). |
| 3 | To obtain clean baseline results for both models using clean validation images. | Accuracy, loss, precision, recall, F1 and confusion matrices on the 10,000 validation images. See [Clean results](#clean-results). |
| 4 | To generate noisy validation images at predefined Gaussian noise and Salt-and-Pepper noise levels. | Gaussian and salt-and-pepper noise at 0.05, 0.1, 0.2, 0.3 and 0.5, at test only, with the same noisy images for both models. See [Evaluation](#evaluation). |
| 5 | To analyze the robustness of both models using clean baseline metrics and robustness metrics. | Accuracy drop, loss increase, RRR, degradation across the noise levels and clean vs noisy differences. See [Robustness under noise](#robustness-under-noise). |
| Added | After the proposal (the supervisor's advice and the hypothesis) | Corruption error (CE, mCE), calibration (ECE), statistical tests over images, classes and seeds, compute cost, and the test of the reason: PCCNN after every cycle under noise. See [Statistical tests](#statistical-tests), [Corruption error](#corruption-error-ce-and-mce), [Cycles under noise](#cycles-under-noise), [Compute cost](#compute-cost). |

**Scope** (from the proposal). This project is limited to image classification using the Tiny ImageNet dataset. It focuses on analyzing the robustness of Standard CNN and Predictive Coding CNN models under Gaussian noise and Salt-and-Pepper noise. This project will not cover image reconstruction, object detection, image segmentation, or image generation.

PCCNN uses predictive coding in inference, following Rao and Ballard (1999) and Wen et al. (2018). Like the Standard CNN, it is trained with backpropagation, applied through its cycles (Wen et al., 2018), so the two models differ only in inference (as planned in the proposal).

**Main results** (details in [Results](#results)):
- **Clean images:** both models are equally accurate: StandardCNN 63.92 ± 0.29%, PCCNN 63.57 ± 0.12%. The difference is not significant.
- **Noise lowers both models strongly.** Gaussian std 0.1: about 36% correct; salt-and-pepper 0.1: about 19%. From 0.3 on, both models are close to chance (0.5%).
- **PCCNN vs StandardCNN:** PCCNN is about 1 point better under Gaussian noise (std 0.1 and 0.2) and 1.3–1.8 points worse under salt-and-pepper noise (0.05 and 0.1). The image-level tests (bootstrap, Wilcoxon, McNemar) find these differences; the paired t-test over the 3 seeds finds none. Over all levels the corruption error is the same (mCE 1.001).
- **The reason is the cycles:** inside the PCCNN, the 7 cycles raise robustness (RRR) under moderate noise, more under Gaussian noise (+0.17 to +0.20 at std 0.05–0.1) than under salt-and-pepper noise (+0.04 to +0.06 at 0.05–0.1). This lifts PCCNN above StandardCNN under Gaussian noise, but not under salt-and-pepper noise. Switching parts of the cycles off shows that the whole effect comes from the bottom-up correction of the top layer.
- **Cost:** PCCNN needs 15× the FLOPs and 23× the time of StandardCNN per test image, and 21× the training time.

| Used for | Paper |
|---|---|
| Why the hypothesis has no direction | Choksi et al. (2021), *Predify: Augmenting deep neural networks with brain-inspired predictive coding dynamics*, NeurIPS — https://arxiv.org/abs/2106.02749 |
| | Alamia et al. (2021), *On the role of feedback in visual processing: a predictive coding perspective* — https://arxiv.org/abs/2106.04225 |
| | Hendrycks & Dietterich (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* — https://arxiv.org/abs/1903.12261 |

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Installation

**Needs:** Python 3.10, Git and Git LFS (for the checkpoints). A GPU is optional: the code uses CUDA if available, else Apple MPS, else the CPU.

**1. Clone the repository** (the Tiny ImageNet data is included; the checkpoints come through Git LFS):

```commandline
git lfs install
git clone https://github.com/sumanpdneupane/cnn_vs_pc_cnn.git
cd cnn_vs_pc_cnn
git lfs pull
```

**2. Create a virtual environment and install the packages:**

```commandline
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Start Jupyter from the repository root.** The notebooks import `src.…`, so the root must be on the Python path:

```commandline
PYTHONPATH="$PWD" jupyter lab      # Windows PowerShell: $env:PYTHONPATH = (Get-Location); jupyter lab
```

**4. Train (optional, the checkpoints are included).** Open a notebook in `experiments_in_seeds/` (see the runs table in Experiments Chosen) and run all cells. Checkpoints and `metrics.csv` are written to `checkpoints/<model>/<run>/`. To continue a stopped run, set `RESUME = True` in the first code cell. Training time per run: see [Compute cost](#compute-cost).

**5. Evaluate.** Run the notebooks in `noise_evaluation/` in order, 01 to 05 (what each one does: see [Evaluation](#evaluation)). Run 05 only when nothing else is training.

**6. Make the figures.** Run `02_final_figures.ipynb` (repository root). It saves every figure of this README in `figures/` from the saved results (no model is run).

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Project structure

```
cnn_vs_pc_cnn/
├── 00_mac_worker_test.ipynb      Data-loader test: fastest number of workers
├── 01_eda.ipynb                  Data analysis of Tiny ImageNet (see Data)
├── 02_final_figures.ipynb        Saves every figure in figures/
├── data/tiny_imagenet/           Tiny ImageNet-200 (validation images sorted into one folder per class)
├── src/
│   ├── dataset/                  Tiny ImageNet dataset, ResizeMix, Gaussian and salt-and-pepper noise
│   ├── model/                    cnn.py (StandardCNN), pc_cnn.py (PCCNN)
│   └── utils/                    Training, checkpoints, metrics.csv, evaluation, statistics, compute cost, figures
├── experiments_in_seeds/         Training notebooks: cnn/ and pc_cnn/, seeds 42, 21, 84
├── checkpoints/                  cnn/ and pc_cnn/: best_model.pth, latest_checkpoint.pth, metrics.csv per seed
├── noise_evaluation/             01–05: noise evaluation of each model, PCCNN cycles under noise, comparison and
│                                 statistics, compute cost
├── results/                      CSV results of noise_evaluation/: cnn/, pc_cnn/ (cycles/ = notebook 03), comparison/,
│                                 compute_cost/
├── figures/                      PNG figures from 02_final_figures.ipynb (01_eda/ = figures of 01_eda.ipynb)
├── archive/                      Model and augmentation selection runs, 10-class tests and other development runs
├── assets/                       Images of this README
└── requirements.txt              Package versions used for all runs
```

| Code | What it does |
|---|---|
| `src/dataset/tiny_imagenet_dataset.py` | Tiny ImageNet dataset and class names |
| `src/dataset/resizemix.py` | ResizeMix augmentation (training) |
| `src/dataset/noise.py` | `GaussianNoise` and `SaltPepperNoise` (test only) |
| `src/model/cnn.py`, `src/model/pc_cnn.py` | StandardCNN and PCCNN |
| `src/utils/train_model.py`, `checkpoint.py`, `metrics_csv.py` | Training loop, checkpoints (resume), `metrics.csv` |
| `src/utils/evaluation.py` | Noisy images (fixed seeds), predictions, clean and robustness metrics, confusion matrices, plots |
| `src/utils/cycle_analysis.py` | PCCNN after every cycle under noise: accuracy, RRR, prediction error, learned rates, knockouts |
| `src/utils/comparison.py` | Model comparison, CE and mCE, paired t-test, McNemar, Wilcoxon, bootstrap, Holm correction |
| `src/utils/compute_cost.py` | FLOPs, inference and training time, GPU memory, hours per run |
| `src/utils/figures.py` | Figures of `02_final_figures.ipynb` |

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Data

- **Tiny ImageNet** (200 classes, 64×64, 500 train + 50 val images per class), in `data/tiny_imagenet/tiny-imagenet-200` (val images sorted into one folder per class).
- **Validation = test set.** The test labels of Tiny ImageNet are not public (the proposal's dataset table lists the 10,000 test images, but without labels they cannot be scored), so the 10,000 validation images are the test set, as the proposal's testing plan already used them. The model, its training settings, the augmentation and the evaluated checkpoint were also chosen on them (the same for both models). Evaluation uses the best checkpoint (`best_model.pth`, highest validation accuracy).
- Normalisation: mean/std of the Tiny ImageNet training set (values in Settings, under Experiments Chosen). Validation images: no augmentation. Training augmentation: see the Augmentation pipeline in Experiments Chosen below.
- Code: `src/dataset/`.

| Used for | Paper |
|---|---|
| Dataset | Le & Yang (2015), *Tiny ImageNet Visual Recognition Challenge* — https://cs231n.stanford.edu/reports/2015/pdfs/yle_project.pdf |

#### Data analysis (EDA)

[01_eda.ipynb](01_eda.ipynb) (repository root). Its figures are saved in `figures/01_eda/` by `02_final_figures.ipynb`. Some figures use the 10-class subset (the first 10 classes in `wnids.txt`, used for the 10-class test runs).

| Section | Finding | Decision |
|---|---|---|
| 1. Splits and class balance | 500 train / 50 val images per class, perfectly balanced. Test labels are not public. | Plain accuracy is fair; the validation set is the test set. |
| 2. 10-class subset | The first 10 classes in `wnids.txt`; every larger subset contains them. | Used for the 10-class test runs. |
| 3. Sample images | Reel and plunger vary most (close-ups to small parts of a scene); the cat almost always fills the image. | – |
| 4. Image format | All 120,000 images open and are 64×64; about 1.8% are grayscale. | Every transform starts with `convert_to_rgb`. |
| 5. Normalisation | Training set: mean (R, G, B) = 0.4802, 0.4481, 0.3975; std = 0.2764, 0.2689, 0.2816. | Used in every run (`src/utils/utils.py`). |
| 6. Object size and position | Most objects are large and centred (67% fill at least 75% of the image), but volleyball and basketball are almost always small (median 12% and 19% of the image side). | Bounding boxes are only analysed, never used in training. |
| 7. Similar classes | Similar classes share the scene (volleyball / basketball) or the shape (reel / plunger / rocking chair). The 200 classes include 6 dog breeds, 3 cats, 10 vehicles and 3 balls. | Expect confusions between them (they appear, see [Clean results](#clean-results)). |
| 8. Duplicates and label conflicts | 39 groups of identical images (78 of 120,000); the 7 train–val pairs all have different labels. | All images kept: nothing leaks with the same label (54 conflicting labels = 0.05% label noise). |
| 9. MixUp and CutMix | Only 33% of MixUp draws mix the images by more than 10%; CutMix often hides small objects but keeps their label. | The final runs use ResizeMix (see [Augmentation Selection](#augmentation-selection)). |
| 10. Object vs background colour | Only lemon and basketball differ clearly in colour from their background. | – |

<img src="figures/01_eda/eda_06_object_size_and_position_bounding_boxes_1.png" width="750" alt="Object size and box centres">

*Object size (longer box side as % of the image) and box centres: most objects are large and centred.*

<img src="figures/01_eda/eda_07_similar_classes_1.png" width="600" alt="Volleyball vs basketball">

*Similar classes: volleyball and basketball share the scene.*

<details>
<summary>All other EDA figures</summary>

<img src="figures/01_eda/eda_03_sample_images_and_within_class_variety_1.png" width="600" alt="Sample images">

*8 random training images per class (10-class subset).*

<img src="figures/01_eda/eda_03_sample_images_and_within_class_variety_2.png" width="700" alt="Within-class variety 1">
<img src="figures/01_eda/eda_03_sample_images_and_within_class_variety_3.png" width="700" alt="Within-class variety 2">
<img src="figures/01_eda/eda_03_sample_images_and_within_class_variety_4.png" width="700" alt="Within-class variety 3">

*Within-class variety.*

<img src="figures/01_eda/eda_06_object_size_and_position_bounding_boxes_2.png" width="800" alt="Simple and complex images">

*Top: simple images (object at least 75% of the image). Bottom: complex images (object below 40%, box in red).*

<img src="figures/01_eda/eda_07_similar_classes_2.png" width="600" alt="Reel vs plunger">
<img src="figures/01_eda/eda_07_similar_classes_3.png" width="600" alt="Rocking chair vs plunger">

*Similar classes by shape: reel / plunger, rocking chair / plunger.*

<img src="figures/01_eda/eda_08_duplicates_and_label_conflicts_all_split_1.png" width="450" alt="Train and validation duplicates">

*Train ↔ validation duplicates: the same image with a different label.*

<img src="figures/01_eda/eda_10_object_colour_vs_background_colour_1.png" width="700" alt="Object vs background colour">

*Mean colour inside the object box vs outside it (10-class subset).*

The MixUp and CutMix figure (section 9) is in [Augmentation Selection](#augmentation-selection).

</details>

<img src="assets/divider.svg" width="100%" height="2" alt="">

## What the thesis uses

### StandardCNN

`src/model/cnn.py`. The baseline, trained with backprop.

Each conv: 3×3, no bias → BatchNorm → LeakyReLU (0.05). Input 3×64×64.

| Block | Layer | Output shape | Receptive field | Parameters |
|---|---|---|---|---|
| level1 | conv1 | 32×64×64 | 3 | 928 |
| | conv2 + max-pool | 64×32×32 | 6 | 18,560 |
| level2 | conv3 | 64×32×32 | 10 | 36,992 |
| | conv4 + max-pool | 128×16×16 | 16 | 73,984 |
| level3 | conv5 | 128×16×16 | 24 | 147,712 |
| | conv6 + max-pool + Dropout2d 0.15 | 256×8×8 | 36 | 295,424 |
| level4 | conv7 | 256×8×8 | 52 | 590,336 |
| | conv8 (dilation 2) + Dropout2d 0.25 | 512×8×8 | 84 | 1,180,672 |
| head | global average pooling | 512 | whole image | 0 |
| | dense 512 (BN, LeakyReLU, dropout 0.35) | 512 | | 263,168 |
| | classifier | 200 | | 102,600 |
| | **Total** | | | **2,710,376** |

Parameters include the BatchNorm γ, β. Receptive field in input pixels.

- Training: SGD (Nesterov, momentum 0.9, lr 0.05, weight decay 1e-4), cosine schedule per step down to 1e-5, label smoothing 0.1, gradient clipping (norm 1.0 per parameter tensor), batch 64, 100 epochs. The same for every model (`src/utils/train_model.py`). How the model and these settings were chosen: StandardCNN Selection below.

| Used for | Paper |
|---|---|
| 3×3 conv blocks (VGG style) | Simonyan & Zisserman (2015) — https://arxiv.org/abs/1409.1556 |
| BatchNorm | Ioffe & Szegedy (2015) — https://arxiv.org/abs/1502.03167 |
| LeakyReLU | Maas et al. (2013), *Rectifier Nonlinearities Improve Neural Network Acoustic Models* — https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf |
| He (Kaiming) init | He et al. (2015) — https://arxiv.org/abs/1502.01852 |
| Dilated conv | Yu & Koltun (2016) — https://arxiv.org/abs/1511.07122 |
| Dropout / Dropout2d | Srivastava et al. (2014) — https://jmlr.org/papers/v15/srivastava14a.html; Tompson et al. (2015) — https://arxiv.org/abs/1411.4280 |
| Global average pooling | Lin et al. (2014), *Network in Network* — https://arxiv.org/abs/1312.4400 |
| Label smoothing | Szegedy et al. (2016) — https://arxiv.org/abs/1512.00567 |

<img src="assets/divider.svg" width="100%" height="2" alt="">

### PCCNN

`src/model/pc_cnn.py` (class `PCCNN`). The Standard CNN (same layers, start weights, dropout and training) plus predictive coding at every conv layer.

- Cycle 0 = one feedforward pass (= the Standard CNN). Then **7 cycles**, in training and at test:
  1. **Top-down:** each layer predicts the layer below, p = Wᵀr, and the layer moves toward the prediction.
  2. **Bottom-up:** the prediction error e = r − p goes up through W and corrects the layer above.
- **Per conv, not per block, tied weights:** each of the 8 convs has its own top-down prediction, the transposed conv with that conv's own weight (`conv_transpose2d`).
- **Max-pool (after conv2, 4, 6):** the winners of cycle 0 (largest value per 2×2 window) are used in all 7 cycles: top-down unpools to them, bottom-up takes the error only at them. So W (conv + pool) and Wᵀ (unpool + transposed conv) are exact transposes.

| Block | Conv | Bottom-up (conv) | Top-down (transposed conv, same weight) | Extra: rate a | Extra: rate b |
|---|---|---|---|---|---|
| level1 | conv1 | image → r1 (32×64×64) | r1 → image | 32 | 32 |
| | conv2 + pool | r1 → r2 (64×32×32) | r2 → unpool → r1 | 64 | 64 |
| level2 | conv3 | r2 → r3 (64×32×32) | r3 → r2 | 64 | 64 |
| | conv4 + pool | r3 → r4 (128×16×16) | r4 → unpool → r3 | 128 | 128 |
| level3 | conv5 | r4 → r5 (128×16×16) | r5 → r4 | 128 | 128 |
| | conv6 + pool | r5 → r6 (256×8×8) | r6 → unpool → r5 | 256 | 256 |
| level4 | conv7 | r6 → r7 (256×8×8) | r7 → r6 | 256 | 256 |
| | conv8 (dilation 2) | r7 → r8 (512×8×8) | r8 → r7 | 512 | – (top layer) |
| | | | | **1,440** | **928** |

**Extra compared with the Standard CNN**
- **Parameters:** only the rates, 2,368 (a = bottom-up step per channel of r1..r8, b = top-down step per channel of r1..r7). Total 2,712,744.
- **Not learned (buffers):** λ per layer (top eigenvalue of WᵀW with the BatchNorm scale included, sets the step a/λ) and its 8 power-iteration vectors.
- **Training:** the same loss, optimizer and schedule; backprop runs through all cycles. Hidden dropout uses one mask for all cycles.
- **Local or global:** inference is local (in each cycle a layer is corrected only by its neighbours: the prediction from the layer above and the error from the layer below); learning is global (backprop sends the loss gradient through all layers and all 7 cycles).

**Compared with Wen et al. (2018)**

The same: the update rules (top-down: Wen Eq. 11, bottom-up: Eq. 10), tied weights (Wᵀ = the transposed conv with the same weight), the rates a and b learned per channel, kept ≥ 0 by ReLU and started at a = 1.0 and b = 0.5, the cycles in training and at test, and training by backprop through all cycles with a classification loss only.

Different, so that PCCNN has exactly the layers and training of StandardCNN (a fair comparison):
- **BatchNorm** (Wen et al.: none). It runs only in cycle 0. In the cycles, W and Wᵀ use its scale γ/σ, but not its shift β or the mean. The top-down prediction p = Wᵀr is linear (as in Wen et al.), while the layer it predicts is the output after BatchNorm and LeakyReLU, so p can only approximate it.
- **Max-pool:** the top-down path unpools to the winners of cycle 0, so W and Wᵀ stay exact transposes (see above).
- **LeakyReLU (0.05)** instead of ReLU, **dilation 2** in conv8, a **dense layer** before the classifier and **dropout** (one mask for all cycles; Wen et al.: no dropout), all as in StandardCNN.
- **Step size a/λ:** λ is the largest eigenvalue of WᵀW (with the BatchNorm scale), so that the start value a = 1 is a stable step with BatchNorm.
- **Optimizer and schedule:** those of StandardCNN (SGD Nesterov, lr 0.05, cosine, 100 epochs, weight decay 1e-4 on all parameters, the rates too). Wen et al. (CIFAR): SGD, lr 0.01 divided by 10 at epochs 80, 140 and 200, 250 epochs, weight decay 5e-4; they do not say whether the rates got weight decay. With our schedule, weight decay shrank the rates of layers 1–6 to 2% of their start value (see [Cycles under noise](#cycles-under-noise)).

| Used for | Paper |
|---|---|
| Top-down predictions, bottom-up errors, tied weights | Rao & Ballard (1999), *Predictive coding in the visual cortex*, Nature Neuroscience — https://doi.org/10.1038/4580 |
| Cycle schedule, update rates, training through the cycles | Wen et al. (2018), *Deep Predictive Coding Network for Object Recognition*, ICML — https://arxiv.org/abs/1802.04762 |
| Same dropout mask in every cycle | Gal & Ghahramani (2016), *A Theoretically Grounded Application of Dropout in Recurrent Neural Networks* — https://arxiv.org/abs/1512.05287 |

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Experiments Chosen

- All 200 classes: the runs below (run 39 = the chosen augmentation, see Augmentation Selection). Each run folder has `best_model.pth`, `latest_checkpoint.pth` and `metrics.csv`.
- 10-class test runs: `archive/_03_experiments_10_classes/` (checkpoints in its `checkpoints/`).

| Model | Experiments (notebooks) | Checkpoints | Seeds |
|---|---|---|---|
| StandardCNN | `experiments_in_seeds/cnn/` | `checkpoints/cnn/39_resizemix50_seed<seed>/` | 42, 21, 84 |
| PCCNN | `experiments_in_seeds/pc_cnn/` | `checkpoints/pc_cnn/39_resizemix50_seed<seed>/` | 42, 21, 84 |

**Settings** (the same for every model; optimizer and learning rate: see StandardCNN above):

| Setting | Value | Why |
|---|---|---|
| Seeds | 42, 21, 84 | 3 seeds show how much a result changes by chance, and allow paired tests (see Evaluation). Fixed before training, not tuned. |
| What a seed sets | start weights, order of the training images, augmentation and dropout randomness | With the same seed, every model starts from the same weights and sees the same batches, so the models differ only in the model itself. |
| Images | all 500 train + 50 val per class, 200 classes (100,000 + 10,000) | The full dataset; the seed does not change which images are used. |
| Normalisation | mean (R, G, B) = 0.4802, 0.4481, 0.3975; std (R, G, B) = 0.2764, 0.2689, 0.2816 | Computed on the Tiny ImageNet training set (`src/utils/utils.py`). The same for training, validation and test, in every model. |
| Batch size | 64 | The same for all models. |
| Epochs | 100 | Long enough to converge; 150 epochs cost 1.5× the time for a small gain (see StandardCNN Selection below). |
| Data-loader workers | 4 | The fastest in our test (`00_mac_worker_test.ipynb`). |
| Clean-train check | epoch 1, then every 5 epochs | Accuracy on the training images without augmentation, to watch overfitting. Not every epoch because it costs time. |
| Checkpoints | `latest_checkpoint.pth` every epoch, `best_model.pth` at the best val accuracy | `latest` stores everything to resume exactly (weights, optimizer, schedule, random states). |

**Augmentation pipeline** (training only, the same for all models; run 39, how it was chosen: Augmentation Selection below). Code: `src/dataset/resizemix.py` and the "Dataset and transforms" cell of each notebook (`before_mix_tf`, `after_mix_tf`, `test_tf`).

| Step | Setting | Value |
|---|---|---|
| 1. Before mixing (`before_mix_tf`) | Crop and flip | RGB → RandomCrop 64, padding 4 (reflect) → horizontal flip, p = 0.5 |
| 2. Mixing (`ResizeMixDataset`) | ResizeMix on 50% of images (`RESIZEMIX_PROB = 0.50`) | Another random training image is shrunk to τ × 64 px, τ ~ U(0.1, 0.8) (`RESIZEMIX_SCALE`), and pasted at a random spot. The other 50% stay unmixed. |
| | Label | λ · own label + (1 − λ) · pasted label, λ = 1 − pasted area / image area (≈ 1 − τ²) |
| 3. After mixing (`after_mix_tf`) | RandAugment | 2 ops, magnitude 5, bilinear |
| 4. Normalise | Mean and std (R, G, B) | From Settings above |
| Loss | Mixed cross-entropy | λ · CE(own label) + (1 − λ) · CE(pasted label), label smoothing 0.1 |
| Validation, test, clean-train check (`test_tf`) | No augmentation | RGB → tensor → normalise (mean/std from Settings). |

<img src="figures/03_augmentation_examples.png" width="100%" alt="Training augmentation examples">

*Training augmentation as used in every run (sample check of the StandardCNN seed-42 notebook): original training images (top row) and three augmented versions of each (crop and flip, ResizeMix on 50% of images, RandAugment). The number above an image is the label share of the pasted image (1 − λ; 0.00 = not mixed).*

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Evaluation

How the trained models are tested. Notebooks in `noise_evaluation/`, run in order (01 and 02 save the per-image predictions that 03 and 04 use). Code: `src/utils/evaluation.py`, `cycle_analysis.py`, `comparison.py`, `compute_cost.py`.

| Notebook | What it does | Results in |
|---|---|---|
| [01_cnn_noise_evaluation.ipynb](noise_evaluation/01_cnn_noise_evaluation.ipynb) | StandardCNN, seeds 42, 21, 84: predictions on clean and noisy images, clean metrics, confusion matrices, robustness metrics | `results/cnn/` |
| [02_pc_cnn_noise_evaluation.ipynb](noise_evaluation/02_pc_cnn_noise_evaluation.ipynb) | PCCNN, seeds 42, 21, 84: the same (7 cycles at test, as in training) | `results/pc_cnn/` |
| [03_pc_cnn_cycles_under_noise.ipynb](noise_evaluation/03_pc_cnn_cycles_under_noise.ipynb) | PCCNN, seeds 42, 21, 84: accuracy and RRR after every cycle (one pass to 7 cycles) on clean and noisy images, prediction error per layer, learned rates, knockouts | `results/pc_cnn/cycles/` |
| [04_comparison_statistics.ipynb](noise_evaluation/04_comparison_statistics.ipynb) | The models side by side, CE and mCE, statistical tests | `results/comparison/` |
| [05_compute_cost.ipynb](noise_evaluation/05_compute_cost.ipynb) | Parameters, FLOPs, inference and training time, GPU memory, hours per run | `results/compute_cost/` |
| [02_final_figures.ipynb](02_final_figures.ipynb) (repository root) | Every figure of this README, as PNG | `figures/` |

**Checkpoint and images.** The best checkpoint (`best_model.pth`, highest validation accuracy) of every seed, on all 10,000 validation images (50 per class), batch 64 as in training. Check: the clean accuracy and loss match `metrics.csv` at the best epoch.

**Noise, at test only** (never in training). 11 conditions: clean, and two noise types at 0.05, 0.1, 0.2, 0.3 and 0.5:
- **Gaussian:** random noise with that standard deviation is added to every pixel value.
- **Salt-and-pepper:** that fraction of pixels is set to black (0) or white (1), half each, all 3 channels of the pixel.

The noise is added in pixel range [0, 1] (`src/dataset/noise.py`), clipped to [0, 1], then the image is normalised as in training. Every noisy image has its own fixed seed (from the noise type, level and image number), so all models are tested on exactly the same noisy images.

<img src="figures/02_noise_example_0.png" width="100%" alt="Noise example: Egyptian cat">

<details>
<summary>Two more noise examples (cannon, American alligator)</summary>

<img src="figures/02_noise_example_4000.png" width="100%" alt="Noise example: cannon">
<img src="figures/02_noise_example_8000.png" width="100%" alt="Noise example: American alligator">

</details>

**Metrics.** Each metric per seed, then mean ± SD over the seeds. "From" = where the metric comes from: the proposal's Table 3 (clean baseline metrics), its Table 4 (robustness metrics), or added later on the supervisor's advice.

| Metric | From | What it is |
|---|---|---|
| Accuracy | Proposal, Table 3 | % of images classified correctly |
| Loss | Proposal, Table 3 | Cross-entropy (without label smoothing) |
| Precision, recall, F1 | Proposal, Table 3 | Macro average over the 200 classes, in %. Recall = accuracy, because every class has 50 images. |
| Confusion matrix | Proposal, Table 3 | Clean images: the full 200 × 200 matrix per seed, and the most-confused classes summed over the seeds |
| Accuracy drop | Proposal, Table 4 | Clean − noisy accuracy, in percentage points (pp) |
| Loss increase | Proposal, Table 4 | Noisy − clean loss |
| Classification degradation under noise | Proposal, Table 4 | Every metric at every noise level, from 0.05 to 0.5 (the curves and tables in Robustness under noise) |
| Clean vs noisy result difference | Proposal, Table 4 | Clean and noisy results side by side for each model and noise type (accuracy drop, loss increase, RRR), and the difference between the two models |
| RRR (robustness retention rate) | Proposal, Table 4 | Noisy accuracy / clean accuracy (1 = nothing lost) |
| ECE (expected calibration error) | Added (supervisor) | Gap between confidence and accuracy, 15 confidence bins, in %. Lower = better calibrated. |
| CE, mCE (corruption error) | Added (supervisor) | Errors summed over the 5 levels of one noise type / the same for StandardCNN (mean of its seeds). mCE = mean of the two noise types. Relative CE and mCE use the error increase over clean instead. Below 1 = fewer errors than StandardCNN. |

**Statistical tests: PCCNN vs StandardCNN**, paired by seed (seed 42 with seed 42, and so on):

| Test | On what | What it asks |
|---|---|---|
| Paired t-test | The accuracy of the 3 seed pairs | Is the difference larger than the variation between training runs? Little power with 3 seeds. |
| McNemar's exact test | Each seed pair, on the same 10,000 images | Do the two models get different images right? |
| Wilcoxon signed-rank test | The 200 per-class accuracies (mean of the seeds) | Is one model better across the classes? |
| Bootstrap 95% confidence interval | The accuracy difference; the 10,000 images resampled 2,000 times | How large is the difference, and is 0 inside the interval? |

p-values are Holm-corrected over the 11 conditions; significant = corrected p < 0.05.

**PCCNN cycles under noise** (notebook 03), to test the reason in the hypothesis. Only the PCCNN, on the same 11 conditions and 3 seeds:
- **Accuracy and RRR after every cycle:** cycle 0 = one pass, then cycles 1 to 7. After cycle 7 the predictions are the same as in notebook 02 (checked: 100% of the images).
- **Robustness gain from the cycles** = RRR after 7 cycles − RRR after one pass, with a bootstrap 95% CI (the 10,000 images resampled 2,000 times). Above 0 = the cycles make PCCNN more robust to that noise. RRR is used, not the accuracy gain, because the cycles also raise the clean accuracy a lot.
- **Prediction error per layer:** layer l predicts the layer below, p = Wᵀr_l. Relative error = √(‖r_l−1 − p‖² / ‖r_l−1‖²): 0 = a perfect prediction, 1 = an error as large as the layer itself. Layer 1 predicts the image, layer 8 predicts r7.
- **Learned rates:** compared with what weight decay alone would leave after 100 epochs with this learning-rate schedule (2.01% of the start value). A ratio of 1 means the loss did not change that rate.
- **Knockouts:** part of the cycles switched off at test, in memory only: no top-down update (b = 0 in r1–r7), or cycles only in r7–r8 (a = b = 0 in r1–r6).

Cycle 0 is not a model without predictive coding: PCCNN's weights were trained with the cycles. So notebook 03 measures what the cycles do inside the trained PCCNN.

**Compute cost.** The seed-42 models, each measured alone on the MacBook Pro GPU (MPS) with no training running:
- **FLOPs per image** (conv and linear layers, 1 multiply-add = 2 FLOPs): inference, and one training step (forward + backward).
- **Inference time per image** (batch 64, median of 30 runs) and **training step time** (batch 64, median of 10 runs).
- **Training GPU memory:** the extra memory of one training step. Approximate: on MPS, PyTorch has no peak-memory counter.
- **Hours per run** (100 epochs, with the evaluation after each epoch): from `metrics.csv`; StandardCNN from the start and end time of the training cell in its notebooks (its `metrics.csv` has no time column).

| Used for | Paper |
|---|---|
| CE, mCE | Hendrycks & Dietterich (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* — https://arxiv.org/abs/1903.12261 |
| ECE | Guo et al. (2017), *On Calibration of Modern Neural Networks* — https://arxiv.org/abs/1706.04599 |
| Paired t-test | Student (1908), *The Probable Error of a Mean*, Biometrika — https://doi.org/10.1093/biomet/6.1.1 |
| McNemar test | McNemar (1947), *Psychometrika* — https://doi.org/10.1007/BF02295996; Dietterich (1998), *Neural Computation* — https://doi.org/10.1162/089976698300017197 |
| Wilcoxon signed-rank test | Wilcoxon (1945), *Biometrics Bulletin* — https://doi.org/10.2307/3001968 |
| Bootstrap confidence intervals | Efron (1979), *The Annals of Statistics* — https://doi.org/10.1214/aos/1176344552 |
| Holm correction | Holm (1979), *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics — https://www.jstor.org/stable/4615733 |

<img src="assets/divider.svg" width="100%" height="2" alt="">

## Results

All results: the best checkpoint (`best_model.pth`) of each seed, on the 10,000 validation images. Mean ± SD over the 3 seeds. Chance level is 0.5% (200 classes). Tables in `results/`, figures in `figures/`.

### Training

<img src="figures/03_training_curves.png" width="100%" alt="Training curves, mean of the seeds">

*Accuracy and loss per epoch: training (dashed), validation (solid) and clean training (dotted, measured at epoch 1 and every 5 epochs). Line = mean of the seeds, band = ± 1 SD.*

<img src="figures/03_training_curves_seeds.png" width="100%" alt="Training curves of every seed">

*The same for every seed: one column per model, each seed in its own colour (42 green, 21 orange, 84 sky blue).*

- The two models learn at almost the same speed and end at the same accuracy and loss, and the seeds of each model are almost on top of each other.
- **Training** (augmented) accuracy is below validation, and its loss above it, because the training images are augmented and mixed (ResizeMix, RandAugment) and the training loss uses the mixed labels.
- **Clean training** (the training images without augmentation) ends about 19 points above validation: this gap is the overfitting (Gap column below). It is about the same in both models.
- The loss is the training loss: cross-entropy with label smoothing 0.1. So the validation loss here (about 2.2 at the end) is higher than the loss in Clean results (about 1.5), which has no label smoothing.

| Model | Seeds | Val (%) | Best val (%) | Aug. train (%) | Clean train (%) | Gap (pp) |
|---|---|---|---|---|---|---|
| StandardCNN | 42, 21, 84 | 63.81 ± 0.28 | 63.92 ± 0.29 | 56.08 ± 0.04 | 83.29 ± 0.07 | 19.48 ± 0.42 |
| PCCNN | 42, 21, 84 | 63.47 ± 0.12 | 63.57 ± 0.12 | 54.98 ± 0.18 | 82.14 ± 0.12 | 18.64 ± 0.36 |

Columns as in StandardCNN Selection (Val = mean of epochs 96–100; Aug. train, Clean train and Gap at epoch 100). Best val = the epoch saved as `best_model.pth`, between epochs 96 and 100 in every run. From the `metrics.csv` files in `checkpoints/`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Clean results

| Model | Accuracy (%) | Loss | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---|---|---|
| StandardCNN | 63.92 ± 0.29 | 1.520 ± 0.003 | 63.83 ± 0.36 | 63.92 ± 0.29 | 63.49 ± 0.30 |
| PCCNN | 63.57 ± 0.12 | 1.549 ± 0.002 | 63.76 ± 0.18 | 63.57 ± 0.12 | 63.19 ± 0.08 |

Accuracy per seed (42, 21, 84): StandardCNN 64.19, 63.62, 63.95; PCCNN 63.44, 63.63, 63.65.

- PCCNN is 0.35 points below StandardCNN, less than the spread between StandardCNN's own seeds (63.62–64.19). No test finds a difference (see [Statistical tests](#statistical-tests)).
- So both models are equally accurate on clean images, and the noise comparison starts from the same point.

**Confusion matrices.** Both models confuse the same kinds of classes, as the data analysis expected (EDA section 7):
- **In both models:** pop bottle / beer bottle, sports car / convertible / beach wagon, Egyptian cat / tabby, frying pan / wok, seashore / lakeside, volleyball / basketball, lemon / orange.
- **Most frequent mistakes** (StandardCNN, 150 images per class): tabby → Egyptian cat 24%, convertible → sports car 23%, pop bottle → beer bottle 21%.
- **Hardest class:** pop bottle (28% correct in StandardCNN, 29% in PCCNN). Half of its images go to classes outside its group, so not every mistake is a similar class.
- **In one model only:** StandardCNN Labrador / golden retriever; PCCNN mantis / walking stick / grasshopper.

<img src="figures/04_most_confused_cnn.png" width="650" alt="StandardCNN most-confused classes">

*StandardCNN: the 20 most-confused classes, summed over the 3 seeds, in % of the true class. Lines separate groups of classes confused with each other.*

<details>
<summary>Full 200 × 200 confusion matrices, and the most-confused classes of PCCNN</summary>

<img src="figures/04_confusion_matrix_cnn.png" width="100%" alt="StandardCNN confusion matrices">
<img src="figures/04_confusion_matrix_pc_cnn.png" width="100%" alt="PCCNN confusion matrices">

*Full matrices, one per seed: rows = true class, columns = predicted class, each row divided by its 50 images (the diagonal is the per-class accuracy).*

<img src="figures/04_most_confused_pc_cnn.png" width="650" alt="PCCNN most-confused classes">

</details>

Tables: `results/<model>/clean_metrics.csv`, `top_confusions.csv`; both models: `results/comparison/clean_metrics.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Robustness under noise

<img src="figures/05_accuracy_vs_noise.png" width="100%" alt="Accuracy under noise">

*Accuracy against the noise level (line = mean of the seeds, band = ± 1 SD).*

**Accuracy (%)**

| Noise | Level | StandardCNN | PCCNN |
|---|---|---|---|
| Clean | – | 63.92 ± 0.29 | 63.57 ± 0.12 |
| Gaussian | 0.05 | 53.62 ± 0.46 | 53.98 ± 0.45 |
| Gaussian | 0.1 | 35.81 ± 0.70 | 36.83 ± 0.37 |
| Gaussian | 0.2 | 10.01 ± 0.61 | 10.92 ± 0.45 |
| Gaussian | 0.3 | 2.61 ± 0.52 | 2.67 ± 0.32 |
| Gaussian | 0.5 | 0.82 ± 0.14 | 0.73 ± 0.21 |
| Salt-and-pepper | 0.05 | 33.51 ± 0.23 | 31.72 ± 2.21 |
| Salt-and-pepper | 0.1 | 19.86 ± 1.30 | 18.54 ± 1.76 |
| Salt-and-pepper | 0.2 | 6.74 ± 0.65 | 6.45 ± 0.63 |
| Salt-and-pepper | 0.3 | 2.72 ± 0.11 | 2.56 ± 0.04 |
| Salt-and-pepper | 0.5 | 0.86 ± 0.06 | 0.85 ± 0.02 |

- **Both noise types lower both models strongly.** Gaussian noise: from about 64% to 54% (std 0.05), 36% (0.1) and 10% (0.2). Salt-and-pepper: 33% already at 0.05 and about 19% at 0.1. From 0.3 on, both models are close to chance (0.5%). The two noise levels mean different things (standard deviation vs fraction of pixels), so the two types are not compared level by level.
- **Gaussian, PCCNN vs StandardCNN:** PCCNN keeps about 1 point more at std 0.1 and 0.2 (36.83 vs 35.81; 10.92 vs 10.01). At std 0.1 PCCNN is better in all 3 seed pairs (+0.99, +0.38, +1.69).
- **Salt-and-pepper, PCCNN vs StandardCNN:** PCCNN loses 1.3–1.8 points at 0.05 and 0.1 (31.72 vs 33.51; 18.54 vs 19.86). This depends on the seed: at 0.05, PCCNN seed 21 is 4.2 points lower, seed 84 1.5 lower, seed 42 0.3 higher (hence PCCNN's large SD, 2.21).
- **Other metrics** (figure and tables below): accuracy drop, RRR and loss increase show the same picture. ECE: PCCNN is a little less calibrated on clean images (8.76% vs 7.54%) and under salt-and-pepper noise; from level 0.2 on, both models are badly calibrated (ECE 12–31%).

<details>
<summary>All robustness metrics: figure and tables (accuracy drop, RRR, loss increase, ECE)</summary>

<img src="figures/05_robustness_curves.png" width="750" alt="All robustness metrics under noise">

**Accuracy drop (pp)**

| Noise | Level | StandardCNN | PCCNN |
|---|---|---|---|
| Gaussian | 0.05 | 10.30 ± 0.50 | 9.59 ± 0.56 |
| Gaussian | 0.1 | 28.11 ± 0.76 | 26.75 ± 0.49 |
| Gaussian | 0.2 | 53.91 ± 0.51 | 52.65 ± 0.35 |
| Gaussian | 0.3 | 61.31 ± 0.45 | 60.90 ± 0.30 |
| Gaussian | 0.5 | 63.10 ± 0.23 | 62.84 ± 0.23 |
| Salt-and-pepper | 0.05 | 30.41 ± 0.40 | 31.85 ± 2.29 |
| Salt-and-pepper | 0.1 | 44.06 ± 1.53 | 45.03 ± 1.80 |
| Salt-and-pepper | 0.2 | 57.18 ± 0.94 | 57.12 ± 0.62 |
| Salt-and-pepper | 0.3 | 61.20 ± 0.38 | 61.02 ± 0.10 |
| Salt-and-pepper | 0.5 | 63.06 ± 0.34 | 62.73 ± 0.13 |

**RRR (noisy / clean accuracy)**

| Noise | Level | StandardCNN | PCCNN |
|---|---|---|---|
| Gaussian | 0.05 | 0.839 ± 0.008 | 0.849 ± 0.009 |
| Gaussian | 0.1 | 0.560 ± 0.011 | 0.579 ± 0.007 |
| Gaussian | 0.2 | 0.157 ± 0.009 | 0.172 ± 0.007 |
| Gaussian | 0.3 | 0.041 ± 0.008 | 0.042 ± 0.005 |
| Gaussian | 0.5 | 0.013 ± 0.002 | 0.011 ± 0.003 |
| Salt-and-pepper | 0.05 | 0.524 ± 0.005 | 0.499 ± 0.035 |
| Salt-and-pepper | 0.1 | 0.311 ± 0.021 | 0.292 ± 0.028 |
| Salt-and-pepper | 0.2 | 0.106 ± 0.011 | 0.101 ± 0.010 |
| Salt-and-pepper | 0.3 | 0.043 ± 0.002 | 0.040 ± 0.001 |
| Salt-and-pepper | 0.5 | 0.013 ± 0.001 | 0.013 ± 0.000 |

**Loss increase (noisy − clean cross-entropy)**

| Noise | Level | StandardCNN | PCCNN |
|---|---|---|---|
| Gaussian | 0.05 | 0.480 ± 0.021 | 0.444 ± 0.026 |
| Gaussian | 0.1 | 1.386 ± 0.017 | 1.319 ± 0.011 |
| Gaussian | 0.2 | 3.142 ± 0.059 | 3.068 ± 0.069 |
| Gaussian | 0.3 | 4.091 ± 0.147 | 4.045 ± 0.078 |
| Gaussian | 0.5 | 4.565 ± 0.157 | 4.574 ± 0.224 |
| Salt-and-pepper | 0.05 | 1.530 ± 0.011 | 1.609 ± 0.156 |
| Salt-and-pepper | 0.1 | 2.388 ± 0.084 | 2.526 ± 0.206 |
| Salt-and-pepper | 0.2 | 3.586 ± 0.098 | 3.744 ± 0.188 |
| Salt-and-pepper | 0.3 | 4.336 ± 0.085 | 4.422 ± 0.093 |
| Salt-and-pepper | 0.5 | 4.905 ± 0.134 | 4.918 ± 0.259 |

**ECE (%)**

| Noise | Level | StandardCNN | PCCNN |
|---|---|---|---|
| Clean | – | 7.54 ± 0.32 | 8.76 ± 0.19 |
| Gaussian | 0.05 | 7.07 ± 0.51 | 8.61 ± 0.28 |
| Gaussian | 0.1 | 1.54 ± 0.42 | 2.72 ± 0.27 |
| Gaussian | 0.2 | 13.36 ± 2.11 | 11.83 ± 0.81 |
| Gaussian | 0.3 | 18.42 ± 5.34 | 17.15 ± 2.26 |
| Gaussian | 0.5 | 16.84 ± 7.20 | 19.55 ± 13.77 |
| Salt-and-pepper | 0.05 | 3.17 ± 0.71 | 5.17 ± 1.64 |
| Salt-and-pepper | 0.1 | 11.45 ± 1.40 | 16.32 ± 4.61 |
| Salt-and-pepper | 0.2 | 26.29 ± 1.56 | 31.01 ± 6.33 |
| Salt-and-pepper | 0.3 | 29.36 ± 4.60 | 31.33 ± 4.18 |
| Salt-and-pepper | 0.5 | 21.84 ± 4.78 | 22.34 ± 6.68 |

</details>

Tables: `results/comparison/accuracy.csv`, `accuracy_drop.csv`, `rrr.csv`, `loss_increase.csv`, `ece.csv`; per seed: `results/<model>/summary.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Statistical tests

PCCNN − StandardCNN (positive = PCCNN better). p-values Holm-corrected over the 11 conditions; McNemar: in how many of the 3 seed pairs the corrected p is below 0.05, and which model was better there.

| Noise | Level | StandardCNN (%) | PCCNN (%) | Difference (pp) | Bootstrap 95% CI | t-test p | Wilcoxon p | McNemar: significant seed pairs |
|---|---|---|---|---|---|---|---|---|
| Clean | – | 63.92 | 63.57 | −0.35 | [−0.76, +0.05] | 1.0 | 1.0 | 0 / 3 |
| Gaussian | 0.05 | 53.62 | 53.98 | +0.37 | [−0.06, +0.80] | 1.0 | 1.0 | 0 / 3 |
| Gaussian | 0.1 | 35.81 | 36.83 | **+1.02** | [+0.59, +1.46] | 1.0 | 0.009 | 1 / 3 (PCCNN better 1) |
| Gaussian | 0.2 | 10.01 | 10.92 | **+0.91** | [+0.60, +1.26] | 1.0 | 0.003 | 2 / 3 (PCCNN better 2) |
| Gaussian | 0.3 | 2.61 | 2.67 | +0.06 | [−0.12, +0.23] | 1.0 | 1.0 | 2 / 3 (PCCNN better 1, StandardCNN better 1) |
| Gaussian | 0.5 | 0.82 | 0.73 | −0.09 | [−0.19, +0.01] | 1.0 | 1.0 | 1 / 3 (StandardCNN better 1) |
| Salt-and-pepper | 0.05 | 33.51 | 31.72 | **−1.78** | [−2.25, −1.36] | 1.0 | < 0.001 | 2 / 3 (StandardCNN better 2) |
| Salt-and-pepper | 0.1 | 19.86 | 18.54 | **−1.32** | [−1.71, −0.93] | 1.0 | < 0.001 | 3 / 3 (PCCNN better 1, StandardCNN better 2) |
| Salt-and-pepper | 0.2 | 6.74 | 6.45 | −0.29 | [−0.54, −0.04] | 1.0 | 0.382 | 1 / 3 (StandardCNN better 1) |
| Salt-and-pepper | 0.3 | 2.72 | 2.56 | −0.16 | [−0.32, 0.00] | 1.0 | 1.0 | 0 / 3 |
| Salt-and-pepper | 0.5 | 0.86 | 0.85 | −0.01 | [−0.11, +0.08] | 1.0 | 1.0 | 0 / 3 |

<img src="figures/06_accuracy_difference.png" width="100%" alt="Accuracy difference PCCNN − StandardCNN">

*PCCNN − StandardCNN accuracy with its bootstrap 95% CI (error bars). Above 0 = PCCNN better.*

- **Clean and very strong noise (0.3, 0.5):** no difference.
- **Gaussian std 0.1 and 0.2: PCCNN about 1 point better.** The bootstrap CI is above 0, Wilcoxon is significant (PCCNN better in 113 vs 72 classes at 0.1, 101 vs 68 at 0.2), and every significant McNemar seed pair favours PCCNN.
- **Salt-and-pepper 0.05 and 0.1: StandardCNN 1.3–1.8 points better.** The bootstrap CI is below 0 and Wilcoxon is significant (StandardCNN better in 118 vs 78 classes at 0.05, 114 vs 65 at 0.1). McNemar is mixed: at 0.1, seed 42 favours PCCNN, seeds 21 and 84 favour StandardCNN. At 0.2 the CI is also just below 0 (−0.29), but no other test agrees.
- **Paired t-test over the seeds: nothing significant** (smallest p before correction 0.11, Gaussian 0.1).
- So for these trained models the differences are real across images and classes, but with 3 seeds we cannot show that they are larger than the variation between training runs.

Tables: `results/comparison/tests_summary.csv`, `t_test.csv`, `mcnemar.csv`, `wilcoxon.csv`, `bootstrap.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Corruption error (CE and mCE)

StandardCNN is the reference (= 1). Below 1 = fewer errors than StandardCNN.

| Model | CE Gaussian | CE salt-and-pepper | mCE | Relative CE Gaussian | Relative CE salt-and-pepper | Relative mCE |
|---|---|---|---|---|---|---|
| StandardCNN (reference) | 1.000 ± 0.006 | 1.000 ± 0.005 | 1.000 ± 0.002 | 1.000 ± 0.011 | 1.000 ± 0.013 | 1.000 ± 0.008 |
| PCCNN | 0.994 ± 0.002 | 1.008 ± 0.010 | 1.001 ± 0.006 | 0.982 ± 0.005 | 1.007 ± 0.019 | 0.994 ± 0.012 |

- PCCNN makes 0.6% fewer errors than StandardCNN under Gaussian noise and 0.8% more under salt-and-pepper noise: **mCE 1.001, overall the same.**
- Relative mCE (only the errors added by the noise): 0.994, also within the spread between seeds.
- CE adds up all 5 levels, and from 0.3 on both models are near chance, which pulls CE towards 1. Per level, PCCNN's lowest CE is 0.984 (Gaussian 0.1).

Tables: `results/comparison/ce_mce.csv`, per level: `ce_per_condition.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Cycles under noise

Does PCCNN behave differently *because of* its cycles? PCCNN alone, mean of the 3 seeds (notebook 03; method in [Evaluation](#evaluation)). Cycle 0 = one pass. StandardCNN is shown only as a reference.

<img src="figures/08_rrr_by_cycle.png" width="100%" alt="RRR after every cycle, PCCNN vs StandardCNN">

*RRR after every cycle: PCCNN (solid, one line per seed) and StandardCNN of the same seed (dashed, same colour): seed 42 green, 21 orange, 84 sky blue.*

**Robustness gain from the cycles** (RRR after 7 cycles − RRR after one pass; bold = the 95% CI is above 0)

| Noise | Level | Accuracy, one pass (%) | Accuracy, 7 cycles (%) | RRR, one pass | RRR, 7 cycles | Robustness gain | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|
| Clean | – | 46.89 | 63.57 | 1 | 1 | – | – |
| Gaussian | 0.05 | 32.06 | 53.98 | 0.684 | 0.849 | **+0.165** | [+0.153, +0.177] |
| Gaussian | 0.1 | 17.72 | 36.83 | 0.378 | 0.579 | **+0.201** | [+0.190, +0.213] |
| Gaussian | 0.2 | 4.33 | 10.92 | 0.093 | 0.172 | **+0.079** | [+0.072, +0.087] |
| Gaussian | 0.3 | 1.37 | 2.67 | 0.029 | 0.042 | **+0.013** | [+0.009, +0.017] |
| Gaussian | 0.5 | 0.71 | 0.73 | 0.015 | 0.011 | −0.004 | [−0.006, −0.001] |
| Salt-and-pepper | 0.05 | 20.43 | 31.72 | 0.436 | 0.499 | **+0.063** | [+0.053, +0.074] |
| Salt-and-pepper | 0.1 | 11.83 | 18.54 | 0.252 | 0.292 | **+0.040** | [+0.031, +0.048] |
| Salt-and-pepper | 0.2 | 4.84 | 6.45 | 0.103 | 0.101 | −0.002 | [−0.007, +0.003] |
| Salt-and-pepper | 0.3 | 2.15 | 2.56 | 0.046 | 0.040 | −0.006 | [−0.009, −0.002] |
| Salt-and-pepper | 0.5 | 0.88 | 0.85 | 0.019 | 0.013 | −0.005 | [−0.008, −0.003] |

- **On clean images the cycles are essential:** one pass gives 46.89%, 7 cycles 63.57%, most of it in cycle 1 (61.09%). PCCNN was trained to answer after the cycles.
- **Under moderate noise the cycles make PCCNN more robust:** the gain is above 0 at Gaussian 0.05–0.3 and salt-and-pepper 0.05–0.1. It is larger under Gaussian noise (+0.165 and +0.201 at std 0.05 and 0.1) than under salt-and-pepper noise (+0.063 and +0.040 at 0.05 and 0.1).
- **This is the difference to StandardCNN.** At Gaussian 0.1, PCCNN's RRR rises from 0.378 after one pass (below StandardCNN's 0.560) to 0.579 (above it). At salt-and-pepper 0.05 it rises from 0.436 to 0.499, still below StandardCNN's 0.524. In the figure, at Gaussian 0.1 all 3 seeds end above their own StandardCNN; at salt-and-pepper 0.05 seed 42 ends above, seed 84 below and seed 21 far below. Seed 21 is already the lowest after one pass, so its loss is in the trained weights, not in the cycles.
- **Near chance** (Gaussian 0.5, salt-and-pepper 0.2–0.5; accuracy below 7%) the gain is about 0 or slightly negative: there is almost nothing left to correct, while the clean accuracy still rises with the cycles, so the RRR falls.
- **Under moderate noise (Gaussian 0.1–0.2, salt-and-pepper 0.05–0.1), accuracy is highest after 2–4 cycles** and falls a little until cycle 7 (Gaussian 0.1: 37.51% after cycle 3, 36.83% after 7; salt-and-pepper 0.05: 32.31% after cycle 4, 31.72% after 7). The 7 cycles are the training setting; they were not tuned on noisy images.

<details>
<summary>Accuracy (%) after every cycle, all conditions</summary>

| Noise | Level | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|
| Clean | – | 46.89 | 61.09 | 62.64 | 63.35 | 63.58 | 63.64 | 63.63 | 63.57 |
| Gaussian | 0.05 | 32.06 | 50.60 | 52.98 | 53.75 | 54.02 | 54.02 | 54.08 | 53.98 |
| Gaussian | 0.1 | 17.72 | 35.01 | 36.94 | 37.51 | 37.46 | 37.37 | 37.08 | 36.83 |
| Gaussian | 0.2 | 4.33 | 11.33 | 11.96 | 11.79 | 11.55 | 11.27 | 11.03 | 10.92 |
| Gaussian | 0.3 | 1.37 | 2.88 | 2.92 | 2.84 | 2.74 | 2.73 | 2.72 | 2.67 |
| Gaussian | 0.5 | 0.71 | 0.72 | 0.72 | 0.74 | 0.75 | 0.74 | 0.73 | 0.73 |
| Salt-and-pepper | 0.05 | 20.43 | 30.38 | 32.06 | 32.25 | 32.31 | 32.11 | 31.91 | 31.72 |
| Salt-and-pepper | 0.1 | 11.83 | 18.57 | 19.46 | 19.45 | 19.40 | 19.11 | 18.80 | 18.54 |
| Salt-and-pepper | 0.2 | 4.84 | 7.41 | 7.48 | 7.23 | 6.96 | 6.81 | 6.63 | 6.45 |
| Salt-and-pepper | 0.3 | 2.15 | 3.18 | 3.14 | 2.94 | 2.80 | 2.69 | 2.62 | 2.56 |
| Salt-and-pepper | 0.5 | 0.88 | 0.94 | 0.91 | 0.89 | 0.89 | 0.86 | 0.85 | 0.85 |

</details>

**Prediction error** (total over all layers, as % of the error after one pass; and the relative error of layer 8, which predicts r7)

| Noise | Level | Error left after 1 cycle (%) | After 3 cycles (%) | After 7 cycles (%) | Layer 8 relative error, one pass | Layer 8 relative error, 7 cycles |
|---|---|---|---|---|---|---|
| Clean | – | 9.78 | 2.31 | 0.72 | 352 | 24 |
| Gaussian | 0.05 | 5.55 | 1.27 | 0.40 | 547 | 26 |
| Gaussian | 0.1 | 3.40 | 0.82 | 0.30 | 773 | 28 |
| Gaussian | 0.2 | 1.93 | 0.62 | 0.34 | 1,171 | 29 |
| Gaussian | 0.3 | 2.23 | 0.93 | 0.63 | 1,276 | 28 |
| Gaussian | 0.5 | 6.57 | 3.42 | 2.59 | 854 | 26 |
| Salt-and-pepper | 0.05 | 9.22 | 2.26 | 0.84 | 390 | 24 |
| Salt-and-pepper | 0.1 | 9.60 | 2.53 | 1.10 | 392 | 23 |
| Salt-and-pepper | 0.2 | 10.10 | 3.06 | 1.65 | 411 | 23 |
| Salt-and-pepper | 0.3 | 11.84 | 4.24 | 2.69 | 402 | 23 |
| Salt-and-pepper | 0.5 | 30.30 | 18.90 | 15.13 | 256 | 20 |

- **The cycles remove almost all of the prediction error:** after 7 cycles 0.3–2.7% of it is left, in every condition except salt-and-pepper 0.5 (15%). This is the network's internal error, not the classification error.
- **Almost all of it is in the top layer:** after one pass, layer 8 holds 99.0–99.8% of the total error on clean images and under moderate noise (81–98% at the strongest noise). The cycles cut its relative error from 352 to 24 (clean) and from 773 to 28 (Gaussian 0.1).
- **Layers 1–7 hardly change:** their relative errors stay between about 1 and 10 (clean, one pass → 7 cycles: layer 1 3.0 → 2.6, layer 6 1.0 → 1.4, layer 7 8.6 → 8.0). Their top-down predictions stay poor, also after the cycles.

Every layer and condition: notebook 03 (section 4) and `results/pc_cnn/cycles/prediction_errors_by_cycle.csv`.

**Learned rates** (mean over the channels and the 3 seeds; start values b = 0.5, a = 1.0). Weight decay alone would leave 2.01% of a start value after 100 epochs: b 0.010, a 0.020.

| Layer | b (top-down) | a (bottom-up) | b / weight decay only | a / weight decay only |
|---|---|---|---|---|
| r1 | 0.010 | 0.020 | 1.000 | 1.000 |
| r2 | 0.010 | 0.020 | 1.000 | 1.000 |
| r3 | 0.010 | 0.020 | 1.000 | 1.000 |
| r4 | 0.010 | 0.020 | 0.999 | 1.000 |
| r5 | 0.010 | 0.020 | 0.995 | 1.001 |
| r6 | 0.010 | 0.020 | 0.957 | 1.004 |
| r7 | 0.000 | 0.023 | 0.000 | 1.142 |
| r8 | – (top layer) | 0.644 | – | 32.089 |

- **r1–r6:** the rates are exactly what weight decay alone leaves (ratio 1.00; r6's b 0.96). The classification loss gave them almost no gradient, so weight decay shrank them to 2% of their start value, and these layers barely move in the cycles.
- **r7:** b was learned down to 0, so r7 does not move toward the prediction from r8. Its a is close to weight decay only (1.14).
- **r8:** a = 0.644, 32× the weight-decay-only value: the one rate the loss clearly kept.
- Why: the loss is classification only (as in Wen et al.), so the lower layers' predictions get little gradient, and weight decay was on all parameters, the rates too (the same optimizer as StandardCNN).

**Knockouts** (switched off at test only)

| Switched off | Accuracy and RRR after every cycle |
|---|---|
| No top-down update (b = 0 in r1–r7) | The same as the full model |
| Cycles only in r7–r8 (a = b = 0 in r1–r6) | The same as the full model |

Exactly the same accuracy after every cycle, in all 11 conditions and all 3 seeds. So the whole effect of the cycles on the class comes from one step: the bottom-up correction of the top layer r8 by its prediction error of r7.

**What this means**
- **The difference between the two models comes from the cycles:** they raise PCCNN's robustness under moderate noise, more under Gaussian than under salt-and-pepper noise, and so lift it above StandardCNN under Gaussian noise but not under salt-and-pepper noise.
- **But PCCNN uses prediction-error correction in one layer only** (the top layer), not through the whole hierarchy as designed, and only under moderate noise.
- **Why salt-and-pepper noise hurts PCCNN more is not answered here.** The cycles help under salt-and-pepper noise too, only less, and most of the gap is already there after one pass (seed 21). The knockouts rule out explanations that work through layers 1–6, such as the max-pool winners being fixed from the noisy first pass.

Tables: `results/pc_cnn/cycles/accuracy_by_cycle.csv`, `cycle_effect.csv`, `prediction_errors_by_cycle.csv`, `learned_rates.csv`, `knockouts.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Compute cost

The seed-42 models on the MacBook Pro (Apple M3 Pro GPU, MPS). In brackets: times StandardCNN.

| Measure | StandardCNN | PCCNN |
|---|---|---|
| Parameters | 2,710,376 | 2,712,744 (1.00×) |
| Inference FLOPs per image | 838,279,168 | 12,563,980,288 (15.0×) |
| Training FLOPs per image | 2,507,759,616 | 39,778,738,176 (15.9×) |
| Inference time per image (ms) | 0.31 | 7.23 (23.2×) |
| Training step, batch 64 (ms) | 70.7 | 1,599 (22.6×) |
| Training GPU memory (MB, approximate) | 1,266 | 9,497 (7.5×) |
| Hours per run (100 epochs) | 3.7 | 76.1 (20.6×) |

<img src="figures/07_compute_cost.png" width="700" alt="Compute cost as times StandardCNN">

- **PCCNN** has almost the same parameters (+2,368 rates), but each image goes through 7 extra cycles (a transposed conv down and a conv up at every layer): 15× the FLOPs and 23× the time at test, and 21× the training time.
- So PCCNN's gain of about 1 point under Gaussian noise costs 15–23× more compute per test image.

Tables: `results/compute_cost/compute_cost.csv`, `compute_cost_vs_standard_cnn.csv`.

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Conclusion

**Research question:** How do Standard CNN and Predictive Coding CNN models differ in image classification robustness when Tiny ImageNet validation images are affected by controlled Gaussian noise and Salt-and-Pepper noise during testing?

**Answer: very little, and the direction depends on the noise type.** With the same layers, training and clean accuracy (63.92% vs 63.57%):
- Under Gaussian noise the PC-CNN is about 1 point more accurate (std 0.1 and 0.2).
- Under salt-and-pepper noise it is 1.3–1.8 points less accurate (0.05 and 0.1).
- Over all levels the corruption error is the same (mCE 1.001).
- The differences are consistent across images and classes, but with 3 seeds they are not larger than the variation between training runs (paired t-test).
- The differences come from the PC-CNN's cycles, through the bottom-up correction of its top layer.
- The PC-CNN costs 15–23× more compute per test image.

**The hypothesis, part by part**
1. **Noise lowers both models: supported.** Both noise types lower both models a lot, to near chance from level 0.3 on.
2. **The PC-CNN behaves differently: partly supported.** It differs by 1–2 points, in opposite directions for the two noise types (better under Gaussian, worse under salt-and-pepper noise). The image-level tests (bootstrap, Wilcoxon, McNemar) find the differences, but with 3 seeds they are not larger than the variation between training runs, and over all levels the corruption error is the same (mCE 1.001). So the PC-CNN is not more robust in general.
3. **The reason is its prediction-error correction and iterative inference: supported, with limits.** The 7 cycles raise the PC-CNN's robustness under moderate noise, more under Gaussian than under salt-and-pepper noise, which explains the direction of the differences. But the correction works only in the top layer (the rates of layers 1–6 shrank to what weight decay alone leaves), the cycles help only under moderate noise, and the reason why salt-and-pepper noise hurts the PC-CNN more is not answered.

**Limitations**
- 3 seeds per model, so the paired t-test has little power.
- One small model (2.7M parameters) and one dataset (Tiny ImageNet, 64×64).
- The validation images are also the test set (the test labels are not public). The model, its settings and the evaluated checkpoint were chosen on them, so the absolute accuracies may be a little optimistic; it is the same for both models, so the comparison stays fair.
- Two noise types, at test only; no model was trained with noise.
- One pass (cycle 0) is not a model without predictive coding, because PCCNN's weights were trained with the cycles. The cycles' effect is measured inside the trained PCCNN.
- No control model with the same cycles but without the prediction error, so the effect of the prediction error itself cannot be separated from the extra computation of the cycles.
- Weight decay was used on all parameters, the rates too. It shrank the rates of layers 1–6 to 2% of their start value, so these layers took almost no part in the cycles.
- The proposal planned to train on the college GPU; everything ran on one MacBook Pro (Apple M3 Pro, MPS) instead, not on a CUDA GPU. The times and the GPU memory (approximate) are for this machine.

**Future work**
- More seeds per model (about 10), so the paired t-test can find differences of about 1 point.
- No weight decay on the rates, and a prediction (reconstruction) loss next to the classification loss, so that the lower layers learn to use the top-down predictions.
- A control model with the same cycles but without the prediction error, to test whether the prediction error itself is the reason.
- A larger dataset with more images per class (Tiny ImageNet has 500 training images per class).
- Larger models, to see whether the difference between the CNN and the PC-CNN changes with model size.
- Other corruptions, for example blur, contrast and JPEG compression.
- Training with noise.
- Local learning: train the same CNN with a local learning rule (for example Equilibrium Propagation) instead of backpropagation, and test whether that changes robustness to noise.

<img src="assets/divider.svg" width="100%" height="2" alt="">

## How the choices were made

The next three sections explain why the setup above was chosen.

### StandardCNN Selection

How the architecture and the training settings of the Standard CNN were chosen (the final model: StandardCNN above).

All runs: Standard CNN, 200 classes, seed 42, 100 epochs unless noted. Notebooks and checkpoints: `archive/_01_z_cnn/`.

The columns (also used in Model Size and Augmentation Selection):
- **Val:** accuracy on the validation images, mean of the last 5 epochs (96–100; run 11: 146–150).
- **Aug. train:** accuracy on the augmented training images, last epoch.
- **Clean train:** accuracy on the training images without augmentation, last epoch.
- **Gap:** clean train − val at the last epoch, in percentage points. A large gap means overfitting.

**1. Architecture.** Each row changes the model; rows with "the same" keep the model and add mixing. The Training column shows the mixing used. Notebook = folder number / file in `archive/_01_z_cnn/` (click to open):

| Notebook | Model | Training | Parameters | Val (%) | Aug. train (%) | Clean train (%) | Gap (pp) | What we learned |
|---|---|---|---|---|---|---|---|---|
| [_01/01_clean.ipynb](archive/_01_z_cnn/_01_cnn_single_layer/01_clean.ipynb) | 4 convs, one per level, flatten → FC | no mixing | 5.93M | 55.17 | 56.82 | 78.78 | 23.56 | Too shallow |
| [_02/01_clean.ipynb](archive/_01_z_cnn/_02_cnn_double_layer/01_clean.ipynb) | 8 convs, two per level, flatten → FC | no mixing | 9.07M | 60.66 | 80.67 | 95.00 | 34.34 | Two convs per level: +5.5 points, but strong overfitting |
| [_02/04_clean25_mixup375_cutmix375.ipynb](archive/_01_z_cnn/_02_cnn_double_layer/04_clean25_mixup375_cutmix375.ipynb) | the same | 25% clean, 37.5% MixUp, 37.5% CutMix | 9.07M | 62.24 | 57.23 | 86.12 | 23.94 | Mixing: +1.6 points, gap 34 → 24 |
| [_03/01_clean.ipynb](archive/_01_z_cnn/_03_cnn_double_layer_gap/01_clean.ipynb) | 8 convs + global average pooling | no mixing | 4.87M | 60.79 | **88.80** | **97.89** | 37.16 | GAP: the same val with half the parameters |
| [_03/02_clean25_mixup375_cutmix375_drop.ipynb](archive/_01_z_cnn/_03_cnn_double_layer_gap/02_clean25_mixup375_cutmix375_drop.ipynb) | the same + block dropout 0.05 / 0.10 | 25% clean, 37.5% MixUp, 37.5% CutMix | 4.87M | 63.91 | 57.48 | 86.45 | 22.67 | Mixing + dropout: +3.1 points, gap 37 → 23 |
| [_04/01_split450_rand3_7.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/01_split450_rand3_7.ipynb) | 10 convs (2-2-3-3) + GAP + dense 512 | 25% clean, 37.5% MixUp, 37.5% CutMix | 8.00M | **65.47** | 70.23 | 97.62 | 32.25 | Deeper + dense layer: +1.6 points; the training settings were tested on this model (table 2) |
| [_05/39_resizemix50_seed42.ipynb](archive/_01_z_cnn/_05_cnn/39_resizemix50_seed42.ipynb) | **8 convs, 2.7M (final)** | ResizeMix on 50% of images | **2.71M** | 64.07 | 56.13 | 83.27 | **19.12** | 3× fewer parameters, less overfitting; chosen for cost (see Model Size and Computation Cost below) |

All rows except the final model used 450 train / 100 val images per class (from run 02 on: the official 500 / 50), so the final model is not exactly comparable with them. They used RandAugment (3, 7), label smoothing 0.1, SGD lr 0.05, weight decay 1e-4, and classifier dropout 0.5 (4- and 8-conv models) or 0.2 (10-conv model).

**2. Training settings**, tested on the 10-conv model, one change per run. Only the runs behind a decision; notebooks in `archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/` (click to open):

| Notebook | Change | Val (%) | Aug. train (%) | Clean train (%) | Gap (pp) |
|---|---|---|---|---|---|
| [01_split450_rand3_7.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/01_split450_rand3_7.ipynb) | 450 train / 100 val images per class, RandAugment (3, 7) | 65.47 | 70.23 | 97.62 | 32.25 |
| [02_rand3_7.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/02_rand3_7.ipynb) | official 500 / 50 split | 66.50 | 70.31 | 97.22 | 30.62 |
| [03_rand2_5.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/03_rand2_5.ipynb) | RandAugment (2, 5) instead of (3, 7) | 66.71 | **73.40** | **98.40** | 31.53 |
| [05_wd1e5.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/05_wd1e5.ipynb) | weight decay 1e-5 instead of 1e-4 | 64.26 | 70.67 | 98.14 | 33.93 |
| [10_blockdrop015_025.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/10_blockdrop015_025.ipynb) | from 03: block dropout 0.15 / 0.25 (instead of 0.05 / 0.10) and classifier dropout 0.35 (instead of 0.2) | 66.03 | 64.84 | 92.45 | 26.39 |
| [12_blockdrop020_030.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/12_blockdrop020_030.ipynb) | block dropout 0.20 / 0.30 | 66.45 | 63.33 | 90.57 | **24.07** |
| [11_blockdrop015_025_e150.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/11_blockdrop015_025_e150.ipynb) | 10 with 150 epochs | **67.79** | 68.96 | 96.67 | 28.75 |
| [13_adamw.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/13_adamw.ipynb) | 10 with AdamW (lr 0.001, weight decay 0.01) | 62.85 | 60.96 | 90.44 | 27.29 |
| [14_lamb.ipynb](archive/_01_z_cnn/_04_cnn_double_gap_2level_with_3layer_parameter/14_lamb.ipynb) | 10 with LAMB (lr 0.001, weight decay 0.01) | 63.50 | 59.65 | 88.76 | 25.24 |

**What was kept and why:**

| Setting | Kept | Why |
|---|---|---|
| Data split | official 500 train / 50 val per class | All training images and the official validation images (01 → 02: +1.0). |
| RandAugment | 2 ops, magnitude 5 | A tie with (3, 7) (+0.2), and the milder one. |
| Label smoothing | 0.1 | 0.05 was 0.5 lower. |
| Optimizer | SGD, Nesterov, momentum 0.9 | AdamW and LAMB were 2.5–3.2 points lower. |
| Learning rate | 0.05, cosine down to 1e-5 | Not tuned separately. |
| Weight decay | 1e-4 | 1e-5 was 2.5 lower. 5e-4 was the best on the 8M model (run 15: 67.18, +1.2), but it did not help on the 2.7M model in our test. |
| Dropout | Dropout2d 0.15 / 0.25 after levels 3 / 4, dense 0.35 | Without block dropout (run 08: 65.89) the gap is the largest (33.2). All dropout levels ended within about 1 point (0.10 / 0.20, run 09: 67.09); 0.15 / 0.25 was the base of the later runs (11, 13, 14, 15). |
| Epochs | 100 | Converged by epoch 100: in the final runs the last 10 epochs add only +0.4 to +0.9 points. 150 epochs gave +1.8 on the 8M model for 1.5× the time (PC-CNN: about 114 h instead of 76 h per seed). Shorter runs mislead: run 15 was 10.9 points behind run 10 at epoch 50 but ended 1.2 higher. |
| Batch size | 64 | Not tuned. |

| Used for | Paper |
|---|---|
| SGD | Robbins & Monro (1951), *A Stochastic Approximation Method* — https://doi.org/10.1214/aoms/1177729586 |
| Nesterov momentum | Sutskever et al. (2013), *On the importance of initialization and momentum in deep learning* — http://proceedings.mlr.press/v28/sutskever13.html |
| Cosine learning-rate schedule | Loshchilov & Hutter (2017), *SGDR: Stochastic Gradient Descent with Warm Restarts* — https://arxiv.org/abs/1608.03983 |
| AdamW | Loshchilov & Hutter (2019), *Decoupled Weight Decay Regularization* — https://arxiv.org/abs/1711.05101 |
| LAMB | You et al. (2020), *Large Batch Optimization for Deep Learning: Training BERT in 76 minutes* — https://arxiv.org/abs/1904.00962 |

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Model Size and Computation Cost

**Why a small model (2.7M parameters) and not the 8M model or a higher-parameter model**

An earlier Standard CNN had 8.0M parameters (the 10-conv model in StandardCNN Selection above). We compared it with the 2.7M model (8 convs) that is used for all experiments.

**The two models** (seed 42, 100 epochs, 200 classes; columns as in StandardCNN Selection above):

| Model | Parameters | Compute per image (one forward pass) | Val (%) | Aug. train (%) | Clean train (%) | Gap (pp) |
|---|---|---|---|---|---|---|
| Earlier CNN (10 convs) | 8,003,720 | 1,140M MACs (≈ 2,280M FLOPs) | **66.03** | **64.84** | **92.45** | 26.39 |
| StandardCNN (8 convs, used) | **2,710,376** | **419M MACs (≈ 838M FLOPs)** | 64.07 | 56.13 | 83.27 | **19.12** |

Compute: 1 MAC = one multiply-add = 2 FLOPs; conv and linear layers only, for one 64×64 image. The mixing was not the same (8M: 25% clean, 37.5% MixUp, 37.5% CutMix; 2.7M: ResizeMix on 50% of images), so the differences are approximate. The 8M row is run 10 of the training-settings table in StandardCNN Selection above (same dropout, weight decay, learning rate and optimizer as our model); the best 8M run (weight decay 5e-4) reached 67.18.

**Training time** on a MacBook Pro (Apple M3 Pro: 11-core CPU, 14-core GPU via MPS, 18 GB memory), one run at a time. 2.7M: measured (100 epochs with the evaluation after each epoch, mean over the seeds; see [Compute cost](#compute-cost)). 8M: estimated as 2.7× the time, because it needs 2.7× the compute:

| Model | Per seed (2.7M, used) | All runs, 2.7M (used) | All runs, 8M (estimated) |
|---|---|---|---|
| StandardCNN, 3 seeds | 3.7 h | 11 h (0.5 days) | about 1.3 days |
| PCCNN, 3 seeds | 76.1 h (3.2 days) | 228 h (9.5 days) | about 26 days |
| **Total** | | **239 h (about 10 days)** | **about 27 days** |

**Why the 2.7M model:**

| Reason | Explanation |
|---|---|
| Training time | PCCNN runs 7 extra cycles through every conv, so it gets slower as the CNN gets bigger. About 27 days of training was too long before the thesis deadline; about 10 days fits. |
| Less overfitting | The 8M model is 2 points better on validation but overfits more: gap 26.39 vs 19.12 (20.83 even with weight decay 5e-4, run 15), although it mixed more (75% of batches vs 50% of images). |
| The question is relative | The thesis asks how the CNN and the PC-CNN differ in robustness to noise (which one is more robust), with the same backbone. That comparison is fair at any size, so the 8M model's 2 extra points of clean accuracy are not needed. |

**Limitation.** All results are for this 2.7M-parameter model. Whether the robustness difference between the CNN and the PC-CNN changes with model size is not tested here (future work).

<img src="assets/divider.svg" width="100%" height="2" alt="">

### Augmentation Selection

How the training augmentation was chosen. Final choice: **run 39, ResizeMix on 50% of images**; its steps are in the Augmentation pipeline, under Experiments Chosen above.

**How it was chosen.** The Standard CNN overfits: even with MixUp + CutMix (run 33) it gets 84% on the training images (without augmentation) but 64% on validation, a 20-point gap. So we compared mixing augmentations as regularisers. Most errors were on small or off-centre objects, so some runs target those. All runs: the Standard CNN, 100 epochs, seed 42; columns as in StandardCNN Selection. Notebooks and checkpoints: `archive/_01_z_cnn/_05_cnn/`.

The data analysis (`01_eda.ipynb`, section 9) also showed why MixUp and CutMix are weak here: only 33% of MixUp draws mix the two images by more than 10%, and CutMix often covers a small object but keeps its label (for small objects, 22.7% of CutMix labels are misleading: at least half of the object is hidden but it still gets half or more of the label). ResizeMix keeps the whole pasted image and labels by area.

<img src="figures/01_eda/eda_09_mixup_and_cutmix_1.png" width="550" alt="MixUp and CutMix examples">

*MixUp and CutMix examples (10-class subset); soft label in each title.*

| Run | Augmentation | Why we tried it | Val (%) | Aug. train (%) | Clean train (%) | Gap (pp) |
|---|---|---|---|---|---|---|
| 33 | 50% clean, 25% MixUp, 25% CutMix | Standard mixing regularisers | 63.88 | 60.86 | 84.38 | 20.47 |
| 38 | ResizeMix on every image | Whole image shrunk and pasted: the object stays complete, label by area | 62.22 | 41.95 | 75.36 | **13.22** |
| **39** | **ResizeMix on 50% of images** | 38 underfit, so mix only half | **64.07** | 56.13 | 83.27 | 19.12 |
| 60 | Zoom 0.8–1.2 on 50% of images | Objects at different sizes (scale jittering) | 63.26 | 58.45 | 82.72 | 19.36 |
| 61 | 33 with box-aware CutMix | Cut around the object (training boxes), label by the visible object | 63.77 | **61.08** | **84.45** | 20.86 |
| 62 | 39 with box-aware ResizeMix | Label by the visible object | 63.94 | 57.48 | 83.67 | 19.70 |
| 63 | 39 with box-aware CutMix instead of ResizeMix | CutMix label by the visible object | 63.86 | 54.34 | 82.77 | 18.94 |

Aug. train is below val because mixed images are harder (two images, split labels). 38 has the smallest gap only because it underfits: its val is also the lowest.

**Why ResizeMix (39).** All runs except 38 ended within one point, so the best two (33 and 39) were run with 3 seeds (42, 21, 84):

| Run | Seed 42 | Seed 21 | Seed 84 | Mean ± SD |
|---|---|---|---|---|
| 33 MixUp + CutMix | 63.88 | **63.62** | 63.36 | 63.62 ± 0.26 |
| **39 ResizeMix 50%** | **64.07** | 63.52 | **63.84** | **63.81 ± 0.28** |
| Difference (39 − 33) | +0.19 | −0.10 | +0.48 | +0.19 ± 0.29 |

**Accuracy: a tie.** 39 is 0.19 points higher on average, but not on every seed (seed 21: −0.10). Paired t-test over the 3 seeds: t = 1.1, p = 0.38, not significant. **So 39 was kept because it is simpler** (one mixing method instead of two) and used for all models. Box-aware mixing and zoom gave nothing extra.

| Used for | Paper |
|---|---|
| MixUp | Zhang et al. (2018), *mixup: Beyond Empirical Risk Minimization* — https://arxiv.org/abs/1710.09412 |
| CutMix | Yun et al. (2019), *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features* — https://arxiv.org/abs/1905.04899 |
| ResizeMix | Qin et al. (2020), *ResizeMix: Mixing Data with Preserved Object Information and True Labels* — https://arxiv.org/abs/2012.11101 |
| RandAugment | Cubuk et al. (2020), *RandAugment* — https://arxiv.org/abs/1909.13719 |
| Zoom (scale jittering) | Simonyan & Zisserman (2015) — https://arxiv.org/abs/1409.1556 |
