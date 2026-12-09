# Speech Background Noise Suppression with Deep Learning

A U-Net that removes everyday background noise (door, fan, munching, squeak, typing) from speech. Built by team **MathWorks 2B** for the Break Through Tech AI Studio (Fall 2026), with MathWorks as the host company.

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Anshu Anjna   | @anshuanjna | 100-clip CNN prototype and CNN vs. LSTM comparison (`cnn-model` branch)            |
| Nikolas Huffmon   | @NikHuffmon     | Downloaded the DNS speech and noise data, repository setup and cleanup  |
| Yuki Li      | @yukil-30  | U-Net implementation and hyperparameter experiments (`unet-train-eval` branch); the shared U-Net follows her architecture |
| Kevin Lu      | @kevinlukaixing      | Preprocessing and validation pipeline, shared model comparison (DNN / LSTM / U-Net / CNN+LSTM), mask-floor and Optuna tuning, data v2 (on-the-fly mixing, leak-free splits), final model training  |
| Dheshnaa Madasamy      | @Dheshnaa    | Model evaluation, performance analysis, results interpretation           |
| Eman Mubarik      | @emanxmubarik    | Model evaluation, performance analysis, results interpretation           |
| Sophia Xu      | @sophiaaxu   | LSTM prototype and the first results write-up template (`lstm-model` branch)           |

---

## 🎯 **Project Highlights**

- Built a **U-Net convolutional neural network** (303,713 parameters, a 1.2 MB checkpoint) that predicts a time-frequency mask to remove background noise from speech spectrograms. It was chosen over a DNN, an LSTM and a CNN+LSTM in a comparison where every model used the same data and training recipe.
- On **300 test clips from speakers and noise recordings the model never trained on**, it cut the noise by **7 dB** (SNR 4.6 → 11.6 dB), raised speech quality (**PESQ 1.61 → 2.16**) and slightly improved intelligibility (**STOI 0.743 → 0.766**). That meets MathWorks' requirement that SNR and PESQ both improve over the noisy input.
- Built a reproducible, leak-free data pipeline from the Microsoft DNS Challenge dataset. It includes balanced, speaker-disjoint splits, **fresh noisy mixtures every training epoch** (instead of 500 fixed clips), and automated validation of every stage. Along the way we **caught and fixed a train/test leak** (19 noise recordings in both splits).
- Kept the model lightweight enough to train on a **free Google Colab T4 GPU** (about 1 minute per epoch), following MathWorks' guidance for this challenge.

---

## 👩🏽‍💻 **Setup and Installation**

### 1. Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/MathWorks-2B-speech-background-noise-suppression-with-deep-learning.git
cd MathWorks-2B-speech-background-noise-suppression-with-deep-learning
```

`main` has the complete pipeline and final model code. The other branches hold earlier stages and teammates' prototypes:

| Branch | What's on it |
|---|---|
| `main` | **The complete pipeline:** preprocessing, model comparison, tuning, data v2 and the final training notebook |
| `kevin-data-v2` | Where data v2 and the final model were developed (now merged into `main`) |
| `kevin-crn-optuna` | An earlier stage of the same pipeline (CNN+LSTM model and Optuna tuning) |
| `kevin-preprocessing` | The original preprocessing work, including the raw `audio/` folder (48 kHz source files) |
| `lstm-model` | Sophia's LSTM prototype (`src/train_lstm.py`, 100 training clips) |
| `cnn-model` | Anshu's CNN prototype (`Cnn_model/`, 100 training clips) |
| `unet-train-eval` | Yuki's U-Net and its hyperparameter experiments (`src/cnn/`, `notebooks/cnn_denoise.ipynb`) |

### 2. Install dependencies (Python 3.10+)

```bash
pip install -r requirements.txt soxr optuna
```

`soxr` is used for resampling in `src/build_pool.py`, and `optuna` for tuning in `src/compare/tune.py`. Training the U-Net on a CPU is slow (about 3.5 hours for one 500-clip run), so use a GPU (Colab T4 or better) for anything beyond smoke tests.

### 3. Get the data

The audio is too large for git (see `.gitignore`). There are two ways to get it:

- **Fastest:** download the prepared zips from the `MathWorks2B_Dataset` Google Drive folder used for Colab training (ask the team for the link) and unzip them into the repo root:
  - `compare_data.zip` for the original 500/50/50 dataset (`data/processed/`)
  - `data_v2_part1of4.zip` … `data_v2_part4of4.zip` for the 16 kHz pool and the 300-clip val/test sets (`data/pool16k/`, `data/eval_v2/`)

  The same folder holds the final checkpoint at `runs_v2/cnn_v2_floor0.1/best.pt`.
- **Rebuild from the raw audio.** This is deterministic with `--seed 42`:

```bash
git archive kevin-preprocessing audio | tar -x   # restores audio/: 5,060 speech + 1,200 noise files (48 kHz)

# v1: the original 500 / 50 / 50 dataset
python src/make_pairs.py      # -> data/processed/{train,val,test}/{noisy,clean,noise}/*.wav + manifest.csv
python src/features.py        # -> data/processed/features/{train,val,test}.npz (STFT magnitudes)
python src/validate.py        # PASS/FAIL checks on every stage; should end with "0 failed"
python src/check_data.py      # noisy baseline and ideal-mask ceiling scores

# v2: larger pool + 300-clip val/test (needs the DNS Freesound noise archive in dns-downloads/)
python src/build_pool.py --orig_audio audio --extra_noise dns-downloads/freesound_000/datasets_fullband/noise_fullband
python src/make_eval_v2.py    # -> data/eval_v2/ (300 val + 300 test mixtures, training pool lists)
```

### 4. Train and evaluate

```bash
# Model comparison on v1 data: same recipe for every model (src/compare/config.py)
python src/compare/train.py --model dnn
python src/compare/train.py --model lstm
python src/compare/train.py --model cnn                                              # U-Net
python src/compare/train.py --model crn                                              # CNN+LSTM
python src/compare/train.py --model cnn --run_name cnn_floor0.1 --set mask_floor=0.1
python src/compare/compare.py --runs dnn cnn lstm crn cnn_floor0.1 --out comparison_5runs

# Final model: U-Net, mask floor 0.1, trained on data v2
python src/compare/train.py --model cnn --data v2 --run_name cnn_v2_floor0.1 --set mask_floor=0.1 batch_size=16
```

Each run keeps its best-validation checkpoint in `runs/compare/<run>/` and scores it on validation and test. Results (config, loss curves, per-clip scores, sample denoised wavs) go to `results/model_comparison/<run>/`. On Colab, [`notebooks/train_v2_colab.ipynb`](notebooks/train_v2_colab.ipynb) runs the final training end to end, and [`notebooks/optuna_tuning_colab.ipynb`](notebooks/optuna_tuning_colab.ipynb) runs the Optuna search. More detail: [`src/README.md`](src/README.md) (data) and [`src/compare/README.md`](src/compare/README.md) (models).

---

## 🏗️ **Project Overview**

**Break Through Tech AI Studio.** This project is our team's AI Studio challenge for Fall 2026: an industry-sponsored machine learning project carried out over three monthly milestones (data pipeline in September, model design and training in October, and evaluation and delivery in November). It was guided by a Challenge Advisor from the host company and an AI Studio coach.

**Host company and objective.** [MathWorks](https://www.mathworks.com/) (makers of MATLAB and Simulink) asked us to build and validate a deep learning model that suppresses background noise in speech, using the Microsoft DNS Challenge dataset. The scope, set with our Challenge Advisor, was:
- a **specific subset of noise types** (we chose door, fan, munching, squeak and typing) rather than general-purpose denoising;
- a **lightweight CNN or RNN** in Python (we used PyTorch) that trains on free-tier resources;
- success measured as a **clear improvement over the noisy input**: PESQ (quality) and STOI (intelligibility), plus the rule that **SNR must never get worse** than the input.

**Why it matters.** Background noise makes speech harder to hear and understand. This proof of concept is a building block for:
- **hearing aids and assistive listening**, the application MathWorks highlighted;
- **online meetings**, where typing, chewing, doors and fans are exactly the noises we target;
- **captioning and transcription**, which make fewer errors on cleaner audio.

---

## 📊 **Data Exploration**

### Dataset

| | Details |
|---|---|
| **Source** | [Microsoft DNS (Deep Noise Suppression) Challenge](https://github.com/microsoft/DNS-Challenge): raw clean speech and noise clips, not pre-mixed pairs |
| **Clean speech** | The DNS emotional-speech set, drawn from CREMA-D: **5,060 clips from 62 actors (31 male, 31 female)**, short acted sentences, 48 kHz mono 16-bit WAV. This is every CREMA-D speaker DNS includes (62 of CREMA-D's 91). |
| **Noise** | Freesound clips from DNS in our 5 categories. v1: 1,200 files (300 door, fan and typing; 150 munching and squeak). v2 adds one DNS Freesound archive, for **5,178 files from 2,339 original recordings**. |
| **What we built from it** | v1: 600 fixed mixtures (500 train / 50 val / 50 test). v2: 300 val + 300 test fixed mixtures, plus a training pool of 4,070 clean clips and 3,594 noise files mixed on the fly. |

### Preprocessing

1. **Cleaned:** removed silent files and byte-identical duplicates. Checked every file is readable, mono and 16-bit.
2. **Standardized:** resampled to **16 kHz** (required by wideband PESQ). Every clip is exactly **3.0 s** (most CREMA-D clips are 3 s or shorter; longer ones are center-trimmed, shorter ones padded). Speech normalized to **−25 dBFS**, the DNS Challenge's own target.
3. **Mixed:** noise scaled to an exact SNR, measured over the speech: **−5, 0, 5, 10 and 15 dB** for val/test, and any value from −5 to 15 dB for v2 training. The noise window is chosen so the noise actually overlaps the speech. If a mix would clip, the clean, noise and noisy signals are scaled down together, so noisy = clean + noise exactly.
4. **Split fairly:** train / val / test use different speakers (50 / 6 / 6, with val and test 3 male + 3 female). In v2 the noise is held out **by original recording**, not just by file. Every split is balanced across sex, noise type and SNR level.
5. **Features:** STFT with a 512-sample Hann window (32 ms) and 128-sample hop (8 ms), giving **257 frequency bins × 376 frames** per clip. The models take log(1 + magnitude), standardized.
6. **Validated:** [`src/validate.py`](src/validate.py) runs PASS/FAIL checks on every stage, from source audio through mixing to spectrograms.

![Noisy vs. clean spectrograms of three test clips](figures/spectrograms_test.png)

*Noisy (top) and clean (bottom) spectrograms of three test clips. Noise shows up as vertical streaks (door, typing) or a steady haze (fan).*

### Insights from exploring the data

- **A hidden leak.** v1 split the noise by file, but DNS noise files are 10-second cuts of longer Freesound recordings. **19 recordings appeared in both v1 train and v1 test.** v2 splits by recording and keeps every v1 val/test recording out of training.
- **The noisy baseline differs a lot by noise type.** On the v2 test set, typing sounds worst (PESQ 1.38) and fan is the least intelligible (STOI 0.69), because its steady broadband hum overlaps the speech frequencies.
- **There's a lot of headroom.** An ideal mask computed from the true clean speech (`check_data.py`) reaches **PESQ 3.81 / STOI 0.94** on the v1 test set. That's the ceiling for any model that, like ours, reuses the noisy phase.
- **Only 6 speakers per evaluation split.** Single speakers can swing the averages, which shaped how we selected models (see Results).

### Challenges and assumptions

- The mixtures are **synthetic**: real recordings would add reverberation and microphone effects.
- The speech is **acted emotional speech** (CREMA-D), so some clips are shouted, whispered or very short.
- We **reuse the noisy phase** when converting back to audio, which caps the achievable quality (the ceiling above).

---

## 🧠 **Model Development**

### Approach

Every model reads the same noisy log-magnitude spectrogram and outputs a **mask**: one value from 0 to 1 for each time-frequency cell, saying how much of it to keep. The mask is multiplied with the noisy spectrogram, and the noisy phase is reused to turn the result back into audio with an inverse STFT.

We trained every model from scratch. Pretrained denoisers such as DeepFilterNet were trained on DNS data that very likely includes our test speakers and noise clips, so their scores on our test set wouldn't be trustworthy.

### Models compared ([`src/compare/models.py`](src/compare/models.py))

| Model | How it reads the spectrogram | Parameters |
|---|---|---|
| **DNN** | Fully connected; each frame plus 4 neighbors on each side. The baseline from MathWorks' own denoising example. | 1.14M |
| **LSTM** | Two layers × 256 units, reading left to right with memory. Could run in real time. | 1.12M |
| **U-Net (CNN)** | Treats the spectrogram as an image: 3 encoder stages (16 → 32 → 64 channels), a bottleneck and 3 decoder stages with skip connections | **0.30M** |
| **CNN+LSTM (CRN)** | Conv encoder that shrinks frequency, an LSTM over time, and a conv decoder with skips | 1.74M |

Before this comparison, teammates built 100-clip prototypes (scored on the same 50 test clips): Sophia's LSTM (PESQ 1.67 → 1.75) and Anshu's dilated CNN (PESQ 1.67 → 1.94, with about 38K parameters). The CNN's lead over the LSTM is what led us to the U-Net, which MathWorks also recommended.

### Training setup ([`src/compare/config.py`](src/compare/config.py))

Following our Challenge Advisor's guidance, **every model used the same recipe** so the comparison is fair:
- **Optimizer:** Adam at learning rate 1e-3, halved when validation loss stalls for 3 epochs. Batch size 8, gradient clipping at 5, seed 42.
- **Training length:** up to 60 epochs, with early stopping after 8 epochs without improvement on validation loss.
- **Loss:** MSE on power-compressed magnitudes (|X|^0.3), so quiet speech still counts.
- **Data:** v1, 500 training / 50 validation / 50 test clips.
- **Selection rule:** the winner is picked on **validation only** (SNR must improve, then highest PESQ). The test set is used once, as the final check.

### Tuning the winner

1. **Mask floor 0.1.** The mask can never go below 0.1, so no frequency is muted by more than 20 dB. This stopped the U-Net from erasing real speech on clean clips.
2. **Optuna Bayesian search** ([`src/compare/tune.py`](src/compare/tune.py)), as our Challenge Advisor suggested. It searches learning rate, batch size, mask floor, channels and dropout, scored on validation only. It was set up and started on Colab, but no completed results were saved, so it isn't part of the reported numbers.
3. **Data v2: fresh mixtures every epoch** ([`src/compare/onthefly.py`](src/compare/onthefly.py)). Each epoch draws **4,000 new noisy mixtures** from the 50 training speakers and held-out-safe noise recordings, instead of reusing the same 500. The final run used batch size 16 on a Colab T4, at about 1 minute per epoch.

Yuki's separate U-Net experiments (`unet-train-eval`) varied learning rate, channels, dropout and mask vs. direct mapping. Her validation-selected model (32 channels) scored PESQ 2.22 / STOI 0.757 on the v1 test set. Her dropout 0.2 run scored higher on test (PESQ 2.32 / STOI 0.765), but it wasn't the pick on validation, and on 50 clips these differences are within measurement noise.

---

## 📈 **Results & Key Findings**

### Final model: U-Net, mask floor 0.1, trained on data v2

**300 test clips** with 6 speakers and noise recordings never seen in training. SNR here is waveform SNR; the teammates' prototype write-ups report spectrogram SNR, which comes out about 0.5–1 dB higher on the same audio.

| Metric | Noisy input | Our model | Change |
|---|---|---|---|
| **SNR** (how much louder speech is than noise) | 4.6 dB | **11.6 dB** | **+7.0 dB** |
| **PESQ** (perceived quality, 1–4.5) | 1.61 | **2.16** | **+0.55** |
| **STOI** (intelligibility, 0–1) | 0.743 | **0.766** | +0.023 |

![Final model results by input noise level](figures/final_results_by_snr_level.png)

| Input SNR | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB |
|---|---|---|---|---|---|
| Noise removed (dB) | **+12.5** | +10.1 | +7.9 | +4.0 | +0.3 |
| PESQ | 1.14 → 1.49 | 1.29 → 1.78 | 1.51 → 2.19 | 1.79 → 2.52 | 2.33 → 2.85 |
| STOI | 0.593 → 0.645 | 0.675 → 0.717 | 0.748 → 0.774 | 0.821 → 0.833 | 0.877 → 0.861 |

| Noise type | Door | Fan | Munching | Squeak | Typing |
|---|---|---|---|---|---|
| Noise removed (dB) | +7.6 | +5.6 | **+8.8** | +6.3 | +6.5 |
| PESQ | 1.77 → 2.34 | 1.59 → 2.10 | 1.78 → **2.46** | 1.54 → 1.98 | 1.38 → 1.93 |

![Noisy input, model output and clean target spectrograms](figures/before_after_spectrograms.png)

*Typing, munching and fan clips from the test set. The model removes most of the key-click streaks and fan haze while keeping the speech harmonics.*

### Model comparison: original 50-clip test set, same recipe for every model

| Model | SNR out | PESQ | STOI | Clips made noisier |
|---|---|---|---|---|
| Noisy input | 4.7 dB | 1.67 | 0.744 | — |
| DNN | 7.1 dB | 1.59 | 0.608 | 34% |
| LSTM | 8.6 dB | 2.00 | 0.722 | 34% |
| CNN+LSTM | 8.9 dB | 1.95 | 0.706 | 28% |
| **U-Net** | **11.0 dB** | **2.06** | **0.735** | 14% |
| U-Net + mask floor 0.1 | 11.1 dB | 2.20 | 0.751 | 18% |
| **U-Net + mask floor + data v2 (final)** | **11.8 dB** | **2.26** | **0.763** | **8%** |

![PESQ gains from each tuning step](figures/tuning_staircase_pesq.png)

Full per-run tables (by noise type and by SNR level, per clip) are in [`results/model_comparison/`](results/model_comparison/README.md).

**Listen to it:** each run in `results/model_comparison/<run>/denoised_wavs/` saves its denoised versions of the first 5 test clips (one per noise type). Compare them with the same clips in `data/processed/test/noisy/` and `data/processed/test/clean/`.

### Key findings

1. **The U-Net won, and it was the smallest model.** Reading the spectrogram as an image lets its filters catch noise shapes across time and frequency at once (a door slam is a vertical streak, a fan is a steady band). Its skip connections also keep the fine detail of speech.
2. **A small change in how the model behaves mattered as much as the architecture.** The mask floor added +0.14 PESQ and fixed the model making clean clips noisier.
3. **More varied data helped every model.** The LSTM improved from 100 to 500 training clips (PESQ 1.75 → 2.00). For the U-Net, fresh mixtures every epoch cut the clips made noisier from 18% to 8%, and the model went from overfitting (training loss far below validation loss) to being limited by its size.
4. **Removing noise doesn't automatically make speech clearer.** SNR rose 7 dB, but STOI only rose by 0.023, against a ceiling of 0.94. On already-clean input (15 dB), STOI drops slightly and about half of those clips get slightly noisier.
5. **Validation speakers can mislead.** The CNN+LSTM was clearly best on the 6 validation speakers (PESQ 2.51) but only third on new test speakers. This is why we report test results once and moved to 300-clip evaluation sets.

### Fairness check

The test set has 3 male and 3 female speakers. The final model helps both, but male speakers gain more: PESQ +0.62 vs +0.49, SNR +7.8 vs +6.1 dB, STOI +0.039 vs +0.007. Most of the gap comes from one male speaker (+0.80 PESQ). With only 3 speakers per group we can't tell a real sex effect from individual voices, so this should be rechecked with more speakers.

---

## 🚀 **Next Steps**

**Limitations**
- Only 5 noise types, mixed synthetically into acted speech from 62 speakers; it isn't yet tested on real-world recordings.
- Intelligibility (STOI) barely improves, and the model slightly degrades audio that was already clean.
- The U-Net looks at the whole 3-second clip at once, so it can't run live as it is.
- The noisy phase is reused, which caps quality (ideal-mask ceiling PESQ 3.81).

**With more time, we would:**
- **Train a bigger U-Net.** With data v2 the model is limited by its size, not by data. A 32-channel version (~1.2M parameters) is ready to run in cell 9 of `train_v2_colab.ipynb`.
- **Optimize for clarity, not just noise removal:** a complex or phase-aware mask, and a loss closer to PESQ/STOI (e.g. SI-SDR or a multi-resolution STFT loss).
- **Build a real-time version** (the MathWorks stretch goal), such as a causal U-Net with an LSTM in the middle.
- **Test robustness** on more noise types (cafeteria, music, wind) and real recordings.
- **Select models with cross-validation over speakers**, and finish the Optuna search on the v2 data.

---

## 📝 **License**

No license has been selected yet. It will be chosen together with our Challenge Advisor at MathWorks. The audio data keeps its original licenses (Microsoft DNS Challenge, CREMA-D and Freesound).

---

## 📄 **References**

- Reddy et al., [ICASSP 2021 Deep Noise Suppression Challenge](https://arxiv.org/abs/2009.06122), and the [DNS Challenge repository](https://github.com/microsoft/DNS-Challenge)
- Cao et al., "CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset," *IEEE Transactions on Affective Computing*, 2014
- Ronneberger, Fischer & Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015
- ITU-T [P.862.2](https://www.itu.int/rec/T-REC-P.862.2) (wideband PESQ), via the [`pesq`](https://pypi.org/project/pesq/) package
- Taal et al., "An Algorithm for Intelligibility Prediction of Time–Frequency Weighted Noisy Speech" (STOI), *IEEE TASLP*, 2011, via [`pystoi`](https://github.com/mpariente/pystoi)
- MathWorks, [Denoise Speech Using Deep Learning Networks](https://www.mathworks.com/help/deeplearning/ug/denoise-speech-using-deep-learning-networks.html)
- [Optuna](https://optuna.org/) hyperparameter optimization framework

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor **Neha Sardesai (MathWorks)** for her guidance on scope, evaluation and model choices, to our AI Studio coach **Bhavya Gopal**, and to **Break Through Tech** for making this project possible.
