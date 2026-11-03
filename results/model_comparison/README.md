# Model comparison results: DNN vs CNN vs LSTM

**Setup** (per the CA, 10/13): all three models were trained on all 500 training clips with an identical recipe (`src/compare/config.py`: Adam at LR 1e-3, batch size 8, up to 60 epochs with early stopping, the same loss and the same input/output). The winner was chosen on the **validation** set (SNR must improve, then highest PESQ). The **test** set (6 unseen speakers, unseen noise files) is the final check. Code and how to rerun are in `src/compare/README.md`.

## Headline (test set, noisy → denoised)

| model | params | SNR (dB) | clips with worse SNR | PESQ | STOI |
|---|---|---|---|---|---|
| DNN | 1.14M | 4.66 → 7.12 (**+2.5**) | 34% | 1.67 → 1.59 (**−0.08**) | 0.744 → 0.608 |
| **CNN (U-Net)** ✅ | 0.30M | 4.66 → 10.96 (**+6.3**) | 14% | 1.67 → 2.06 (**+0.39**) | 0.744 → 0.735 |
| LSTM | 1.12M | 4.66 → 8.59 (**+3.9**) | 34% | 1.67 → 2.00 (**+0.33**) | 0.744 → 0.722 |

The CNN won on validation (SNR +8.4 dB, PESQ 1.63 → 2.38) and also came out best on test, with the smallest model of the three. Full tables by noise type and SNR level are in `comparison.md`.

![by SNR level](comparison_by_snr_level.png)

## What we learned

1. **CNN > LSTM > DNN.** Treating the spectrogram as an image (the CNN) beat reading it frame by frame (the LSTM), and both beat the no-context DNN. The CNN improved SNR and PESQ for **every** noise type.
2. **The CA's "SNR can't get worse" rule.** The noisiest clips (−5 dB) gain the most: +15 dB for the CNN. On the cleanest clips (15 dB input) every model still removes a little too much: the CNN loses 0.8 dB, the LSTM 2.9 dB and the DNN 4.7 dB. That is over-suppression: the mask mutes bits of real speech along with the noise. The first tuning run (below) targets this with a mask floor.
3. **The DNN overfits to the validation speakers.** It looked fine on validation (+6.3 dB, PESQ +0.45) but fell apart on test speakers, with lower PESQ and much lower STOI. With only 6 speakers each in val and test, a single hard speaker (test speaker 1004) can swing the averages. Treat differences of a few hundredths of PESQ as noise.
4. **STOI stayed about flat for the CNN** (0.744 → 0.735) and the LSTM. That is much better than the 100-clip LSTM prototype (0.744 → 0.692), so more data fixed most of the intelligibility drop.
5. **Cost.** The CNN took about 3.5 h to train on a 2-core CPU, against about 9 min each for the DNN and LSTM. On a Colab GPU it should take minutes. The LSTM is still the natural pick if we go for the real-time streaming stretch goal, because it never looks ahead.

## Files

- `comparison.md` / `comparison.csv` / `*.png`: the side-by-side table and charts (`python src/compare/compare.py`)
- `<model>/config.json`: every setting used, parameter count, best epoch and training time
- `<model>/history.csv`: training and validation loss per epoch
- `<model>/{val,test}_summary.json`: averages overall, by noise type and by input SNR level
- `<model>/{val,test}_per_clip.csv`: scores for every clip
- `<model>/denoised_wavs/`: the first 5 test clips after denoising. Compare them with `data/processed/test/noisy` and `/clean`.

## Tuning round 1: mask floor (`tuning_cnn.md`)

`cnn_floor0.1` is the same CNN and recipe with one change: the mask can never go below 0.1, so no frequency bin is muted by more than 20 dB. This was aimed at the over-suppression on clean clips.

| | val PESQ | test SNR change | test PESQ | test STOI | test SNR change on 15 dB clips |
|---|---|---|---|---|---|
| cnn (floor 0) | **2.384** | +6.30 dB | 1.67 → 2.06 | 0.744 → 0.735 | −0.78 dB |
| cnn_floor0.1 | 2.357 | **+6.39 dB** | 1.67 → **2.20** | 0.744 → **0.751** | **+0.17 dB** |

- **On test, the floor helps clearly.** PESQ gains 0.53 instead of 0.39, STOI now goes up instead of down, and the average SNR improves at every input level, so the CA's rule is met even on the cleanest clips. The cost is a little less cleanup on the very noisiest clips (+13.7 dB instead of +15.4 dB at −5 dB input).
- **On validation it is a near-tie.** It is 0.03 PESQ lower, which is within the noise you'd expect with only 6 validation speakers, so our pre-set rule technically keeps floor 0.
- **Recommendation:** use floor 0.1 as the default going forward, but confirm it before calling it final. The cleanest check is cross-validation over speakers, or a larger validation split, ideally on a Colab GPU.

## Round 2: CNN+LSTM (CRN), added 11/3 (`comparison_5runs.md`)

This is the same recipe and the same data, with a conv encoder → LSTM → conv decoder (`src/compare/models.py`, about 1.7M parameters, about 1.7 h on CPU).

| | val SNR change | val PESQ | test SNR change | test PESQ | test STOI |
|---|---|---|---|---|---|
| U-Net (cnn) | +8.4 dB | 2.38 | **+6.3 dB** | 1.67 → 2.06 | 0.744 → 0.735 |
| U-Net, mask floor 0.1 | +8.3 dB | 2.36 | **+6.4 dB** | 1.67 → **2.20** | 0.744 → **0.751** |
| **CRN (CNN+LSTM)** | **+7.3 dB** | **2.51** | +4.2 dB | 1.67 → 1.95 | 0.744 → 0.706 |

**The CRN is the best model on validation by a wide margin, but only third on test.** Our pre-set rule (pick on validation) would choose it, and the test set says that would be a mistake.

PESQ gain per speaker shows why:

| run | val speakers (6) | test speakers (6) |
|---|---|---|
| U-Net | +0.60 to +0.84 | +0.22 to +0.88 |
| U-Net, floor 0.1 | +0.61 to +0.85 | **+0.39 to +0.71** |
| CRN | +0.70 to +1.05 | **−0.11** to +0.88 |

- **Every model finds the 6 validation speakers easier than the 6 test speakers.** The CRN, the most flexible model, gains the most on validation and generalizes worst. It actually makes PESQ slightly worse for two test speakers (1003 and 1004).
- **The U-Net with a mask floor is the most consistent across new speakers.** It has the smallest val→test drop and no test speaker below +0.39 PESQ. That makes it the strongest candidate so far.
- **Main lesson: 6 validation speakers are too few to choose a model reliably.** This also affects Optuna, which optimizes for those same 6 speakers. Its best settings should therefore be confirmed on test, and ideally with cross-validation over speakers, before being called final.

## Next

- **Pick models with cross-validation over speakers**, not one fixed set of 6. For example, 5 folds of about 12 speakers on a Colab GPU, applied to the top candidates (U-Net with floor 0.1, CRN, and the Optuna best).
- Batch size (8 → 16) and LR, as the CA suggested, preferably on a Colab GPU, where the CNN trains in minutes instead of hours.
