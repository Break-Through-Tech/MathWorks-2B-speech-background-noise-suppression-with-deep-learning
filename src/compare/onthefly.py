"""
onthefly.py - training data for v2: brand-new (noisy, clean) mixtures every epoch.

Instead of 500 fixed training pairs, each training example is mixed when it is needed:
a random clean clip from a TRAIN speaker + a random window of a TRAIN noise recording, at a
random SNR. The model practically never sees the same mixture twice.

Balance is kept exactly like v1: example k of an epoch has
    sex        = M if k % 2 == 0 else F
    noise type = TYPES[k % 5]
so every epoch is 50/50 male/female and 20% per noise type. Within that cell the speaker is
uniform over that sex's train speakers, the noise RECORDING is uniform over that type's train
recordings (so a recording cut into many files doesn't dominate), and the SNR is uniform in
cfg["train_snr"]. Mixing uses make_pairs.mix / pick_noise_window / fit_clean, the same code
that built every val/test clip.

Example k of epoch e is generated from the seed (cfg seed, e, k), so a run is reproducible and
a resumed run continues with exactly the data it would have seen.

The dataset returns WAVEFORMS (cheap to make on CPU); stft_mag() turns a batch into the same
magnitude spectrograms as features.py, on the GPU.
"""
import csv, os, sys
from collections import defaultdict

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from make_pairs import SR, fit_clean, pick_noise_window, mix  # noqa: E402

TYPES = ["door", "fan", "munching", "squeak", "typing"]
N_FFT, HOP = 512, 128


class _Rand:
    """random.Random-compatible wrapper (pick_noise_window calls rng.randrange)."""
    def __init__(self, g):
        self.g = g

    def randrange(self, n):
        return int(self.g.integers(n))


class OnTheFlyMixer(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.n = cfg["epoch_size"]
        self.lo, self.hi = cfg["train_snr"]
        pool, ev = cfg["pool_dir"], cfg["data_dir"]

        def load_int16(path):
            x, sr = sf.read(path, dtype="int16")
            assert sr == SR, path
            return x

        # clean: sex -> speaker -> [int16 arrays]
        self.clean = {"M": defaultdict(list), "F": defaultdict(list)}
        for r in csv.DictReader(open(os.path.join(ev, "train_clean.csv"))):
            self.clean[r["sex"]][r["speaker"]].append(load_int16(os.path.join(pool, "clean", r["file"])))
        self.speakers = {s: sorted(self.clean[s]) for s in self.clean}
        # noise: type -> recording -> [int16 arrays]
        self.noise = {t: defaultdict(list) for t in TYPES}
        for r in csv.DictReader(open(os.path.join(ev, "train_noise.csv"))):
            self.noise[r["type"]][r["recording"]].append(load_int16(os.path.join(pool, "noise", r["type"], r["file"])))
        self.recordings = {t: sorted(self.noise[t]) for t in TYPES}

    def summary(self):
        s = {sex: f"{len(v)} speakers / {sum(map(len, self.clean[sex].values()))} clips" for sex, v in self.speakers.items()}
        n = {t: f"{len(self.recordings[t])} rec / {sum(map(len, self.noise[t].values()))} files" for t in TYPES}
        return f"train pool: clean {s} | noise {n} | {self.n} fresh mixtures per epoch, SNR U{self.lo, self.hi} dB"

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        epoch, k = divmod(int(key), self.n)
        g = np.random.default_rng([self.cfg["seed"], epoch, k])
        sex = "M" if k % 2 == 0 else "F"
        ntype = TYPES[k % len(TYPES)]
        spk = self.speakers[sex][g.integers(len(self.speakers[sex]))]
        clips = self.clean[sex][spk]
        clean, n_speech = fit_clean(clips[g.integers(len(clips))].astype(np.float32) / 32768.0)
        recs = self.recordings[ntype]
        while True:
            files = self.noise[ntype][recs[g.integers(len(recs))]]
            nz, _ = pick_noise_window(files[g.integers(len(files))].astype(np.float32) / 32768.0, _Rand(g), n_speech)
            if nz is not None:
                break
        noisy, clean, _ = mix(clean, n_speech, nz, float(g.uniform(self.lo, self.hi)))
        return torch.from_numpy(noisy), torch.from_numpy(clean)


class EpochSampler(Sampler):
    """Yields keys epoch * N + k, k = 0..N-1 in a shuffled order (order doesn't change the data,
    only which examples share a batch). Call set_epoch(e) before each epoch."""
    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 1

    def set_epoch(self, e):
        self.epoch = e

    def __iter__(self):
        perm = np.random.default_rng([self.seed, self.epoch, 999]).permutation(self.n)
        return iter((self.epoch * self.n + perm).tolist())

    def __len__(self):
        return self.n


_WIN = {}


def stft_mag(wav):
    """(B, samples) waveforms -> (B, 257, frames) magnitudes. Matches features.stft (librosa:
    n_fft 512, hop 128, periodic Hann, center=True with zero padding)."""
    dev = wav.device
    if dev not in _WIN:
        _WIN[dev] = torch.hann_window(N_FFT, periodic=True, device=dev)
    S = torch.stft(wav, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=_WIN[dev],
                   center=True, pad_mode="constant", return_complex=True)
    return S.abs()
