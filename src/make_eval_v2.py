"""
make_eval_v2.py - split the 16 kHz pool (src/build_pool.py) into train / val / test (data v2).

    python src/make_eval_v2.py

What it makes
  data/eval_v2/{val,test}/{noisy,clean,noise}/<pair_id>.wav   FIXED mixtures, 300 per split
  data/eval_v2/manifest.csv                                    one row per val/test mixture
  data/eval_v2/train_clean.csv, train_noise.csv                the TRAINING pool: the clips the
                                                               on-the-fly mixer may draw from
  data/eval_v2/features/{val,test}.npz                         STFT magnitudes, same format as v1

Rules (so val/test numbers are honest)
  * speakers:   same held-out speakers as v1 (6 val, 6 test, 3 M + 3 F each); 50 train speakers
  * noise:      split by ORIGINAL RECORDING, not by file - 10 s files cut from one recording
                never end up on both sides. v1 split by file, and 19 recordings used in v1 test
                were also in v1 train; here every v1 val/test recording is kept out of train,
                so the old 50-clip test set stays a clean check for models trained on v2.
  * balance:    300 = 6 x 50, and the rotation below repeats every 50 clips, so every
                sex x noise type x SNR cell has exactly 6 clips, and each speaker gives 50 clips
  * mixing:     the exact same functions as v1 (make_pairs.mix / pick_noise_window / fit_clean)
"""
import argparse, csv, os, random, sys
from collections import defaultdict

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_pairs import SR, CLIP_LEN, SNR_LEVELS, TEST_SPK, VAL_SPK, fit_clean, pick_noise_window, mix  # noqa: E402
from build_pool import recording_id  # noqa: E402

TYPES = ["door", "fan", "munching", "squeak", "typing"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/pool16k")
    ap.add_argument("--out", default="data/eval_v2")
    ap.add_argument("--v1_manifest", default="data/processed/manifest.csv")
    ap.add_argument("--n_eval", type=int, default=300, help="mixtures per val / test split (multiple of 300)")
    ap.add_argument("--eval_recordings", type=int, default=60,
                    help="held-out recordings per noise type per split (fewer if the type is small)")
    ap.add_argument("--min_train_frac", type=float, default=0.7,
                    help="always leave at least this share of a type's recordings for training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_features", action="store_true")
    args = ap.parse_args()

    clean = list(csv.DictReader(open(os.path.join(args.pool, "clean.csv"))))
    noise = list(csv.DictReader(open(os.path.join(args.pool, "noise.csv"))))

    # ---------------- speakers ----------------
    def spk_split(s):
        s = int(s)
        return "test" if s in TEST_SPK else "val" if s in VAL_SPK else "train"
    clean_by = {"train": [], "val": [], "test": []}
    for r in clean:
        clean_by[spk_split(r["speaker"])].append(r)

    # ---------------- noise recordings ----------------
    v1 = list(csv.DictReader(open(args.v1_manifest))) if os.path.exists(args.v1_manifest) else []
    forced = defaultdict(dict)                        # type -> recording -> split it must go to
    for r in v1:
        if r["split"] in ("val", "test"):
            rec = recording_id(r["noise_src"])
            # a recording in both v1 val and v1 test goes to test (the stricter one)
            if forced[r["noise_type"]].get(rec) != "test":
                forced[r["noise_type"]][rec] = r["split"]
    noise_split, rec_split = {}, {}
    for t in TYPES:
        rng = random.Random(f"{args.seed}-noise-{t}")
        recs = sorted({r["recording"] for r in noise if r["type"] == t})
        n_eval = min(args.eval_recordings, int(len(recs) * (1 - args.min_train_frac) / 2))
        assign = {k: v for k, v in forced[t].items() if k in recs}
        free = [k for k in recs if k not in assign]
        rng.shuffle(free)
        for split in ("test", "val"):
            need = n_eval - sum(1 for v in assign.values() if v == split)
            for _ in range(max(0, need)):
                assign[free.pop()] = split
        for k in free:
            assign[k] = "train"
        for k, v in assign.items():
            rec_split[(t, k)] = v
    for r in noise:
        noise_split[r["file"]] = rec_split[(r["type"], r["recording"])]

    noise_by = {s: defaultdict(list) for s in ("train", "val", "test")}
    for r in noise:
        noise_by[noise_split[r["file"]]][r["type"]].append(r)

    print("split    speakers  clean clips | noise files (recordings) per type")
    for s in ("train", "val", "test"):
        spk = sorted({r["speaker"] for r in clean_by[s]})
        sexes = {r["speaker"]: r["sex"] for r in clean_by[s]}
        nm = sum(1 for v in sexes.values() if v == "M")
        per = "  ".join(f"{t} {len(noise_by[s][t])} ({len({r['recording'] for r in noise_by[s][t]})})" for t in TYPES)
        print(f"{s:6s} {len(spk):3d} ({nm}M/{len(spk) - nm}F) {len(clean_by[s]):6d} | {per}")

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("train_clean.csv", clean_by["train"]),
                       ("train_noise.csv", [r for t in TYPES for r in noise_by["train"][t]])):
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---------------- fixed val / test mixtures ----------------
    def load(path):
        x, sr = sf.read(path, dtype="float32")
        assert sr == SR, path
        return x

    rows = []
    for split in ("val", "test"):
        rng = random.Random(f"{args.seed}-mix-{split}")
        # speakers by sex, each speaker's clips shuffled; j-th clip of a sex -> speaker j % n
        spk = defaultdict(lambda: defaultdict(list))
        for r in clean_by[split]:
            spk[r["sex"]][r["speaker"]].append(r)
        pools = {}
        for sex in ("M", "F"):
            ids = sorted(spk[sex]); rng.shuffle(ids)
            for k in ids:
                rng.shuffle(spk[sex][k])
            pools[sex] = [spk[sex][k] for k in ids]
        # noise: one file per recording first (round-robin), so 60 clips use as many recordings as possible
        npools = {}
        for t in TYPES:
            by_rec = defaultdict(list)
            for r in noise_by[split][t]:
                by_rec[r["recording"]].append(r)
            recs = sorted(by_rec); rng.shuffle(recs)
            for k in recs:
                rng.shuffle(by_rec[k])
            order, depth = [], 0
            while len(order) < len(noise_by[split][t]):
                order += [by_rec[k][depth] for k in recs if depth < len(by_rec[k])]
                depth += 1
            npools[t] = order
        ncount = defaultdict(int)
        for sub in ("noisy", "clean", "noise"):
            os.makedirs(os.path.join(args.out, split, sub), exist_ok=True)
        for i in range(args.n_eval):
            sex = "M" if i % 2 == 0 else "F"
            ntype = TYPES[i % len(TYPES)]
            snr = SNR_LEVELS[(i // len(TYPES)) % len(SNR_LEVELS)]
            j = i // 2
            sp = pools[sex][j % len(pools[sex])]
            cr = sp[(j // len(pools[sex])) % len(sp)]
            clean_x, n_speech = fit_clean(load(os.path.join(args.pool, "clean", cr["file"])))
            while True:                                  # next noise file (reused only if the pool runs out)
                nr = npools[ntype][ncount[ntype] % len(npools[ntype])]
                ncount[ntype] += 1
                nx, off = pick_noise_window(load(os.path.join(args.pool, "noise", ntype, nr["file"])), rng, n_speech)
                if nx is not None:
                    break
            noisy, c, n = mix(clean_x, n_speech, nx, snr)
            pid = f"{split}_{i:04d}"
            for sub, x in (("noisy", noisy), ("clean", c), ("noise", n)):
                sf.write(os.path.join(args.out, split, sub, pid + ".wav"), x, SR, subtype="FLOAT")
            rows.append(dict(pair_id=pid, split=split, speaker=cr["speaker"], sex=sex, sentence=cr["sentence"],
                             emotion=cr["emotion"], clean_src=cr["file"], noise_type=ntype, noise_src=nr["file"],
                             noise_recording=nr["recording"], noise_offset_s=round(off / SR, 3), snr_db=snr,
                             speech_samples=n_speech))
        reused = {t: max(0, ncount[t] - len(npools[t])) for t in TYPES}
        print(f"{split}: {args.n_eval} mixtures written; noise files reused (different window): {reused}")

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # ---------------- leak checks ----------------
    tr_spk = {r["speaker"] for r in clean_by["train"]}
    tr_rec = {(r["type"], r["recording"]) for t in TYPES for r in noise_by["train"][t]}
    for r in rows:
        assert r["speaker"] not in tr_spk, r
        assert (r["noise_type"], r["noise_recording"]) not in tr_rec, r
    for r in v1:
        if r["split"] in ("val", "test"):
            assert r["speaker"] not in tr_spk
            assert (r["noise_type"], recording_id(r["noise_src"])) not in tr_rec, r
    print("leak checks passed: no val/test speaker or noise recording (v2 or v1) is in the training pool")

    if not args.no_features:
        from features import stft
        os.makedirs(os.path.join(args.out, "features"), exist_ok=True)
        for split in ("val", "test"):
            ids = [r["pair_id"] for r in rows if r["split"] == split]
            nm = np.stack([np.abs(stft(load(os.path.join(args.out, split, "noisy", p + ".wav")))) for p in ids])
            cm = np.stack([np.abs(stft(load(os.path.join(args.out, split, "clean", p + ".wav")))) for p in ids])
            np.savez(os.path.join(args.out, "features", f"{split}.npz"), noisy_mag=nm, clean_mag=cm, pair_id=np.array(ids))
            print(f"features/{split}.npz {nm.shape}")


if __name__ == "__main__":
    main()
