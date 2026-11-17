"""
build_pool.py - gather ALL usable clean speech + noise into one 16 kHz pool (data v2).

    python src/build_pool.py --orig_audio audio \
        --extra_noise dns-downloads/freesound_000/datasets_fullband/noise_fullband

Inputs
  --orig_audio   the team's original audio/ folder (clean/ + noise/<type>/), 48 kHz.
                 Restore it with:  git archive kevin-preprocessing audio | tar -x
  --extra_noise  flat folder(s) of DNS noise_fullband files; the type is the filename
                 prefix (door_..., fan_..., typing_..., squeak_..., munching_...).
                 Anything else (breath, dragging, mislabeled_munching, ...) is ignored.

Output  data/pool16k/
  clean/<name>.wav            16 kHz mono PCM16
  noise/<type>/<name>.wav     16 kHz mono PCM16
  clean.csv   file, speaker, sex, sentence, emotion, level, seconds
  noise.csv   file, type, recording, seconds          (recording = original Freesound
              recording a 10 s file was cut from; splits must never share a recording)

Skips digital silence and byte-identical duplicates (same rules as make_pairs.py).
Caps each noise type at --cap files, picking round-robin across recordings so the cap
keeps as many DIFFERENT recordings as possible; files the v1 dataset used are always kept.
Re-running is safe: files already converted are not redone.
"""
import argparse, csv, glob, hashlib, os, random, re, sys, time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import soxr

SR = 16_000
DEADLINE = float("inf")          # set by --max_minutes; stop cleanly and resume on the next run
TYPES = ["door", "fan", "munching", "squeak", "typing"]
# CREMA-D VideoDemographics.csv - same list as make_pairs.py (31 M / 31 F in our 62 speakers)
MALE = {1001,1005,1011,1014,1015,1016,1017,1019,1022,1023,1026,1027,1031,1032,1033,1034,
        1035,1036,1038,1039,1040,1041,1042,1044,1045,1048,1050,1051,1057,1059,1062}


def noise_type(name):
    for t in TYPES:
        if name.startswith(t + "_"):
            return t
    return None


def recording_id(name):
    """door_Freesound_validated_407212_9.wav -> 407212 ;
    munching_Freesound_validated_153524__eakoontz__eating-chips_2.wav -> 153524"""
    m = re.search(r"Freesound_validated_(.*)_\d+\.wav$", name)
    return m.group(1).split("__")[0] if m else name[:-4]


def load16k(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = soxr.resample(x, sr, SR, quality="HQ")      # = librosa.resample default (soxr_hq)
    return x.astype(np.float32)


def loudest_1s_rms(x):
    n = SR
    if len(x) <= n:
        return float(np.sqrt(np.mean(x ** 2) + 1e-12))
    return max(float(np.sqrt(np.mean(x[o:o + n] ** 2) + 1e-12)) for o in range(0, len(x) - n + 1, SR // 10))


def convert(job):
    """job = (src, dst, kind). Returns (dst, status, seconds)."""
    src, dst, kind = job
    if os.path.exists(dst):
        return dst, "ok", sf.info(dst).duration
    x = load16k(src)
    silent = (np.abs(x).max() < 1e-3) if kind == "clean" else (loudest_1s_rms(x) < 1e-3)
    if silent:
        return dst, "silent", 0.0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst + ".part.wav", np.clip(x, -1, 1), SR, subtype="PCM_16")
    os.replace(dst + ".part.wav", dst)
    return dst, "ok", len(x) / SR


_MD5 = {}


def md5(path):
    """byte hash, cached in <out>/.md5cache.csv so re-runs don't re-read every file"""
    if path not in _MD5:
        _MD5[path] = hashlib.md5(open(path, "rb").read()).hexdigest()
        if time.time() > DEADLINE:
            raise TimeoutError
    return _MD5[path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_audio", default="audio")
    ap.add_argument("--extra_noise", nargs="*", default=[])
    ap.add_argument("--out", default="data/pool16k")
    ap.add_argument("--cap", type=int, default=1500, help="max files per noise type")
    ap.add_argument("--v1_manifest", default="data/processed/manifest.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="convert at most N new files then stop (for chunked runs)")
    ap.add_argument("--max_minutes", type=float, default=0, help="stop after N minutes; re-run to continue")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    global DEADLINE
    if args.max_minutes:
        DEADLINE = time.time() + 60 * args.max_minutes
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, ".md5cache.csv")
    if os.path.exists(cache):
        _MD5.update(dict(csv.reader(open(cache))))
    try:
        build(args)
    except TimeoutError:
        print("time budget used up - run the same command again to continue", flush=True)
    finally:
        with open(cache, "w", newline="") as fh:
            csv.writer(fh).writerows(_MD5.items())


def build(args):

    # ---- collect sources (dedupe by bytes; first copy wins, original audio/ first) -------------
    seen, dupes = {}, 0
    clean_src = sorted(glob.glob(os.path.join(args.orig_audio, "clean", "*.wav")))
    noise_src = defaultdict(list)                       # type -> [paths]
    for t in TYPES:
        noise_src[t] += sorted(glob.glob(os.path.join(args.orig_audio, "noise", t, "*.wav")))
    for d in args.extra_noise:
        for f in sorted(glob.glob(os.path.join(d, "*.wav"))):
            t = noise_type(os.path.basename(f))
            if t:
                noise_src[t].append(f)

    def unique(paths):
        nonlocal dupes
        out, names = [], set()
        for p in paths:
            n = os.path.basename(p)
            if n in names:                               # same file name from two sources
                continue
            h = md5(p)
            if h in seen:
                dupes += 1
                continue
            seen[h] = p; names.add(n); out.append(p)
        return out

    clean_src = unique(clean_src)
    v1_noise = set()
    if os.path.exists(args.v1_manifest):
        v1_noise = {r["noise_src"] for r in csv.DictReader(open(args.v1_manifest))}

    # ---- cap each noise type, round-robin over recordings, v1 files always kept ---------------
    rng = random.Random(args.seed)
    chosen = {}
    for t in TYPES:
        files = unique(noise_src[t])
        keep = [f for f in files if os.path.basename(f) in v1_noise]
        rest = [f for f in files if os.path.basename(f) not in v1_noise]
        by_rec = defaultdict(list)
        for f in rest:
            by_rec[recording_id(os.path.basename(f))].append(f)
        recs = sorted(by_rec); rng.shuffle(recs)
        for r in recs:
            rng.shuffle(by_rec[r])
        i = 0
        while len(keep) < args.cap and any(by_rec[r] for r in recs):
            r = recs[i % len(recs)]
            if by_rec[r]:
                keep.append(by_rec[r].pop())
            i += 1
        chosen[t] = sorted(keep, key=os.path.basename)
        print(f"{t:9s} {len(files):5d} unique files -> keeping {len(chosen[t]):5d}", flush=True)
    print(f"clean     {len(clean_src):5d} unique files   ({dupes} byte-identical duplicates dropped)", flush=True)

    jobs = [(f, os.path.join(args.out, "clean", os.path.basename(f)), "clean") for f in clean_src]
    for t in TYPES:
        jobs += [(f, os.path.join(args.out, "noise", t, os.path.basename(f)), "noise") for f in chosen[t]]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(jobs)} files in pool, {len(todo)} to convert now", flush=True)
    with Pool(args.workers) as p:
        for k, _ in enumerate(p.imap_unordered(convert, todo, chunksize=8), 1):
            if k % 500 == 0:
                print(f"  converted {k}/{len(todo)}", flush=True)
            if time.time() > DEADLINE:
                p.terminate()
                raise TimeoutError
    if any(not os.path.exists(j[1]) for j in jobs) and args.limit:
        print("not finished yet - run the same command again", flush=True)
        return

    # ---- write the CSVs from what is on disk (silent files simply never got written) ----------
    results = [convert(j) if os.path.exists(j[1]) else (j[1], "missing", 0) for j in jobs]
    ok = {d: s for d, st, s in results if st == "ok"}
    with open(os.path.join(args.out, "clean.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "speaker", "sex", "sentence", "emotion", "level", "seconds"])
        for src, dst, kind in jobs:
            if kind == "clean" and dst in ok:
                n = os.path.basename(dst); spk, sent, emo, lvl = n[:-4].split("_")[:4]
                w.writerow([n, spk, "M" if int(spk) in MALE else "F", sent, emo, lvl, round(ok[dst], 3)])
    with open(os.path.join(args.out, "noise.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "type", "recording", "seconds"])
        for src, dst, kind in jobs:
            if kind == "noise" and dst in ok:
                n = os.path.basename(dst)
                w.writerow([n, os.path.basename(os.path.dirname(dst)), recording_id(n), round(ok[dst], 3)])
    print(f"wrote {args.out}/clean.csv and noise.csv ({len(ok)} files, "
          f"{len(jobs) - len(ok)} skipped as silent/missing)")


if __name__ == "__main__":
    main()
