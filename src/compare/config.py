"""
config.py - the ONE set of training settings every model in the comparison uses.

Our CA asked us to keep hyperparameters identical across DNN / CNN / LSTM so the
comparison is fair. Only the network architecture changes between runs. Anything
you change here changes it for all three models.

Choices follow Neha's list from the 10/13 meeting:
  optimizer   Adam, base LR 1e-3 (inside her 1e-4 .. 1e-3 range)
  LR schedule halve the LR when val loss stalls for 3 epochs
  batch size  8 (inside her 4 .. 48 range; fits CPU / free Colab)
  epochs      up to 60, with early stopping on validation loss (patience 8)
  loss        MSE on power-compressed magnitudes. Her cross-entropy / Dice / IoU
              suggestions are for classification and segmentation; we predict a
              continuous mask, so a regression loss is the right kind.
"""

SHARED = dict(
    # data (made by src/make_pairs.py + src/features.py)
    feat_dir="data/processed/features",
    data_dir="data/processed",
    runs_dir="runs/compare",          # checkpoints + per-run outputs (git-ignored)
    sr=16000,

    # training recipe - identical for every model
    optimizer="adam",
    lr=1e-3,
    lr_decay_factor=0.5,
    lr_decay_patience=3,
    batch_size=8,
    max_epochs=60,
    early_stop_patience=8,
    grad_clip=5.0,
    loss="compressed_mse",           # MSE on |X|^0.3
    compress_power=0.3,
    mask_floor=0.0,                   # lowest value the mask may take (0 = can fully mute a bin)
    seed=42,
    num_train_clips=500,              # all 500, per the CA
)


# Data v2 (src/build_pool.py -> src/make_eval_v2.py): use with  train.py --data v2
# Same recipe as SHARED; only the data changes. Training mixtures are made fresh every epoch
# (src/compare/onthefly.py); val/test are 300 fixed clips each from held-out speakers and
# held-out noise recordings. Every run is also scored on the original 50-clip v1 test set.
V2 = dict(
    data="v2",
    pool_dir="data/pool16k",             # 16 kHz clean + noise files
    data_dir="data/eval_v2",             # val/test wavs + manifest + train_clean/train_noise lists
    feat_dir="data/eval_v2/features",    # val/test spectrograms
    legacy_data_dir="data/processed",    # v1 test set (from compare_data.zip) for the before/after check
    legacy_feat_dir="data/processed/features",
    epoch_size=4000,                     # fresh training mixtures per epoch (v1: the same 500 every epoch)
    train_snr=(-5.0, 15.0),              # training SNR drawn uniformly (val/test keep -5/0/5/10/15)
    num_workers=2,                       # CPU processes making mixtures (Colab has 2 cores)
)
