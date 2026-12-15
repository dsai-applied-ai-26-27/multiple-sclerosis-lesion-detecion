  # Stage 1: Swin UNETR

Swin UNETR is the second of the two stage-1 models (the first is nnU-Net). I wanted a model that works
differently from nnU-Net, so that the two make different mistakes and an ensemble of them can help.
Swin UNETR uses a transformer (Swin) as its encoder and a CNN as its decoder, so it looks at a patch in a
different way than nnU-Net's purely convolutional network. I used the MONAI version of the model.

## Code

```
notebooks/
├── scripts_stage1/swin/
│   ├── _common.py                 makes the shared code in src_stage1 importable
│   ├── 08_train_swin_unetr.py     training of the 5 folds
│   └── 09_predict_swin_unetr.py   out-of-fold and test predictions
└── src_stage1/
    └── mslesion/swin.py           model, pretrained encoder, transforms, sliding-window prediction
```

All scripts are run from the repository root and read `notebooks/configs_stage1/config.yaml`
(section `swin`). They need the outputs of the data preparation (scripts 00–02). Swin UNETR uses exactly
the same patient-grouped folds (`splits.json`) as nnU-Net, so the two models can be compared scan by scan
and combined later.

## The model

- **Swin UNETR** with feature size 48, about 62 million parameters, three input channels (FLAIR, T1, T2)
  and two outputs (background and lesion).
- **Pretrained encoder.** The encoder starts from MONAI's self-supervised Swin weights, which were
  pre-trained on about 5,000 CT scans without labels. Those weights expect one input channel, so the
  first layer was expanded to three channels (the weights are copied and divided by three). All 126 encoder
  tensors are loaded. With only 53 training patients, starting from pretrained weights matters, because
  transformers usually need a lot of data.
- **Patches of 96 × 96 × 96 voxels**, the size the pretrained weights were made for.

## 08: training

Each fold is trained as follows:

| Setting | Value |
|---|---|
| Input | FLAIR, T1 and T2, z-score normalised inside the brain, per scan and channel |
| Patches | 2 random 96³ patches per scan, 2 of every 3 centred on a lesion |
| Batch | 2 scans × 2 patches = 4 patches per step |
| Loss | Dice + cross-entropy |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-5, gradient clipping at 12 |
| Schedule | 50 warm-up epochs, then cosine decay to zero |
| Epochs | 3333 |
| Augmentation | flips on all three axes, small rotations (up to about 15°) and scaling (±10%), intensity scaling and shifting |
| Precision | bfloat16, with gradient checkpointing to save GPU memory |

**Why 3333 epochs.** I gave Swin the same amount of training as nnU-Net, so that the comparison is fair.
nnU-Net sees 1000 epochs × 250 steps × 2 patches = 500,000 patches. One Swin epoch goes once over the
~75 training scans of a fold with 2 patches each, so about 150 patches, and 500,000 / 150 ≈ 3333 epochs.
Transformers also tend to learn more slowly than CNNs, so I did not want to cut the training short.

**Validation during training.** Every 10 epochs, the model predicts the whole held-out scans of its fold
(sliding window, threshold 0.5, no test-time augmentation). The script logs the Dice and the lesion F1,
with the same lesion rules as the final evaluation. The best checkpoint (`best.pt`) is saved too, but
only for reference: see 09.

**Restarts.** Our server was shut down several times, mostly at night. The script saves `last.pt` after
every epoch, so `--resume` continues exactly where a fold stopped, and no epoch is trained twice.

```bash
nohup python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 > swin_fold0.out 2>&1 &
# after a restart:
nohup python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 --resume > swin_fold0.out 2>&1 &
# quick test (2 epochs on 4 scans):
python notebooks/scripts_stage1/swin/08_train_swin_unetr.py --folds 0 --debug
```

Patches are cut in the main process (`loader_workers: 0`), because helper processes need shared memory
(`/dev/shm`), and on our server that memory is only 64 MB. The same problem affected nnU-Net (see
`nnunet.md`).

## 09: predictions

The predictions are made in the same way as for nnU-Net, so the two models can be compared and combined:

- **Out-of-fold (OOF):** every training scan is predicted by the one fold model that did not see it.
- **Test:** every test scan is predicted by all five fold models, and their probabilities are averaged.

Both use a sliding window (overlap 0.5, Gaussian weighting) and mirror test-time augmentation with all
8 flip combinations, as nnU-Net does. Each scan is saved as a mask (`.nii.gz`, threshold 0.5) and a
probability map (`_prob.npz`).

**I used the last epoch (`last.pt`), not the best one.** `best.pt` is chosen by its score on the held-out
fold, so predicting that same fold with it would make the out-of-fold scores look slightly better than
they are. The last epoch is also what nnU-Net uses, so both models are treated the same way.

```bash
python notebooks/scripts_stage1/swin/09_predict_swin_unetr.py            # OOF + test
python notebooks/scripts_stage1/swin/09_predict_swin_unetr.py --only oof
```
