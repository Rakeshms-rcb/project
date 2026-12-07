# v9.4 - memory, speed and robustness

## Fixed
* **Out-of-memory crash during ViT.** ViT-B/16 (SWAG weights) runs at 384 px, but extraction used a fixed
  batch of 128 with 4 loader workers for every model; on a CPU that needs several GB and the OS killed
  the process. Batch size now scales with the model's input size (CPU: ResNet 32, ViT 10; GPU: 128 / 43),
  workers are capped at 2, and memory is released between models.
* **Lost progress.** Features were saved only after a whole model finished. They are now checkpointed every
  10,000 images (`LEAKGUARD_CHUNK`); a crash or Ctrl-C resumes where it stopped.
* **Candidate pairs page** shows the raw image files next to the processed rendering (table + inspector).

## Faster (results unchanged)
* Pixel descriptor vectorised (2.6x, bit-identical output, verified on 204 images).
* Feature caches written uncompressed (zlib on GB-sized matrices took minutes).
* The sweep fits logistic regression / kNN once instead of once per seed (identical results).
* Test suite: 2m55s -> ~2m.

## Optional switches (all off by default; defaults reproduce the paper setup)
| Variable | Effect |
|---|---|
| `LEAKGUARD_VIT_RES=224` | ViT-B/16 at 224 px (standard weights), ~3x less compute. Cached as `vit_224.npz`. |
| `LEAKGUARD_FLIP=0` | Skip the flipped-image pass (2x faster; mirrored copies are then not matched by that model). |
| `LEAKGUARD_TRAIN_PER_CLASS`, `LEAKGUARD_TEST_PER_CLASS` | Class-balanced cap (CIFAR-10/100, COCO, ImageNet, medical). Test cap also applies to val. |
| `LEAKGUARD_BATCH`, `LEAKGUARD_WORKERS` | Override batch size / loader workers. |
| `LEAKGUARD_CHUNK` | Checkpoint interval in images (default 10000). |

Quick run (about 7,000 CIFAR-10 images):

    LEAKGUARD_TRAIN_PER_CLASS=500 LEAKGUARD_TEST_PER_CLASS=100 LEAKGUARD_VIT_RES=224 LEAKGUARD_FLIP=0 python web/server.py

Changing a cap re-prepares the dataset folder (downloaded source files are kept); unset the variables to
return to the full dataset.
