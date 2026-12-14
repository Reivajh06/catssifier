# Catssifier — What the benchmark taught me

> Personal notes on `fsi_benchmark`: 5 models × 3 classification tasks × {10, 20} epochs.
> Not part of the deliverable — written to make sense of the results.

![Benchmark results](benchmark.png)

---

## TL;DR

| Takeaway | Evidence |
|---|---|
| **Breeds are far harder than species.** | Same scratch CNN: **84.2 %** on species vs **28.6 %** on cat breeds. |
| **Transfer learning is the real fix.** | ResNet18 jumps cat breeds from ~30 % to **85–89 %** with the same data. |
| **Fine-tuning > freezing**, by a few points. | 85–89 % vs 78–80 % on cats; ~98.5 % both on species. |
| **More data helps, even a little.** | Merged cats beat plain cats for every model that actually trained. |
| **Dropout pays off late.** | Worse or equal at 10 epochs, better at 20 on all three tasks. |
| **The deeper scratch CNN didn't fail on capacity — it failed to start.** | Loss frozen at ln(12); a one-batch test shows it *can* learn. |

---

## 0. How the benchmark is set up

Everything is declared in [`reivajh06/benchmark_run.py`](../../reivajh06/benchmark_run.py) and executed by
`benchmark()` in [`reivajh06/benchmark.py`](../../reivajh06/benchmark.py) (entry point: `main.py`).

```python
benchmark(_MODELS, _EPOCHS_RUNS, _CLASSIFICATIONS, name="fsi_benchmark")
```

It is a full grid: **every model × every task × every epoch budget**, each run trained from a fresh copy
of the untrained model (5 × 3 × 2 = **30 runs**).

### What is varied

| Parameter | Values | Defined in |
|---|---|---|
| `_MODELS` | `scratch_conv_maxpool`, `scratch_multi_conv_maxpool`, `scratch_conv_maxpool_dropout`, `resnet18_frozen`, `resnet18_fine_tuned` | `benchmark_run.py` |
| `_CLASSIFICATIONS` | `cats`, `merged_cats`, `species` (`dogs`, `merged_dogs` exist in `BENCHMARK_FULL` but weren't run) | `benchmark_run.py` |
| `_EPOCHS_RUNS` | `10`, `20` — two independent runs, not one run checkpointed at 10 | `benchmark_run.py` |

### The models

| Model | Architecture |
|---|---|
| `scratch_conv_maxpool` | 5 × [Conv 3×3 → ReLU → MaxPool 2×2] with 32 → 64 → 128 → 256 → 512 channels, then Flatten → Linear(256) → ReLU → Linear(classes) |
| `scratch_multi_conv_maxpool` | Same, but **two** convs per block (10 conv layers) |
| `scratch_conv_maxpool_dropout` | `scratch_conv_maxpool` with Dropout(0.5) after Flatten |
| `resnet18_frozen` | ImageNet ResNet18 backbone with `requires_grad=False`; only the new Linear(512 → classes) trains |
| `resnet18_fine_tuned` | Same backbone, every layer trains |

The final `Linear(→ classes)` isn't written by hand: `.classes(class_names)` reads the class list of
each task's dataset and sizes the output layer to fit, so one model definition serves 2-class and 12-class tasks.

### What is fixed

| Setting | Value | Where |
|---|---|---|
| Image size | 224 × 224 | `dataset.py` |
| Train augmentation | RandomResizedCrop, horizontal flip, ±15° rotation, colour jitter, random erasing | `TRAIN_TRANSFORM` |
| Normalization | mean 0.5 / std 0.5 per channel | `TRAIN_TRANSFORM`, `TEST_TRANSFORM` |
| Batch size | 64 (train and test) | `prepare_*_dataset` |
| Validation | 20 % of the Oxford `trainval` split, seed 42, test-time transforms | `split_validation` |
| Test set | Oxford `test` split (identical for `cats` and `merged_cats`) | `dataset.py` |
| Optimizer / loss | Adam / CrossEntropy | `model_evaluation.train` |
| Learning rate | **1e-4** if `freeze is False` (fine-tuned ResNet), otherwise **1e-3** | `_epoch_run` in `benchmark.py` |
| Score | Test accuracy at the end of the run | `_epoch_run` |
| Winner | Highest test accuracy per family (`cat` covers both `cats` and `merged_cats`) | `_update_best_models` |

---

## 1. Where it started: "my scratch models are bad"

The project began as a **cat-breed classifier** on Oxford-IIIT Pet. Every scratch architecture I tried
landed at low accuracy, and my first suspicion was the models themselves — plain conv blocks with
max-pooling felt too simple.

So instead of only changing the model, I changed the **question**: the dataset also has dog-breed and
species labels. Training the same models on those labels separates *"my model is bad"* from
*"this task is hard"*.

![Cat training samples](cats/train_samples.png)

## 2. Why breeds are hard

Three things stack up against breed classification:

1. **The differences are subtle.** Species differ in obvious, global ways (face shape, ears, size).
   Breeds of the same species often differ in a single cue — coat length, a colour-point pattern, eye shape.
2. **More classes.** 12 cat breeds (25 for dogs) instead of 2 species. Random guessing drops from 50 % to ~8 %.
3. **Very little data per class.** ~100 training images per breed (~1,200 for cats, ~2,500 for dogs).
   That's not enough for a small network to discover those subtle cues by itself.

The benchmark makes this concrete with a single model, `scratch_conv_maxpool`:

| Task | Classes | Random guess | Always predict biggest class | `scratch_conv_maxpool` (best) |
|---|---|---|---|---|
| Species | 2 | 50 % | **67.8 %** (dogs) | **84.2 %** |
| Cat breeds | 12 | 8.3 % | 8.5 % | **28.6 %** |

> [!IMPORTANT]
> Raw accuracies across tasks aren't directly comparable. The fair reading is *lift over the trivial
> baseline*: on species the model is **~16 points** above "always say dog"; on breeds it's **~20 points**
> above chance. Both are modest — the species number just *looks* better because its floor is much higher.

### The breed confusions are the ones a human would make

Even the best model's mistakes line up with breeds that genuinely look alike:

![ResNet18 fine-tuned confusion matrix on cats](cats/resnet18_fine_tuned/epochs_10/confusion_matrix.png)

| Actual | Mistaken for | Why it makes sense |
|---|---|---|
| Ragdoll | **Birman** (19 %) | Both long-haired colour-point cats with blue eyes; the classic pair. |
| Persian | Ragdoll / Maine Coon (~10 % each) | Long, fluffy coats dominate the image. |
| Birman | Ragdoll / Siamese (10 % each) | Same colour-point pattern. |
| British Shorthair | Russian Blue (9 %) | Grey, short, dense coat. |
| Egyptian Mau | Bengal (9 %) | Spotted coats. |

Meanwhile **Sphynx (97 %)** and **Bombay (97 %)** are nearly perfect — hairless and solid-black are
unmistakable. This is the "breeds share features" argument, made visible.

## 3. Two ways out: more data, or someone else's data

### More data: the merged dataset

Downloading hundreds of extra images per breed would bloat the project, so I only added a modest set
of external cat images (`merged_cats`). Duplicates — including any overlap with the Oxford train/test
images — were dropped, and **the test set is the same Oxford test set**, so the comparison with `cats` is fair.

| Model (best of 10/20 epochs) | cats | merged_cats | Δ |
|---|---|---|---|
| scratch_conv_maxpool | 28.6 % | 40.7 % | **+12.1** |
| scratch_conv_maxpool_dropout | 32.5 % | 43.7 % | **+11.2** |
| resnet18_frozen | 78.5 % | 80.4 % | +1.9 |
| resnet18_fine_tuned | 85.5 % | 88.8 % | +3.4 |

Scratch models gain the most: they start from nothing, so every extra image matters. ResNet gains less
because it already "knows" what fur, eyes and ears look like.

> [!NOTE]
> Terminology: this is **adding data**, not *data augmentation*. In deep learning, "augmentation" usually
> means synthetic variations of existing images (the random crops, flips, rotations and colour jitter
> already in `TRAIN_TRANSFORM`).

### Someone else's data: transfer learning

ResNet18 was pretrained on ImageNet (~1.2 M images), so it starts with features that already describe
animals. Two variants:

- **Frozen** — the whole pretrained backbone is locked; only the new final linear layer is trained.
  Cheap and safe, but the features can't adapt to "Birman vs Ragdoll".
- **Fine-tuned** — every layer trains, with a **10× smaller learning rate** (`1e-4` vs `1e-3`) so the
  pretrained weights are nudged instead of overwritten.

![Benchmark winners](benchmark_winners.png)

| Task | Best scratch | ResNet18 frozen | ResNet18 fine-tuned |
|---|---|---|---|
| Species | 84.4 % | 98.1 % | **98.6 %** |
| Cat breeds | 32.5 % | 78.5 % | **85.5 %** |
| Merged cats | 43.7 % | 80.4 % | **88.8 %** |

On species the backbone barely needs to adapt (frozen ≈ fine-tuned). On breeds, letting the features
adapt is worth **~7–8 points** — the subtle cues aren't exactly what ImageNet taught it.

ResNet34 is supported by the project but left out: ResNet18 already shows the jump, and the benchmark
was long enough.

## 4. Dropout: regularization that pays off late

Dropout randomly zeroes a fraction of activations (here 50 %, before the classifier) **during training
only**. Every step trains a slightly different sub-network, so no single neuron can rely on a specific
partner — the network is pushed towards features that are useful on their own rather than memorizing images.
At test time dropout is **off**: the full network is used.

| Task | Epochs | no dropout | dropout |
|---|---|---|---|
| Cats | 10 → 20 | 26.0 → 28.6 % | 27.2 → **32.5 %** |
| Merged cats | 10 → 20 | 36.5 → 40.7 % | 30.9 → **43.7 %** |
| Species | 10 → 20 | 78.5 → 84.2 % | 76.0 → **84.4 %** |

The pattern is consistent: **dropout is worse or equal early, better late**. That's the real cost of
dropout — not that it "switches off good parts" at prediction time (it doesn't), but that training
becomes noisier and **slower to converge**, so it needs more epochs to pay off.

Does it reduce memorization? Moderately. On cats at 20 epochs:

| Model | Train acc | Validation acc | Gap |
|---|---|---|---|
| scratch_conv_maxpool | 53.4 % | 30.8 % | 22.6 |
| scratch_conv_maxpool_dropout | 49.8 % | 32.1 % | **17.8** |

Lower training accuracy, higher validation accuracy, smaller gap — the signature of less overfitting.
With one run per configuration it's suggestive rather than proven.

## 5. The model that didn't learn: `scratch_multi_conv_maxpool`

This is a deeper version of the scratch CNN — two convolutions per block, 10 conv layers in total.
It scored **8.45 %** on cat breeds and **67.76 %** on species. Both numbers are traps:

- **8.45 % = 100 / 1,183** — exactly the share of one breed in the test set.
- **67.76 % = 2,486 / 3,669** — exactly the share of dogs in the test set.

In other words, it predicts **one constant class**. Its loss confirms it: it sits at **2.485 = ln(12)**,
which is precisely the loss of a model that assigns equal probability to all 12 breeds.

![Flat loss of the deeper scratch CNN](cats/scratch_multi_conv_maxpool/epochs_20/loss_curves.png)

### Is it broken? A one-batch overfit test

The quickest sanity check for any network: can it **memorize a single fixed batch** of 64 images? A
healthy network should hit 100 % almost immediately. If it can't, the problem is optimization, not data.

| Model | Gradient at 1st conv | Loss every 50 steps | Final |
|---|---|---|---|
| scratch_conv_maxpool (control) | 1.8e-3 | 2.48 → **0.00** | 100 % |
| multi-conv, seed 0 | 1.1e-5 | 2.50 · 2.31 · 0.28 · 0.01 · 0 | 100 % |
| multi-conv, seed 1 | 2.4e-5 | 2.49 · 0.05 · 0 | 100 % |
| multi-conv, seed 2 | 1.5e-5 | 2.49 · 2.37 · 1.20 · 0 | 100 % |

Two conclusions:

1. **It can learn** — every seed memorized the batch. The architecture isn't wrong for the domain.
2. **The gradient reaching its first layer is ~100× weaker** than in the shallower model. This is the
   **vanishing gradient** problem: the signal shrinks as it travels back through many plain layers, so
   the network spends a long time on the starting plateau before it moves.

A cats epoch is only ~15 batches, so 10–20 epochs is just 150–300 *varied, augmented* steps — usually
not enough to escape. Fittingly, the single run that *did* learn (**26.6 %** on merged cats at 10 epochs)
had more data, hence more steps per epoch.

> [!TIP]
> Fixing this (normalization layers, residual connections) is out of scope for this project. Worth
> knowing for later: ResNet's skip connections were invented for exactly this problem — part of why
> the winning model trains so easily.

## 6. Conclusions

1. **Breed classification is genuinely hard for small scratch models**: subtle visual differences,
   12+ classes and ~100 images per class. Species classification is easier because the differences are
   global and obvious — but even there a scratch model only clears the "always say dog" baseline by ~16 points.
2. **More data helps**, and helps scratch models most (+11–12 points from a modest merged set).
3. **Transfer learning dominates.** Starting from ImageNet features, ResNet18 reaches 85–89 % on breeds
   and 98.6 % on species. Fine-tuning with a small learning rate beats freezing when the task needs
   finer features than the pretrained ones.
4. **Dropout trades early speed for later generalization.**
5. **Depth without help hurts trainability.** A deeper plain CNN usually got stuck at the starting
   plateau; it wasn't the wrong shape, it just couldn't get the gradient signal to its first layers.

## 7. Caveats (read the numbers with these in mind)

- **One run per configuration.** On the ~1,183-image cat test set, 1 point ≈ 12 images. Differences
  under ~2 points (e.g. ResNet fine-tuned 85.5 % at 10 epochs vs 84.7 % at 20) are noise, not trends.
- **The winner was chosen by test accuracy.** That makes 88.8 % slightly optimistic. It doesn't change
  *which* model wins — the margin is large — but a strict setup picks on validation and reports test once.
- **ResNet input normalization** uses `(0.5, 0.5, 0.5)` rather than the ImageNet statistics it was
  pretrained with. Fine-tuning mostly absorbs this; the frozen variant may be slightly understated.
- **Dog breeds** were explored during development but are not part of this benchmark run.

## 8. Where the winning models are

`benchmark()` returns the winners in memory and draws `benchmark_winners.png`, but it does **not**
copy them to a separate folder. They stay in their run folders like every other run:

```
benchmarks/fsi_benchmark/<task>/<model>/
├── <model>.json                     ← architecture (+ class names), one per model and task
└── epochs_<N>/
    ├── <model> [EPOCH=<N>].pt       ← trained weights (state_dict)
    ├── metrics.json                 ← per-epoch history + test metrics
    └── loss / accuracy / confusion / mistakes PNGs
```

| Winner | Test acc. | Architecture | Weights |
|---|---|---|---|
| **Cat breeds** — ResNet18 fine-tuned, merged cats, 20 epochs | 88.84 % | [`merged_cats/resnet18_fine_tuned/resnet18_fine_tuned.json`](merged_cats/resnet18_fine_tuned/resnet18_fine_tuned.json) | `merged_cats/resnet18_fine_tuned/epochs_20/resnet18_fine_tuned [EPOCH=20].pt` |
| **Species** — ResNet18 fine-tuned, 20 epochs | 98.61 % | [`species/resnet18_fine_tuned/resnet18_fine_tuned.json`](species/resnet18_fine_tuned/resnet18_fine_tuned.json) | `species/resnet18_fine_tuned/epochs_20/resnet18_fine_tuned [EPOCH=20].pt` |

> [!NOTE]
> Since the architecture and the weights live in different folders, a winner is loaded with
> `load_model_architecture` + `load_model_parameters` (run from `reivajh06/`):
>
> ```python
> from model_saving import load_model_architecture, load_model_parameters
>
> run = "../benchmarks/fsi_benchmark/merged_cats/resnet18_fine_tuned"
> model = load_model_architecture("resnet18_fine_tuned.json", run, device="cuda")
> model = load_model_parameters(model, "resnet18_fine_tuned [EPOCH=20].pt", f"{run}/epochs_20", device="cuda")
> ```
