# 実測ログ — スライド断定数値の出どころ

**ルール**：スライドの断定的な数値・観察 callout は、このログにあるものだけ。
新しい主張はまず `tools/` で測ってここに記録し、それから本文に書く。

### Moons data and the NumPy networks (nn-logistic, nn-multilayer, nn-deep)

Data: `data/moons.csv`, written once by `tools/make_moons_data.py` (`make_moons(n_samples=200, noise=0.1, random_state=42)` rounded to 3 decimals; 100 points per class; x1 from -1.226 to 2.143, x2 from -0.632 to 1.233). The decks read this file, so the numbers below belong to the rounded data.

The decks write a network as a list of layers, one dict per layer whose `W` has one row per node and the bias b as its last column; one data point is passed as a 1-D array and each layer appends the 1 that b multiplies. The training slides start from fixed values written in the code: hidden rows (1.0, 0.1, 0.5), (1.0, 0.1, -0.5), (0.1, 1.0, 0.5), (0.1, 1.0, -0.5), that is two nearly vertical lines at x1 ≈ -0.5 and 0.5 and two nearly horizontal lines at x2 ≈ -0.5 and 0.5; in nn-deep the second hidden layer passes the first one's outputs on (identity, b 0); output weights 0, so every run starts at p = 0.5.

Printed output of the decks' own cells, saved by `tools/freeze_cells.py <deck>.qmd --write` (the Loss is the mean of the per-point Loss accumulated during the epoch, display only):

- **nn-logistic, one neuron, one data point per update** (w = 0 with b as its last element, lr 0.5, data in file order): epoch 1 → 0.3633, 10 → **0.3086** (flat from epoch 3; the boundary figure is a straight line)
- **nn-multilayer, 2-4-1, one data point per update** (the fixed start, lr 0.1, data in file order): epoch 1 → 0.4269, 10 → 0.1997, 50 → **0.0454**
- **nn-deep, 2-4-4-1, one data point per update** (the fixed start, lr 0.1): epoch 1 → 0.4490, 10 → 0.0312, 50 → **0.0003**
- **nn-deep, 2-4-4-1, mini-batches of 20 taken in data order** (slide `peek-deep-minibatch-train`: the same start, lr 0.1, 10 updates per epoch): epoch 1 → 0.6589, 10 → 0.3123, 50 → **0.2328**

Measured by `tools/measure_nn_moons.py` (same code as the decks):

- **One neuron** (nn-logistic, one pass over the 200 points in file order): the mean Loss over all data after each update goes from 0.6325 after the first update to 0.2962 after the 200th, with its highest value 0.7428 after update 3, and rises in 88 of the 199 steps (the callout: lower overall, up and down from update to update). After 10 epochs: mean Loss 0.2900, accuracy 87.5%.
- **Two layers, the deck's start** (nn-multilayer): accuracy 97.5% after 50 epochs, and the boundary figure bends.
  - Tweak slide, every hidden b set to 0 (all four lines through the origin): Loss 0.4444 / 0.3192 / 0.3158 after epochs 1 / 10 / 50, accuracy 88.0%. The checkpoint asks about the shape of the boundary and states no result.
  - Four lines through the origin (nearly vertical, nearly horizontal, the two diagonals) with output weights 0 end at Loss 0.3196 and 89.0%, the level of one neuron; with output weights +1, -1, +1, -1 at 0.3194 and 89.0%. No hidden node of that start has z ≤ 0 on every point, before or after training (checked once with a throwaway script: each node is active on 55% to 84% of the points), so the stall is not a dead node. With one hidden layer the boundary bends only on the nodes' lines; the decks' start puts the lines across the data. That start is checked on `data/moons.csv` only.
  - Random starts (every weight and every b N(0, 1) from `default_rng(seed)`, otherwise the deck's code), accuracy after 50 epochs, seeds 0 to 9:

    | width | seed 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 2 | 86.5% | 87.5% | 87.5% | 86.5% | 87.0% | 89.5% | 89.5% | 50.0% | 50.0% | 89.5% |
    | 4 | 88.0% | 89.0% | 88.0% | 100.0% | 100.0% | 100.0% | 99.5% | 88.5% | 100.0% | 100.0% |
    | 16 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

    With width 4 and seed 0, two of the four hidden nodes have z ≤ 0 on every point after training (one of them from the start); with seed 1 none does and the run still stalls near 89% (throwaway script). No slide states these rates.
- **The hidden figure cells of nn-multilayer** keep their own two-layer code (weights N(0, 1), b 0, `default_rng(seed)`, one data point per update in file order, lr 0.1, 50 epochs):
  - 16 hidden nodes without an activation function (seed 0, figure `frz-stacked-linear`): 86.0%, a straight boundary like one neuron's.
  - Width and seed:

    | width | seed 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 2 | 86.5% | 86.5% | 87.0% | 86.5% | 86.5% | 87.5% | 89.5% | 89.5% | 89.5% | 86.5% |
    | 4 | 87.5% | 88.5% | 99.0% | 100.0% | 99.5% | 100.0% | 99.5% | 89.5% | 89.5% | 91.0% |
    | 16 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

    The figure `frz-width-boundaries` shows width 2 with seed 6, width 4 with seed 3 and width 16 with seed 0: the seeds were picked so that each panel shows the boundary bending where it crosses the node lines (width 2 with seed 0 ends at a single straight line). No slide says that a given width is enough.
- **Three layers** (nn-deep):
  - `backward` against a numerical derivative of every entry of every `W` (2-4-4-1 with random weights N(0, 1) from `default_rng(0)`, the first data point, step 1e-6): the largest difference is 1.58e-07. The deck's start is not used for this check: its second layer passes the first one's outputs on, so a node whose input is 0 has z exactly 0, on the kink of ReLU, where a numerical derivative and `backward` (slope 0 there) need not agree.
  - The deck's start reaches 100.0% after 50 epochs.
  - Figure `frz-node-lines` draws, for the network the student cells trained, where the weighted sum of each node is 0: straight lines in layer 1, polylines in layer 2. This holds for any weights (the weighted sum of a layer-2 node is a different linear expression in each region the layer-1 lines cut), so the slide title does not depend on the run.
  - Practice problem of nn-deep: the layer v → 2 ReLU(v) − 4 ReLU(v − 1) applied 1, 2, 3, 4 times to x in [−0.5, 2.5] gives 1, 2, 4, 8 peaks of height 2 (counted once on 300,001 points with a throwaway script; no training, no randomness). The 解答例 cell draws the first three at render, and its table states 1, 2, 4.
  - Slide `peek-deep-segments` of nn-deep (hand-picked weights, no training, no randomness): every hidden layer has three nodes, two of which fold the value u they receive (ReLU(u), ReLU(u − 1), passed on as 2 ReLU(u) − 4 ReLU(u − 1)) while one passes x2 on; the output's weighted sum is x2 − u/2 − 0.25. On x1 in [0, 2] the decision boundary has 2, 4, 8, 16, 32 straight segments with 1, 2, 3, 4, 5 hidden layers (3, 6, 9, 12, 15 nodes), always between x2 = 0.25 and 1.25 (counted once with a throwaway script from the slopes of the boundary on 16,385 points of x1, after checking that the weighted sum is x2 minus a function of x1). The slide draws 1 to 4 hidden layers at render.
- **Data stacked in columns, last section of nn-deep** (the 1 that b multiplies appended as a row, gradient `delta @ H.T / N`):
  - The stacked gradient on all 200 points against the mean of the 200 one-data-point gradients (the deck's start with output weights 1, so that every layer gets a nonzero delta): the largest difference is 3.33e-16, so the stacked code computes the mean of the per-data gradients.
  - Mini-batches of 20 in data order from the deck's start, lr 0.1, 50 epochs: accuracy 89.0% (the Loss values are the deck's printout above). The slide keeps lr 0.1 and 50 epochs, the settings of the one-data-point slide, so that only the batch changes. It states no comparison of batch sizes or learning rates.
- **Exercise 2 of nn-deep** (handed in): with the output weights of the deck's start (all 0) every hidden delta is 0, so the exercise sets them to 1; it was checked that the deltas are then nonzero and finite for ReLU and for σ. Its results are not logged, because the repository is public.

`tools/explorer_export.py` trains the explorer's own sample of a wide hidden layer, 2-16-1 with its own two-layer code (weights N(0, 1) from `default_rng(0)`, b 0, one data point per update in data order, lr 0.1), not the network of the training slide (snapshots after 0, 1, 10, 50, 100, 500, 1000, 2000, 5000 and 10000 updates: Loss 2.4682, 1.7993, 0.7668, 0.4896, 0.3963, 0.1874, 0.1529, 0.0522, 0.0120, 0.0043; accuracy 48.5%, 45.5%, 40.5%, 72.5%, 85.0%, 92.5%, 94.0%, 99.0%, 100.0%, 100.0%).

### MNIST in NumPy (mnist-project)

Recipe: 784-128-10 as the decks' list of layers (each `W` with b as its last column), ReLU, softmax + cross entropy, `make_nn([784, 128, 10])` (`default_rng(0)`, weights N(0, 2 / inputs), b 0), lr 0.5, mini-batches of 128 taken in data order, 5 epochs. Data: `data/mnist.npz` (not committed; its four arrays equal the original idx files). The network trains on the first 50,000 training images; the last 10,000 are the validation data, on which every comparison (app experiments, rejection threshold, rounding) is made. The test data is read once, after training.

The deck's display (`frozen/mnist-project.npz`) and the explorer's weights (`explorer/data_ai.js`) are written by one run of `tools/explorer_export.py`. Two runs on the same machine write identical files; on another machine the last digits may differ (see the header of the tool).

- Training Loss per epoch 0.3282, 0.1441, 0.1036, 0.0808, 0.0652; validation accuracy 95.63%, 96.65%, 96.89%, 97.07%, 97.21%. Test accuracy **97.00%** (300 mistakes in 10,000), train accuracy 98.17%. Rounding the weights to 4 decimals gives the same test accuracy.
- Largest absolute output weighted sum during training 26.1. Both softmax and log probabilities use weighted sums shifted by the maximum of each column. Cross entropy uses the log probabilities directly.
- Before training (first 128 training images): `make_nn` gives largest |Z| 1.8 in the hidden layer and 1.6 in the output layer and mean Loss 2.3690 (ln 10 = 2.3026); one standard deviation of 1 for every weight gives 36.6 and 255.2 and mean Loss 116.4219 (`tools/measure_mnist.py` init). This is the reason for the comment in `make_nn` (smaller random numbers for layers with more inputs); no slide states the numbers.
- Most frequent confusions (true → predicted) are 8→3 (21), 8→5 (13), 9→5 (11), 7→2 (11), 3→5 (11), 9→4 (10). The reverse 3→8 has count 3. The heat map labels counts of 8 or more.
- Test accuracy per digit in order 0–9 is 98.4%, 98.7%, 96.3%, 97.7%, 97.1%, 97.4%, 98.6%, 96.8%, **93.5%**, 95.2%. Digit 8 has the lowest accuracy and is most often read as 3.
- Most confident mistakes (probability, true → predicted, test index) are 0.998 6→1 (2654), 0.995 9→4 (9587), 0.992 3→7 (1681), 0.992 9→0 (2648), 0.989 8→5 (9280), 0.989 9→1 (3503).
- Of the first 8 hidden nodes, the third keeps the look of its initial noise after training; the other seven show a pattern in the middle of the image. Pixels that are 0 in every training image never change their weights, so the initial noise stays at the edges.
- The numerical-derivative check on the 3-4-3 network of the deck prints 0.0955 for both values.
- `explorer/data_ai.js` is 800 KB (10 moons snapshots, all MNIST weights rounded to 4 decimals, 16 sample images).

Measured by `tools/measure_mnist.py` (the same code; 5 epochs; accuracy on the validation data, test accuracy after the last epoch for reference only):

| start | train Loss per epoch | validation accuracy per epoch (%) | test after training (%) |
|---|---|---|---|
| recipe (`make_nn`, seed 0) | 0.3282, 0.1441, 0.1036, 0.0808, 0.0652 | 95.63, 96.65, 96.89, 97.07, 97.21 | 97.00 |
| `make_nn`'s scale, seed 1 | 0.3227, 0.1401, 0.1003, 0.0782, 0.0632 | 95.38, 96.57, 96.85, 97.13, 97.19 | 97.26 |
| `make_nn`'s scale, seed 2 | 0.3252, 0.1402, 0.1003, 0.0783, 0.0632 | 95.50, 96.48, 96.76, 97.21, 97.39 | 97.17 |

- Slides state none of the rows that depend on another seed.
- Take-home code (photo of a digit): checked with test image 3 (a 0) saved as a PNG, enlarged and placed off-centre on a white sheet; it prints 予測: 0. (The check used a network trained on all 60,000 images, not the recipe's network.)

### Using the trained network (digit-app, digit-arena)

The network in `data/model.json` uses four decimal places (test 97.00%, validation 97.21%). The validation split is the last 10,000 training images. The training runs use the first 50,000 images and their augmented copies. digit-app's `train()` builds the network with `make_nn` and shuffles the image numbers every epoch (`default_rng(0)`), because the augmented training sets are concatenated kind by kind: trained in data order on such a set, the second sample model of `tools/normalized_samples.py` (original + turned + thickened) reads 33.43% of the test set, shuffled 96.22%. The following results are from `tools/freeze_cells.py` and the inference cells unless a tool is named.

- **Validation digits written small** (`write_small`: the image resized to 28, 24, 20, 16 and 12 pixels, in the middle of a 28×28 frame; digit-app `frz-shrink`) give 97.21%, 92.84%, 69.73%, 35.03% and 19.72%.
- **Normalized digits** (digit-app `frz-train-normalized`: `normalize_data` cuts out the range of the nonzero pixels and resizes it to 28×28; the deck's `train()`, 5 epochs, on the 50,000 normalized training images). Validation accuracy on normalized images as is / written small (16 px) and shifted right by 4 pixels: the network trained before normalization 32.94% / 45.26%, the retrained network 95.62% / 93.46%. Without normalization the first network reads 97.21% / 11.20% (throwaway script).
- **How MNIST is aligned** (first 50,000 training images): the long side of the box around the nonzero pixels is 20 pixels in 99.98% of the images (19 in the rest); the centre of mass is within 1 pixel of (14, 14) in every image.
- **Validation images shifted right** with zero padding by 0, 2, 4, 6 and 8 pixels give 97.21%, 78.79%, 32.18%, 10.14% and 4.61%.
- **Validation images rotated**, then normalized, by 0°, 15°, 30° and 45° give 95.62%, 89.15%, 66.46% and 36.47% with the retrained network. Training with copies rotated within ±30° gives 97.27%, 95.93%, 91.40% and 76.88% (the unrotated images do not get worse).
- **Rotation range** (validation accuracy as is, normalized): ±15° 97.59%, ±30° 97.27%, ±45° 97.62%, ±90° 96.57%, ±180° 96.03%. One run per range with angles from `default_rng(1)`; the differences between ±15°, ±30° and ±45° are too small to rank the ranges.
- **The sideways 6** (`data/lying-six.png`) gives 0 with 56.4% after normalization with the retrained network (digit-app `frz-six`). With the network in `data/model.json` it gives 2 with 83.1%, 5 with 8.8% and 8 with 8.0% (throwaway script).
- **Test images rotated by 180°**, then normalized, give 39.76% with the retrained network. The most frequent prediction per digit is 0→0 83.0%, 1→1 80.5%, 2→8 46.7%, 3→8 65.9%, 4→4 47.1%, 5→5 84.9%, 6→9 83.6%, 7→6 57.9%, 8→8 83.7%, 9→6 78.0%.
- **Quantization to b-bit integers** (digit-arena `frz-quant-bits`; in each layer the weights, the `W` without its b column, get one step s = max|w| / n with n = 2^(b−1) − 1, q = round(w / s); b stays a float): 8, 4, 3 and 2 bits give 255, 15, 7 and 3 levels; the share of the hidden layer's weights that become 0 is 2.2%, 37.4%, 73.7% and 99.2%; validation accuracy is 97.24%, 97.00%, 95.44% and 50.34%. The 101,770 parameters take 814,160 bytes as float64; packed at b bits they would take 101,770 × b / 8 bytes (101,770, 50,885, 38,163 and 25,442 bytes, the size column of the cell). For the hidden layer's weights with n = 127, s = 0.00323.
- **One step per 32 weights** (digit-arena `frz-quant-blocks`; each layer's weights cut into runs of 32 consecutive values of the flattened array, b kept as floats in both arms): 8, 4, 3 and 2 bits give validation accuracy 97.24% / 97.21%, 97.00% / 97.29%, 95.44% / 97.02% and 50.34% / 85.79% (one step per array / one step per 32 weights).
- **Pruning the smallest weights of the hidden layer** (digit-arena `frz-prune`; weights, the `W` without its b column, below the `np.quantile` of their absolute values set to 0; the output layer and every b unchanged; these weights are 100,352 of the 101,770 parameters): 50%, 80%, 90%, 95% and 99% zeros give validation accuracy 97.11%, 96.44%, 95.27%, 91.83% and 56.95%.
- **Where the pruned weights are** (digit-arena `frz-prune-map`, first 50,000 training images; throwaway script): 67 pixels are 0 in every training image (corners and parts of the top and bottom rows); their weights never get a gradient and keep the start of `make_nn` (mean |w| 0.0405 there, 0.0512 on the other pixels). Across pixels, the share of training images with ink and the mean |w| have a rank correlation of 0.88. At 90% zeros, pixels with ink in at most 1% of the images (289, the 67 included) keep 5.1 of 128 weights on average (at most 13); pixels with ink in more than 20% (285) keep 22.8.
- **Removing hidden nodes** (digit-arena `frz-prune-nodes`; rows of the hidden layer's `W` and the matching columns of the output layer's `W` dropped, its b column kept): ranked by the sum of the output weights' |w| per node, removing 16, 32, 64 and 96 of 128 gives 97.22%, 96.86%, 93.11% and 75.30%; in the order `default_rng(0).permutation(128)`, 96.64%, 94.72%, 73.83% and 41.78%.
- **Formats named on the slides** (specifications, not measurements): in GGUF, Q8_0 and Q4_0 store blocks of 32 weights with one 16-bit step each (8.5 and 4.5 bits per weight; Q8_0's step is the block's largest absolute value / 127, as in the deck's `quantize`); a `_1` type such as Q4_1 also stores a minimum per block; K types (Q2_K, Q4_K, ...) split super-blocks of 256 weights into sub-blocks of 16 or 32 whose steps are themselves quantized (Q4_K: 4.5 bits per weight); `_S`, `_M`, `_L` mixes keep more tensors at a higher type; MLX `quantize` defaults to groups of 64 at 4 bits (sources: llama.cpp wiki "Tensor Encoding Schemes" and `tools/quantize/README.md`, MLX `mlx.nn.quantize` reference).
- **Model sizes on the quantization definition slide** (arithmetic, weights only, decimal GB): 7 billion parameters × 2 bytes (16 bits) = 14 GB; × 0.5 bytes (4 bits) = 3.5 GB.
- **Rejection thresholds** (share answered / accuracy on answered images) give 0.5 → 99.2% / 97.68%, 0.7 → 96.7% / 98.57%, 0.9 → 92.2% / 99.45%, 0.99 → 77.7% / 99.90%.
- **Non-digit inputs** (digit-arena `frz-not-digit`) give 8 with 56.9% for uniform noise, 8 with 95.7% for an all-black image, 6 with 88.7% for the inverted 7, 4 with 78.9% for A and 8 with 72.1% for K. At the threshold 70%, A and K are both answered.
- **7×7 erasure** (digit-arena `frz-occlusion-all`; throwaway script) on test images 3, 2, 1, 18, 4, 15, 11, 0, 61, 7 for digits 0–9 gives minimum true-class probabilities 0.0630, 0.0591, 0.0006, 0.0010, 0.0428, 0.2020, 0.6766, 0.9610, 0.0011, 0.0005. The predictions for 6 and 7 remain correct at all 784 positions.
- `data/model.json` (835 KB) holds what the student code at the start of digit-app saves (the training code of mnist-project, then `save_model`): the list of layers, each `{"W": ...}` with b as the last column, rounded to four decimals. The explorer, the app and the judging page read it with one function (`explorer/digit-model.js`), which splits each `W` into weights and b for one shared forward pass.

Validation results from `tools/measure_augment.py` (digit-app's `train()`) for unmodified images, rotations by +30° and −30°, and thickened strokes. The second sample model (`explorer/data_more.js`, written by `tools/normalized_samples.py`) is trained on normalized digits with rotated and thickened copies and scores 96.22% on the test set; the first (`NORMALIZED_MODEL`, normalized digits only) scores 95.23%.

| training arm | as is: accuracy / 6→9 / 9→6 (%) | +30: accuracy / 6→9 / 9→6 (%) | -30: accuracy / 6→9 / 9→6 (%) | thick: accuracy / 6→9 / 9→6 (%) |
|---|---:|---:|---:|---:|
| baseline | 97.21 / 0.00 / 0.00 | 76.16 / 0.00 / 1.04 | 67.66 / 0.21 / 0.21 | 86.55 / 0.00 / 0.00 |
| original + turned within +-15 | 97.81 / 0.00 / 0.00 | 86.08 / 0.00 / 0.21 | 81.43 / 0.31 / 0.00 | 91.49 / 0.00 / 0.10 |
| original + turned within +-30 | 97.64 / 0.00 / 0.10 | 93.26 / 0.00 / 0.10 | 93.06 / 0.00 / 0.10 | 91.97 / 0.00 / 0.10 |
| original + turned within +-45 | 97.54 / 0.00 / 0.10 | 95.37 / 0.00 / 0.10 | 95.47 / 0.00 / 0.00 | 89.53 / 0.00 / 0.10 |
| original + turned within +-90 | 96.71 / 0.00 / 0.21 | 93.55 / 0.00 / 0.21 | 93.18 / 0.00 / 0.62 | 87.01 / 0.00 / 0.10 |
| original + turned within +-180 | 95.44 / 3.21 / 1.66 | 87.10 / 12.62 / 11.03 | 87.80 / 9.72 / 5.10 | 81.68 / 7.96 / 9.05 |
| original + thinner/thicker | 96.47 / 0.00 / 0.00 | 73.86 / 0.00 / 0.73 | 62.94 / 0.10 / 0.00 | 92.35 / 0.00 / 0.00 |
| original + turned within +-30 + thinner/thicker | 98.04 / 0.00 / 0.00 | 92.85 / 0.00 / 0.10 | 93.32 / 0.10 / 0.00 | 96.41 / 0.10 / 0.10 |
| saved parameters, then 1 epoch of original + turned within +-30 | 97.33 / 0.10 / 0.10 | 90.55 / 0.00 / 0.10 | 91.08 / 0.10 / 0.00 | 87.70 / 0.10 / 0.10 |
| saved parameters, then 2 epochs of original + turned within +-30 | 97.15 / 0.00 / 0.10 | 92.15 / 0.00 / 0.21 | 90.40 / 0.31 / 0.00 | 85.94 / 0.10 / 0.10 |

Not measured: the effect of adding a student's own digits (no real handwriting available). The slide states no effect.

Measured by `tools/measure_inference.py` (the recipe network, on the validation data), not on slides: averaging the probabilities of 5 networks from different seeds 97.56% (single networks of seeds 0-19 96.92 to 97.45%), averaging the parameters of 5 networks instead 78.79%; 32 of 128 hidden nodes removed in a fixed random order 94.72%; images averaged over 2x2 blocks 96.98%; black and white inverted 5.12%; of 1,000 images of uniform noise 734 read as 8, 10.2% of all with a probability above 0.9.

### エッセンススライドの検算数値

- Softmax motivation (mnist-project): Z = (2.0, 1.0, -1.0) → sigma per value (0.881, 0.731, 0.269), sum 1.881; divided by the sum 2.0 → (1.0, 0.5, -0.5). Z = (5.0, 10.0) → sigma (0.99331, 0.99995), divided by their sum (0.498, 0.502); e^Z (148.41, 22026.47), divided by their sum (0.0067, 0.9933). Two-class softmax equals sigma(Z1 - Z0) (checked numerically).
- Two-node combination slide (nn-multilayer): h1 = σ(10 x1), h2 = σ(10 x2), p = σ(10 h1 + 10 h2 − 15); with h1, h2 at 0 or 1, z = −15, −5, −5, 5 and p = 0.0000 (3.1e−7), 0.0067, 0.0067, 0.9933. Without σ in the hidden nodes the same weights give z = 100 x1 + 100 x2 − 15
- Fold-bend slide (nn-multilayer, the hand-computed network of the Forward slides): where h1 > 0 and h2 = 0, Z2 = 0.15 x1 - 0.1 x2 - 0.05; where both are positive, Z2 = 0.27 x1 - 0.28 x2 - 0.05 (both checked against the network on 20,000 random points); where h1 = 0, Z2 <= -0.1. The boundary bends at (0.6, 0.4), on the fold of h2.
- Softmax and hard/soft example (mnist-project): Z = (1.0, 3.0, 2.0) → e^Z = (2.718, 20.086, 7.389), sum 30.1929, P = (0.0900, 0.6652, 0.2447); hard choice (0, 1, 0)
- Scoring example (mnist-project, slides `peek-multi-q` and `peek-multi-cross-entropy`): probabilities assumed on the slide (0.09, 0.67, 0.24); label class 1 → −log 0.67 = 0.4005, label class 0 → −log 0.09 = 2.4079 (slide: ≈0.40, ≈2.41)
- Cross-entropy code (mnist-project, slide `peek-log-loss-code`): Z columns (1, 3, 2) and (1, 1, 1) with labels class 0 and class 2 → softmax (0.090, 0.665, 0.245) and (0.333, 0.333, 0.333), losses 2.408 and 1.099
- Log of softmax (mnist-project, slide `peek-log-softmax`): z = (1000, 0, 999) → softmax (0.7311, 0.0, 0.2689), the class-1 probability is exactly 0.0 in float64, `np.log` gives (−0.313, −inf, −1.313); with label class 0, −Σ y_k log p_k is nan (0 × −inf); computed from u = z − max as u − log Σ e^u it is 0.313
- Softmax example (mnist-project): Z = (2.0, 1.0, 0.1) → e^Z = (7.389, 2.718, 1.105), sum 11.2125, P = (0.659, 0.242, 0.099); cross entropy of the first class −log 0.659 = 0.417, and −log(1/3) = 1.099 for three equal probabilities
- pytorch-intro (reference deck; output saved by `tools/freeze_cells.py pytorch-intro.qmd --write`, `torch.manual_seed(0)`, CPU, 4 threads; a second run on the same machine saved the same text): autograd on the 2-2-1 example gives the gradients of nn-multilayer (−0.2438, −0.1219, −0.1463, −0.4875); moons 2-16-1 with SGD lr 0.5 → Loss 0.0024, 100.0% after 4000 epochs; MNIST 784-128-10 with SGD lr 0.5, batch 128, trained on the first 50,000 training images → validation accuracy 95.02, 96.78, 97.24, 96.90, 97.52% per epoch; with a second hidden layer of 64 → 95.65, 95.82, 97.02, 96.96, 97.56% (the MNIST accuracies are not reproduced to the last digit in every environment). No slide states these numbers in its text
- Worked example of nn-logistic (one neuron, x = (1.0, 0.5), y = 1, w = (0.3, −0.2), b = 0.1, lr 0.5): z = 0.3, p = 0.574443, ℓ = 0.554355, delta = −0.425557, d_w = (−0.425557, −0.212779); after the update w = (0.512779, −0.093611), b = 0.312779, p = 0.685411, ℓ = 0.377736. Exercise (batch of A and x = (−1.0, 2.0), y = 0): p_B = 0.354344, d_w = (−0.389951, 0.247954), d_b = −0.035607, w = (0.494975, −0.323977), b = 0.117803
- Worked example of nn-multilayer (2-2-1, one data point as a column X = (1.0, 0.5)ᵀ, y = 1, W1 = [[0.3, −0.2], [−0.4, 0.6]] with one hidden node per row, b1 = (0.1, 0)ᵀ, W2 = [[0.5, −0.3]], b2 = −0.1, lr 0.1): Z1 = (0.3, −0.1)ᵀ, H = (0.3, 0)ᵀ, Z2 = 0.05, P = 0.512497, ℓ = 0.668460; delta2 = −0.487503, d_W2 = (−0.146251, 0), delta1 = (−0.243751, 0)ᵀ, d_W1 = [[−0.243751, −0.121876], [0, 0]]; after one update with lr 0.1, W1 = [[0.3244, −0.1878], [−0.4, 0.6]], b1 = (0.1244, 0)ᵀ, W2 = [[0.5146, −0.3]], b2 = −0.0512, and P = 0.5328 (ℓ = 0.6296). The printed output of the deck's cells shows the same values (the code keeps b as the last column of each `W`, so each printed gradient has the gradient of b as its last column)
- Exercises of nn-multilayer on the same network (columns written as tuples): X = (−1.0, 1.0), y = 0 → Z1 = (−0.4, 1.0), P = 0.4013, delta1 = (0, −0.1204); X = (0.5, 1.0), y = 0 → Z1 = (0.05, 0.4), Z2 = −0.195, P = 0.4514, delta1 = (0.2257, −0.1354)
- GD 1D 図（optimization-gradient-descent）：f=x²−4x+3 では更新後の最小点 x=2 からのずれが $(x_{\mathrm{new}}-2)=(1-2\alpha)(x-2)$。α=0.1／0.35／0.75／1.1 の倍率は **0.8／0.3／−0.5／−1.2**（順に、遅い単調収束／速い単調収束／振動しながら収束／振幅が拡大して発散）。x₀=0・α=0.3 は7回更新後に |f′(x)|=0.0065536 < 0.01
- GD 3D 図（optimization-gradient-descent）：f=w₁²+3w₂²、lr 0.25 → 縮小率は w₁ 方向 0.5、w₂ 方向 **−0.5**（符号反転＝ジグザグ）
- GD 学習率 Tweak（optimization-gradient-descent、x₀=0、最大10回）：lr=0.01 は10回後 x=0.3659（x=2 に届かない）／0.75 は9回で停止、x=2.0039／**1.0 は x=4 と 0 を往復**（倍率 −1）／1.1 は10回後 x=−10.3835
- GD 2変数の手計算と実装例（optimization-gradient-descent）：初期値 (−4, 2)、lr 0.25 → ∇f=(−8, 12)、1回更新で (−2, −1)、f は **28 → 7**。6回更新後 (−0.0625, 0.03125)、f=0.0068
- 引力圏 3D 図（付録）：f=(w₁²−1)²+0.5w₂²、lr 0.1・60歩 — スタート w₁=±0.1 で別の谷（w₁=±1）に収束
- 標準偏差の例（clustering-kmeans「（参考）標準偏差とは」）：x=(2,4,4,4,5,5,7,9) → 合計 40・平均 5、偏差 (−3,−1,−1,−1,0,0,2,4)（合計 0）、偏差²の合計 32、分散 4、標準偏差 2（`np.std` の ddof=0 と一致）
- 座標の正規化の例（clustering-kmeans「（参考）画像の座標の正規化」）：x=480 px → 横幅 1920 px では (480−960)/1920 = −0.25、横幅 640 px では (480−320)/640 = 0.25。図の赤い点 (480, 120) は 640×480 の画像で (0.25, (120−240)/480 = −0.25)

### 第1幹 Tweak の実測（Tweak の観察 callout はここから）

- **1d 閾値**（20+20匹）：t=1000 → TP20/FP20、Recall **100%**・Precision 50%・Accuracy 50%。t=2500 → TP0、Recall 0%。t=1600 → Acc 72.5%／t=1800 → 77.5%／t=2000 → 65.0%
- **1d コスト**：C_FP=10000/C_FN=500 の最適は **2000g**（¥26,000）。入れ替えて C_FP=500/C_FN=10000 だと最適は **1600g**（¥34,000）に反転
- **1d ROC と AUC**（デッキの「ROC曲線を描くコード」と「AUC」のセル。閾値は 40 匹の最小値 1099g から最大値 + 1 の 2475g まで 1g 刻み）：重さの AUC **0.805**（デッキのセルは ROC 曲線の隣り合う 2 点の台形の和。400 組中 322 組で Salmon のほうが重い割合とも一致、同じ重さの組は 0。デッキの非表示セルの `assert`）。1600g は (FPR 0.40, TPR 0.85)、1800g は (0.20, 0.75)、2000g は (0.10, 0.40)。「ROC曲線の見方」のスライドの良い例・悪い例は正規分布 N(2.5, 1) と N(0.5, 1) を N(0, 1) と比べた式の曲線で、データではない
- **2d 交互分割の決定木の ROC と AUC**（classification-2d-boundaries の「決定境界」「決定木の ROC 曲線と AUC」のセル、80 匹すべて＝学習に使ったデータ）：4 つの領域は 1 匹（Salmon の割合 1.00）、31 匹（1.00）、37 匹（0.05）、11 匹（0.55）。スコアは 3 通りで、ROC 曲線は 4 点。AUC **0.963**（本文「スコアは 4 通り以下」）
- **k-NN の ROC と AUC**（knn-curse の「k-NN の決定境界」「k-NN の ROC 曲線と AUC」のセル、テストデータ 100 点）：★ のスコア（k = 3）0.667。AUC は k = 1 で **0.797**、k = 3 で **0.879**、k = 31 で **0.844**。k = 1 はスコアが 0 と 1 だけで、曲線は線分2本だけ（本文の値はセルの出力を埋め込み）
- **2d 人が決めた閾値の縦線**（輝度 < t → Salmon、80匹）：t=4.8 → **87.5%（誤り10匹）**、t=5.5 → 86.3%（11匹）、t=6.2 → 85.0%
- **2d 輝度の総当たり**（全ユニーク値47個中、片側が空になる最小値を除く46候補）：加重平均ジニ不純度の最小は**輝度 5.00（0.167）**、この縦線の誤分類は **8匹（正答率 90.0%）**。t=5.5 のジニは 0.237
- **2d 決定木の訓練精度**（rs42）：深さ2 → 90.0%、3 → 97.5%、4 → 97.5%、5 → 98.75%、**6 → 100%**、無制限 → 100%
- **評価 ホールドアウトの運**（ロジスティック、test_size=0.2）：rs=42 → train 80.2%/test **79.2%**、rs=0 → 78.1%/83.3%、rs=1 → 76.0%/**91.7%**。test_size=0.5（訓練60匹）→ 83.3%/78.3%。深さ無制限の木は rs=42 で train 100%/test 62.5%
- **評価 交差検証**：cv=5 → 平均 0.792 ± 0.026、cv=10 → 平均 0.800 ± **0.085**（fold あたり12匹）
- k-means の値は下の「k-means 自前実装」の節にある

### k-means 自前実装（clustering-kmeans、`tools/measure_clustering_kmeans.py`）

デッキは sklearn を使わず、distance / assign / update / init_centroids / kmeans / sse / kmeans_best を自前実装する。データは行列ではなく1次元配列2本（輝度と重さ、または横と縦の座標）で持ち、関数もそれを受け取る（行列にすると `axis=0`・行の取り出し・ブロードキャストが増えるだけ。行列は（参考）scikit-learn のスライドで `np.column_stack` で作るだけ）。手順1（`init_centroids`、ランダム）と手順2〜4（`kmeans`、初期重心を受け取る）は別の関数なので、初期重心を固定すれば結果は毎回同じ。学生のコードの手順1は seed なしのランダムのままにし、スライドに出る出力と図は固定値で作る（下の「表示用の固定値」）。

本文の書き方（doc/randomness.md の規約）：実行ごとに変わることは書かない。ランダムな初期値での成功率・頻度（「1000回中4割ほど（406回）」「4割ほど／8割ほど／ほぼ毎回」）は本文に書かない。以下の頻度は、性質（「良い答えに着く保証はない」「回数を増やすほど着きやすい」）の裏付けとしてだけ記録する。乱数で作るデータは一度だけ生成してデッキに値で書き、図や本文が指す初期値は seed ではなく点の番号・座標で書く。

データ：80個の点は `brightness` と `weights` の2本。中身は前回までの Salmon 40匹 → Sea bass 40匹を `np.random.default_rng(0).permutation(80)` で混ぜた固定順。デッキに `y_true` はなく、種一致は測らない（ラベルのない回でラベルと照合するのは前提と矛盾し、後続でも使わない）。デッキ本文は「魚」「匹」を使わない（データ1個＝点、数え方は「個」）。ツールは .qmd から `brightness`・`weights`・`bx`・`by`（山データ。スライドと Tweak 土台の2か所が同一であることを assert）・`init_A`・`init_B`・`cx_moved`・`cy_moved` を読み、スライドの1点ずつの `assign` と計測用のベクトル化 `assign` が同じ labels を返すことも確認する（450初期値）。

用語：デッキは inertia ではなく **SSE**（Sum of Squared Errors、クラスタ内二乗和）と呼ぶ（inertia は scikit-learn の属性名 `inertia_` 由来で、学生には通じない）。量は同じ。

- **標準化の値**：輝度は平均 5.60・標準偏差 2.25、重さは平均 1718.86・標準偏差 320.60。先頭3個の z は輝度 (1.87, −1.33, −1.07)、重さ (−0.70, 0.66, −0.45)
- **スケールなし k=2（1回）**：3000回すべて同じ分割（38/42個）。重さの閾値1本と 100% 一致（真横の輪切り）、収束 2〜9周、重心 (6.82, 1434) と (4.50, 1977)
- **標準化 k=2（1回）**：3000回中 1510回が SSE 67.79（38/42個）、1079回が 67.82（36/44）、406回が 67.82（37/43）、5回が SSE 132.84 の悪い分割。収束 2〜11周
- **空クラスタ**（標準化、1回、各 k 5000回）：k=2 0.02%、k=3 0.18%、k=4 0.14%、k=5 0.22%、k=6 0.56%、k=7 0.74%、k=8 0.92%。エルボー法（k=1〜8 を各10回）では、この割合から計算すると1レンダリング中に4回に1回ほど起きるので、`update` は「メンバーが1つもないクラスタは重心を動かさない」規則を持つ。最大周回数 28（k=5）
- **エルボー**（標準化、各 k で `kmeans_best`（n_init=10）、1000レンダリング）：誤差と SSE は初期値 A/B の比較で導入するので、エルボー法のスライドはランダムリスタートより後ろ（Tweak の次）に置き、`kmeans_best` を使う（`kmeans` 1回では、SSE が k を増やして上がるレンダリングが 24.7% ある）。中央値 k=1 160.00、k=2 67.79、k=3 49.17、k=4 36.25、k=5 25.88、k=6 22.09、k=7 19.28、k=8 16.65（k=2 は最大でも 67.82。（参考）scikit-learn スライドの「自作の kmeans_best と同じ 67.79」）。k=1→2 の落ち幅が一番大きいのは 1000回すべて（落ち幅の最小 92.18、k=2 以降の落ち幅の最大 18.65。本文「このデータでは k=2 で曲がっている」）。k を増やして SSE が上がるレンダリングは 0回
- **5つの山データ（凍結）**：初期値・SSE 比較・ローカルミニマム・ランダムリスタート・Tweak の区間で使う（山が3つだと悪い答えの谷が浅く、少し動かすと抜けてしまう）。`default_rng(1)`、中心 (0,0),(4.5,0.5),(9,0),(2,4.5),(7,5)、σ=0.6、点の数 140/100/60/60/40 で一度だけ生成し、小数1桁に丸めて `bx`・`by` としてデッキに値で書いた（山データのスライドと Tweak 土台）。k=5
   - 最良 SSE 275.79。山ごとに1クラスタの分け方と一致（1000初期値すべてで「最良 ⇔ 山ごと」を確認）。Tweak の「SSE 275.79」
   - 最良以外の答えの SSE：最小 868.8（最良の 3.15倍）、中央値 916.2、最大 1741.3（Tweak のチェックポイント「SSE がずっと大きい」）
   - 初期値 A＝点 [94, 32, 225, 157, 356]（seed 2 の並べ替えの先頭5個）：SSE 868.81。左下の山（140点）が 59/81 に割られ、上の2つの山（60点と40点）が1つのクラスタにまとまる（上の山の1点だけ左下側のクラスタ）。初期値 B＝点 [132, 309, 341, 196, 246]（seed 0）：SSE 275.79、山ごとに1クラスタ。比 3.15（SSE スライドの出力 868.8 / 275.8、本文「B の SSE は A のおよそ 3 分の 1」）
   - 「SSE を下げていき」スライド：学生のコードはランダムな出発点（`eval: false`）。ランダムな出発点から4周を3000回試し、表示される SSE（小数2桁）は assign 後・update 後のどこでも一度も増えなかった（「結果」callout「一度も増えていない」「増えないことはどの出発点でも同じ」）。理屈でも保証される（assign は各点の誤差を、update はクラスタ内の二乗和を最小にする）。スライドに出る出力は、隠しセルで初期値 A から実行したもの：1902.20 → 1192.00 → 1007.12 → 876.24 → 869.15 → 868.92 → 868.92 → 868.89
   - ローカルミニマムの図：A の各周の update 後の SSE は 1192.0 → 876.2 → 868.9 → 868.9 → 868.8 → 868.8 → 868.8（7周目で停止）。動かした重心は凍結値 `cx_moved`=(0.5, −2.3, 10.0, 5.2, 4.2)、`cy_moved`=(2.1, −0.4, 1.4, 2.1, 5.2)（A の停止位置に `default_rng(6)` の N(0, 1.0) を足して1桁に丸めたもの）。動かした直後 1765.8、そこから 1058.7 → 868.4 → 787.1 → 454.5 → 275.8 → 275.8 で最良に着く
   - ランダムリスタートの棒グラフ：10組の初期値を点の番号で凍結（seed 0〜9 の並べ替えの先頭5個。1本目が B、3本目が A）。275.8, 917.3, 868.8, 275.8, 906.5, 948.1, 906.6, 275.8, 1603.3, 908.6（最小 275.8 が3本）
   - 頻度（本文には書かない。「良い答えに着く保証はない」「回数を増やすほど着きやすい」の裏付け）：1回で最良に着くのは 1000初期値中 405回。`kmeans_best` で最良に着くのは n_init=1 で 2000回中 43.2%、n_init=3 で 80.5%、n_init=10 で 1000回中 99.6%
- **4点の練習問題**（`kmeans(px, py, cx, cy)`）：初期重心 (0,0),(0,2) → labels [0,1,0,1]、重心 (2,0),(2,2)、SSE 16.0、2周。初期重心 (0,0),(4,0) → labels [0,0,1,1]、重心 (0,1),(4,1)、SSE 4.0、2周
- **表示用の固定値（doc/randomness.md「Fixed display, random student code」）**：学生のコードがランダムな箇所は `eval: false` で見せ、スライドの出力と図は、ランダムな部分を固定値に置き換えた隠しセルで作る。2回レンダリングして、17枚の図と15個の出力がすべて一致することを確認した
   - 手順1〜4：初期重心は点 [6, 48]（輝度 6.4・重さ 1381 と 輝度 2.8・重さ 2240）。5周で止まり、38/42個の真横の輪切り（ランダムな3000回と同じ分割。「これは失敗」）
   - スケールを揃えて再挑戦：同じ点 [6, 48] から。4周で止まり、SSE 67.79（38/42個。ランダムな1回で一番多い分割）
   - ランダムリスタートの出力：凍結した10組（棒グラフと同じ）の最小 275.79
   - エルボー法：学生のコードを `np.random.seed(0)` で1回実行した値を凍結。160.0, 67.79, 49.17, 37.18, 25.88, 22.22, 18.81, 16.93（ツールがデッキの値と一致することを assert）
   - 限界の図（同心円・三日月、k=2）：初期重心を点の番号で固定（同心円 [0, 45]、三日月 [0, 1]）。どちらも `kmeans_best` 100回の最小 SSE（70.5951、79.1567）と同じ答えに着く。正解との一致は同心円 52.0%、三日月 78.5%（本文は「苦手」とだけ書く）

### 既存デッキから引き継ぎの検証済み数値

- logistic-regression：−log(0.4)≈0.92、−log(0.99)≈0.01（本文掲載済み・監査済み）
- logistic-regression 学習しながら Loss を表示するループ（`tools/measure_logistic_regression.py` の loop。魚80匹を標準化し Salmon・Sea bass を交互に並べた順、w = 0、b = 0、lr 0.5、1データずつ更新、更新後に全データの Loss の平均）：最初の10データでは 0.5326, 0.5179, 0.4974, 0.4269, 0.4044, 0.3994, 0.3901, 0.3617, 0.3364, 0.3330（毎回下がる。結果の callout「この10回では…更新のたびに下がる」の根拠）。80データ全部では上がるのが79回中13回、最小 0.1772、最後 0.1811（Tweak の「途中で上がる瞬間が何度もある」の根拠）
- logistic-regression 線形性の例・練習問題1：f(3)=15=5+10（5x）、f(0)=2（3x+2）、f(3)=9≠1+4（x²）、加法性成立（2x₁−x₂）— 検証済み
- 次元の呪い（dimensionality-pca、rng(0)、100点）：最近傍距離の中央値 1次元 0.003／2次元 0.042／3次元 0.121／5次元 0.306／10次元 **0.703**／20次元 1.195
- 次元の呪いの乱数データ凍結（dimensionality-pca、`tools/measure_knn_curse.py`、下の k-NN と次元の呪いの節）：学生に見せる2つのセル（最近傍距離、距離の変動係数）は seed なし・`eval: false` で、スライドの出力と図は非表示セルに値で書いた凍結結果から描く。最近傍距離は上の6値。図だけに使う点（中央50%の図の60点、疎の図の20点＋20点）も小数2桁の配列で凍結
- 準備／距離を測るの2次元の点（dimensionality-pca）：上の rng(0) の実行で2次元のときに引いた100点を小数3桁に丸め、`P` として準備スライドの非表示セルに凍結。点 0 (0.480, 0.232) の最近傍は点 63、距離 **0.070**。100点の最近傍距離の中央値 **0.042**（最小 0.006、最大 0.224）。本文「2次元では 0.04 ほど」の根拠
- 距離の集中（dimensionality-pca、legacy `np.random.seed(42)`、一様2000点と1点の距離）：変動係数 1次元 0.689／2次元 0.451／3次元 0.357／5次元 0.265／10次元 0.177／20次元 0.126／50次元 0.077／100次元 0.054（凍結値）。最近傍・最遠傍は 10次元で 0.525／2.035（差 1.510、比 3.88）、100次元で 3.515／5.022（差 1.507、比 1.43）。差は縮まらず比が 1 に近づく → 本文「差そのものは縮まらないが、比が 1 に近づく」の根拠（数値は本文に書いていない）
- 2d 深さ無制限の木（rs42、80匹）の規則：輝度 5.35〜5.70 かつ重さ > 2205.5g で Salmon（`export_text` で確認）

### 手描きの直線（logistic-regression、`tools/measure_logistic_regression.py`）

- 魚80匹（デッキの隠しセルの配列。学生に見せる `X` と同一であることをツールが assert）
- 人が決めた閾値（輝度 < 5.5 → Salmon）：正答率 0.8625（本文「86%」）。斜めの線 $x_2 = 120x_1 + 1050$（上 → Salmon）：0.9125（本文「91%」）


### 回帰直線（linear-regression、`tools/measure_linear_regression.py` の Part 0）

- 全15匹の直線（標準化、1データずつデッキの並び順に更新、lr 0.01）：周の終わりの値は 1周 a = 0.2606・MSE 0.5543、3周 0.5920・0.1838、10周 0.9337・0.0317、20周 0.9757・0.0292、30周 a = 0.9776・b = 0.0033・MSE 0.0291（本文「20周あたりから、ほとんど変わらなくなった」の根拠）
- `np.polyfit`：a = 0.9854、b = 0.0000、MSE 0.0290、元の単位で 96.85 g/cm（本文「ほぼ一致」「約 97g」の根拠）
- 30周目の中で a は 0.9776〜0.9930、b は −0.0052〜0.0048 を行き来する（学習率が一定の1データずつの更新は、厳密解の前後で揺れ続ける）
- 練習問題（点 (1, 3) → (−1, 1) の順、lr 0.1）：3回の更新で (a, b) = (0.6, 0.6)、(0.4, 0.8)、(0.76, 1.16)。100周で a = 1.0000、b = 2.0000（`np.polyfit` と同じ。2点とも直線に乗るので止まる）

### 多項式回帰と正則化のデータ（linear-regression、`tools/measure_linear_regression.py` の Part 1・2）

「次数を上げてみる」から先は、前半の魚15匹とは別の1つのデータを最後まで使う。直線 $t = x$ に標準偏差 0.35 のノイズを足した点を、体長 $= 20x$ cm、重さ $= 1000t$ g として表示する（定数倍は標準化後の値を変えないので、選定条件は換算の前後で同じ）。訓練の $x$ は区間 1〜3 の一様乱数を小数1桁に丸めた10点、テストの $x$ は 0.9〜3.1 を6等分した点、$t$ は小数2桁に丸める。

選定：seed 0〜19999 のうち次の条件をすべて満たすのは 18 個。そのうち seed 16310 を、$x$, $x^2$ の放物線が両端で曲がって見えることから目視で選んだ

- $x$, $x^2$ だけの当てはめ：正則化なしの係数の符号が逆、放物線と直線の差 ≥ 0.5（500 g）、$\lVert w_{\lambda=0} \rVert / \lVert w_{\lambda=0.1} \rVert \ge 3$、楕円の長軸と短軸の比 ≤ 30、テストMSE が λ=0.1 で正則化なしの 0.5 倍以下
- 次数9：厳密解のテストMSE が次数1の 100 倍以上、閉形式のリッジ（λ=0.1）のテストMSE が次数1の 2 倍以下、その曲線と直線の差 ≤ 0.5

データ（デッキの「次数を上げてみる」に書いた値）：

- 訓練：体長 24, 28, 30, 32, 34, 36, 42, 50, 52, 56 cm、重さ 950, 1470, 1050, 2510, 1810, 2170, 2100, 2440, 2140, 2770 g
- テスト：体長 18, 26, 36, 44, 54, 62 cm、重さ 870, 1540, 2320, 2300, 2530, 2900 g

厳密解（体長を標準化して `np.polyfit`）：

| 次数 | 訓練MSE | テストMSE | 係数の最大絶対値（切片を除く） |
|---:|---:|---:|---:|
| 1 | 1.400×10⁵ | 5.183×10⁴ | 446 |
| 2 | 1.176×10⁵ | 1.264×10⁵ | 522 |
| 3 | 9.826×10⁴ | 5.369×10⁵ | 250 |
| 4 | 9.362×10⁴ | 6.467×10⁵ | 537 |
| 5 | 9.160×10⁴ | 5.046×10⁵ | 694 |
| 6 | 8.324×10⁴ | 8.498×10⁷ | 1,491 |
| 7 | 7.854×10⁴ | 3.489×10⁸ | 2,567 |
| 8 | 6.371×10⁴ | 2.991×10¹⁰ | 16,441 |
| 9 | 5×10⁻¹⁹ | 2.887×10¹³ | 288,152 |

- 次数9は訓練の10点をすべて通る（訓練MSE 0）。描画範囲 15〜65 cm の300点のうち120点で予測が負、テストの 18 cm で −5,749,161 g（本文「重さをマイナスと予測するところもある」の根拠）
- 訓練MSE は次数とともに下がり続け、テストMSE は次数5で一度下がるものの 6 以降は桁で増える（本文「テスト誤差は桁違いに増える」の根拠）

自作GD（重さも標準化、1データずつ並び順に更新、lr 0.01・1000周＝10,000回、「正則化の実装」のコード）：

| λ | 訓練MSE | テストMSE | 係数の最大絶対値 | 曲線の範囲（15〜65 cm） | 訓練データの体長の範囲での曲線 |
|---:|---:|---:|---:|---|---|
| 0 | 96,289 | 848,092 | 381 | [−174, 7,591] | [1,006, 2,755] |
| 0.1 | 146,319 | 66,890 | 410 | [1,123, 3,401] | [1,429, 2,737] |
| 10 | 203,802 | 209,165 | 179 | [1,734, 3,834] | [1,783, 2,656] |

- λ=0.1：係数の最大絶対値 288,152 → 410、テストMSE 2.887×10¹³ → 66,890（本文「桁違いに小さく」「桁違いに改善」の根拠）
- λ=0：テストMSE は λ=0.1 より悪いが、厳密解よりはるかに小さい（Tweak「ただし正則化なしの厳密解ほどは大きく外れない」の根拠。1000周で打ち切る反復が暗黙の正則化になる）
- λ=10：訓練MSE が λ=0.1 より悪化する。訓練データの体長の範囲での曲線の幅は 873 g（λ=0.1 は 1,308 g、データは 950〜2,770 g）。フルバッチのときと同じく、左側が寝て右端だけ上がる形であることを図で確認（Tweak「曲線が寝て」の根拠）

$x$, $x^2$ だけの当てはめ（「係数の空間と正則化の関係」、閉形式のリッジ）：

- 2列の相関 0.9950、楕円の長軸と短軸の比 20.0
- λ=0：(3.3328, −2.5793)、L2ノルム 4.21、テストMSE 126,384（次数2の厳密解と同じ）、放物線と直線の差 733 g
- λ=0.01：(1.3569, −0.6071)、テストMSE 40,578
- λ=0.1：(0.4989, 0.2187)、L2ノルム 0.54、テストMSE 61,792、曲線と直線の差 62 g（本文「ほぼ直線」の根拠）
- λ=1：(0.2656, 0.2363)、テストMSE 110,920

### 係数の平面の等高線（linear-regression、`tools/measure_linear_regression.py` の Part 3）

アヤメ150本、花弁の長さを萼片の長さ・花弁の幅で予測（すべて標準化）。13通りの2特徴量回帰のうち、「特徴量の相関 0.2〜0.85、正則化なしの係数比 ≥ 0.25、同じノルム $c$ でラッソが角・リッジの係数比 ≥ 0.25」を満たすのはこの組だけ：

- 特徴量の相関 0.818、正則化なしの解 (0.254, 0.755)
- $c = 0.6 \times \lVert w_{\text{ols}} \rVert_2 = 0.4779$：リッジ λ=0.91717 → (0.294, 0.377)、ラッソ λ=0.96991 → (0, 0.478)
- 「ラッソ回帰を係数の空間に描く」の円とひし形の図の値。体長・輝度で重さを予測する魚80匹は、正則化なしでも輝度の係数が −0.024 で軸の上に近く、使えない

### 出力ニューロン1個のNN（nn-logistic）

- 1匹の例：$x=(2,0.5)$、$y=1$、初期 $w=(-0.2,0)$、$b=0$ → $z=-0.4$、$p=0.40131234$、Loss $0.91301525$
- 1回更新（lr 0.1）：$d_w=(-1.19737532,-0.29934383)$、$d_b=-0.59868766$ → $w=(-0.08026247,0.02993438)$、$b=0.05986877$ → $p=0.47859085$、Loss $0.73690921$
- 4匹を1匹ずつ更新（lr 0.1、100 epoch）：$w=(2.18705528,2.01578706)$、$b=-0.46211169$、予測確率 $(0.99275299,0.99141081,0.02515896,0.01015764)$
- 練習問題（前回の80匹・初期 $w=(0,0)$、$b=0$、lr 0.5、1匹ずつ80匹）：平均損失 学習前 0.6931 → 10匹 0.3330 → 20匹 0.2496 → 30匹 0.2065 → 40匹 0.2016 → 50匹 0.1872 → 60匹 0.1790 → 70匹 0.1871 → 80匹 0.1811（60→70匹でわずかに上昇、全体では下降）。学習後 $w=(-2.868,\,1.498)$、$b=0.154$

### RANSAC（robust-regression、`tools/measure_robust_regression_ransac.py`）

デッキのデータは Iris（`sklearn.datasets.load_iris`）150 個の花の花弁の長さ（x）と幅（t）。いちばん長い 2 個の花（インデックス 117, 118、長さ 6.7, 6.9 cm、幅 2.2, 2.3 cm）の幅を 10 倍（小数点の打ち忘れ）にした `widths_typo` で外れ値を扱う。打ち間違いはデッキで作った仮定で、Iris の記録ではない。RANSAC の学生セルは seed なしの `np.random.default_rng()` を使い `eval: false`（ツールは同じコードに seed 0〜299 を渡して 300 回測る）。スライドの出力と図は、乱数の代わりに組を固定した隠しセルで作る。閾値 0.7 cm、200 回。

- **正しい 150 個の直線**：a = 0.416、b = −0.363。ズレは標準偏差 0.205、最大 0.643 cm。長さが同じ花の組が多い（重複 107）ので、2点抽出で x が等しい組は飛ばす
- **正しい 148 個（2 個を除く）の直線**：a = 0.419、b = −0.371
- **打ち間違い込みの 150 個の最小二乗法**：a = 0.681、b = −1.091。予測は 1.0 cm で −0.41（正しい直線は 0.05）、6.9 cm で 3.61（同 2.51、実際の幅の最大は 2.5）。本文「短い花弁の幅の予測はマイナス」「どの花の実際の幅よりも大きい」
- **二乗の寄与**（正しい 150 個の直線からのズレ）：正しい 148 個の二乗和 6.22、2 個の二乗和 803.30（129 倍。本文「桁違い」）。2 個のズレは 19.58〜20.49 cm（0.1 cm の 196〜205 倍。本文の表「20 cm ずれた記録」「200 倍」）
- **RANSAC（0.7 cm、200 回）**：300 seed すべてで賛同者がちょうど正しい 148 個、a = 0.419（148 個の直線と一致）
- **表示用に固定した組**（ツールはデッキの隠しセルから組を読む）：図の `best_pair = (0, 77)`（長さ 1.4, 5.0 cm）は賛同者 148 個、`bad_pair = (60, 118)`（118 は打ち間違い）は賛同者 5 個。「RANSAC を実装する」の隠しセルは組 (60, 118)、(0, 77) を試し、賛同者はちょうど正しい 148 個、a = 0.419。練習問題の隠しセルは組 (0, 4)、(0, 1) で a = 1.0、b = 0.0、賛同者 [1, 1, 1, 1, 0]
- **Tweak**（本文には実行ごとに変わる数字を書かない。以下は裏付け）：閾値 0.1 cm → 賛同者 69〜73 個、a 0.36〜0.40（本文「賛同者が大きく減り、傾きは実行するたびに変わる」）。閾値 30 cm → 150 個全部が賛同者、a = 0.681。`n_trials=3` → 148 個そろうのは 101/300、`n_trials=10` → 209/300（本文「回数を増やすほど、148 個そろいやすくなる」）。打ち間違いを真ん中（インデックス 80, 81、長さ 3.8, 3.7 cm）へ → 最小二乗法 a = 0.416（正しい直線と同じ）、b = −0.236（正しい直線は −0.363。本文「傾きはほとんど変わらず、直線全体が持ち上がる」）、RANSAC は 300/300 で 148 個。打ち間違い 30 個（`bad = list(range(0, 150, 5))`）→ 最小二乗法 a = 1.312、RANSAC は 300/300 で正しい 120 個、a = 0.41
- **回数の確率**：w = 148/150、w² = 0.9735、(1 − w²)^N は N=1 で 0.0265、N=3 で 1.86 × 10⁻⁵（本文「およそ 0.002 %」）
- **sklearn `RANSACRegressor(LinearRegression(), residual_threshold=0.7, random_state=0)`**：a = 0.421、b = −0.376、賛同者 147、打ち間違いは除外
- **練習問題**（A(0,0) B(1,1) C(2,2) D(3,3) E(2,8)、閾値 0.5）：AB の直線 t = x は賛同者 4、AE の直線 t = 4x は賛同者 2、DE は 2。`ransac_line` は 300 seed すべてで (a, b) = (1.0, 0.0)、賛同者 4

### 外れ値に強い回帰（robust-regression、`tools/measure_robust_regression.py`）

デッキの MAE の部分。データ・打ち間違い・最小二乗法の直線・二乗の寄与は上の RANSAC の節と同じ。MAE の勾配降下法は全データの平均の勾配で更新する（1データずつではない）。標準化した長さと幅（打ち間違い入りの `widths_typo` の平均と標準偏差で標準化）を使い、a = b = 0 から始める（デッキの `fit_mae`）。cm への換算はデッキの `to_cm`。

- **絶対値の合計**（正しい 150 個の直線からのズレ）：正しい 148 個 23.04 cm、打ち間違い 2 個 40.07 cm（1.74 倍。本文「2 つの絶対値の和も 148 個より大きいが、二乗の和ほどの差はない」）
- **MAE で fit する**（学習率 0.1、更新 100 回）：長さ 1.0 cm と 6.9 cm の幅の予測は、1 回 1.12・1.78、3 回 0.44・2.21、10 回 0.05・2.52、50 回 0.12・2.49、100 回 0.12・2.49（本文「予測は実際の幅の範囲に収まる」。表示では 50 回と 100 回が同じ値で、止まったように見える）
- **揺れ続ける**（学習率 0.1、更新 300 回）：最後の 50 回の 1.0 cm の予測は −0.016 から 0.118（幅 0.134）
- **揺れる理由**：`widths_typo` の標準偏差 2.558、学習率 0.1 の b の 1 歩は最大 0.256 cm。正しい記録のズレ（正しい 150 個の直線から）は平均 0.156、最大 0.643。1 歩以内にある正しい記録は 82%（本文「正しい記録の大半が、直線から 1 歩以内」）
- **Tweak**（レンダリングされないので、ツールでだけ測る。最後の 50 回の 1.0 cm の予測）：`lr=0.01`（300 回）は幅 0.0083（`lr=0.1` は 0.134）。`lr=0.001`（300 回）は 0.6162 から 0.4656 へ単調に下がる途中（本文「まだ谷底へ近づいている途中」）。`lr=0.001`（3000 回）は幅 0.0008、傾き 0.4193（本文「揺れはごくわずかになる」）
- **MAE の直線を、MSE の直線と比べる**（学習率 0.01、更新 1000 回）：傾き 0.419、1.0 cm で 0.04、6.9 cm で 2.51（本文「正しい 150 個の直線の傾きの近くまで戻った」。正しい 150 個は 0.416、148 個は 0.419）
- **厳密な MAE の最適解**（本文には書いていない）：傾き 0.4194、MAE 0.4193。2 点を通る直線の全組と線形計画法（scipy の `linprog`）で同じ値。最小を与える直線は 1 本
- **練習問題**：MSE の勾配降下法（学習率 0.1、100 回）a = 1.4609、b = 0.4630（本文 1.46、0.46）。MAE の勾配降下法（学習率 0.001、10000 回）a = 1.0008、b = 0.0002（本文 1.00、0.00）。厳密な MAE の最適解は t = x（MAE 1.2）

### 次元削減と PCA（dimensionality-pca、`tools/measure_dimensionality_pca.py`）

データは Iris（150×4、標準化）と digits（`sklearn.datasets.load_digits`、1797×64、0〜16、標準化しない）。固有値はデッキと同じく共分散行列（n − 1 で割る）を `np.linalg.eigh` で分解した値で、sklearn の `explained_variance_` と一致する。

- **花弁の長さと幅**：相関 0.963。標準化した2列の固有値 1.976 / 0.0374（寄与率 98.1% / 1.9%）、固有ベクトルは 45° と 135°。1度刻みの総当たりの最大 1.9760（45°）、最小 0.0374（135°）は固有値と一致。最小二乗法の傾き 0.963、PC1 の傾き 1.000（本文「選ばれる直線も少し違う」）
- **4特徴量（標準化）**：寄与率 73.0 / 22.9 / 3.7 / 0.5%、累積 73.0 / 95.8 / 99.5 / 100%。PC1 の重み（行）は (−0.52, 0.27, −0.58, −0.56)（がく片の長さ・花弁の長さ・花弁の幅が同じ符号でほぼ同じ大きさ）、PC2 は (0.38, 0.92, 0.02, 0.07)（ほぼがく片の幅）
- **4特徴量（標準化しない、Tweak）**：寄与率 92.5 / 5.3 / 1.7 / 0.5%。PC1 は (−0.36, 0.08, −0.86, −0.36) で花弁の長さが大半（分散は 3.116 で4特徴量のうち最大）
- **3D 表示の3特徴量**（がく片の幅・花弁の長さ・花弁の幅、標準化）：寄与率 74.1 / 24.8 / 1.2%（本文「ぺったんこな板に見える角度がある」）。ほかの3つ組は 3本目が 2.4%、4.8%、1.0%
- **2次元に圧縮**（PC1, PC2）：PC1 の範囲は setosa 1.82〜2.77、versicolor −1.36〜0.49、virginica −3.31〜−0.37（PC1 の符号は `eigh` の出力しだい）。setosa は他の2種と重ならない
- **digits**：一定の画素が 3 個。寄与率は PC1 14.9%、PC2 13.6%、PC1+PC2 28.5%（本文「2本だけでは分散の一部しか残らない」）。累積寄与率が 50% に届くのは 5 本、80% は 13 本、90% は 21 本、95% は 29 本、99% は 41 本（本文「20 本あまりで 90%」）
- **総当たりの数**：4次元の方向を1度刻みにすると約 580 万通り（本文「数百万通り」）。64次元は角度 63 個で 180⁶³ = 10^142.1（本文「10^140 通りを超える」）

### Newton法とローカルミニマムの罠（newton-method-appendix、optimization-local-minima-appendix、`tools/measure_optimization_appendix.py`）

両デッキの関数は f(x) = 0.1x⁴ − x³ + 2x² + 1。勾配降下法・Newton法ともに |f'(x)| < 10⁻⁶ で止める（デッキのコード）。

- **停留点**：左の谷 x = 0（f = 1、f'' = 4）、丘のてっぺん x = 1.7344（f = 2.7039、f'' = −2.80）、右の谷 x = 5.7656（f = −13.6726、f'' = 9.30）。変曲点 0.7922、4.2078
- **勾配降下法（学習率 0.1）**：x₀ = 0.5 は 30 回で x = 0（最初の 3 歩 0.37、0.261、0.1764）、x₀ = 5.5 は 6 回で右の谷
- **学習率**（最大 300 回）：x₀ = 0.5 は学習率 0.25 で 4 回。x₀ = 5.5 は学習率 0.25 で 4.9 と 6.243 を往復し 300 回でも止まらない（安定の上限 2/f''(右の谷) = 0.215。学習率 0.22 でも往復）。1/f'' は左の谷 0.25、右の谷 0.108（本文「うまくいった学習率 0.25 が 1/f'' にちょうど一致」）
- **Newton法**：x₀ = 0.5 は 5 回、x₀ = 5.5 は 4 回（勾配降下法は 30 回、6 回）。x₀ = 7 からのずれ |x − 谷底| は 1.2、3.6 × 10⁻¹、4.4 × 10⁻²、8.0 × 10⁻⁴、2.7 × 10⁻⁷、0（本文「0 の個数が、1回ごとにほぼ2倍」）。x₀ = 7 に当てはめた放物線の頂点は 6.125
- **Newton法の失敗**：x₀ = 1.5 は 1.5 → 1.7609 → 1.7347 → 1.7344（丘のてっぺん、f'(1.5) = 0.6、f''(1.5) = −2.3、最初の一歩 +0.26）。x₀ = 4 は最初の一歩 −8 で x = −4 に飛び、左の谷へ
- **引力圏**（−1.5〜7.5 の 200 点）：勾配降下法は 1.711 まで左の谷、1.756 から右の谷。Newton法は左（〜0.761）、右（0.807〜0.897）、山頂（0.942〜3.52）、右（3.565）、左（3.611〜4.198）、右（4.244〜）。検査1・2入りの Newton法は勾配降下法と同じ2分割で、x₀ = 1.5 は左の谷、x₀ = 4 は右の谷
- **scipy.optimize.minimize（x₀ = 1.5）**：BFGS、Newton-CG、trust-exact のすべてが x = 0（f = 1）
- **スタート地点を変えて比べる**（学習率 0.1）：x₀ = 0 は 0 回で x = 0、x₀ = 2 は 17 回で右の谷、x₀ = 6 は 6 回で右の谷。グリッド −1, 0, …, 7 は −1〜1 が左の谷、2〜7 が右の谷
- **ランダムリスタートの表示用の 20 点**：`default_rng(2026)` の一様乱数（−1〜7）を小数 2 桁に丸めてデッキの隠しセルに値で書いた。左の谷 6、右の谷 14、最良は x₀ = 6.74 → x = 5.7656
- **MNIST のネットワーク**（mnist-project、784 → 128 → 10）：パラメータ 101,770 個。2次微分は 101,770² = 1.04 × 10¹⁰ 個、float64 で 82.9 GB（本文「約 1.0 × 10^10 個」「約 83 GB」）
- **練習問題 g(x) = x⁴ − 8x² + 3x**（学習率 0.01）：x₀ = −3 と 0 は x = −2.0879（g = −22.1346）、x₀ = 3 は x = 1.8987（g = −10.1479）

### k-NN と次元の呪い（knn-curse、`tools/measure_knn_curse.py`）

knn-curse は魚のデータを使わない。1 つの作り方（`make_data`）で 2 次元の k-NN から次元を上げ、最後に KD-tree を扱う。デッキは、凍結した点 `P`、1 次元からの最近傍距離 `nn_median`（rng(0)）、`nn_hit`、`more_hit`、魚の k-NN を使わず、下の値を使う。変動係数 `cv_list` と図の点 `pts`・`pts1d`・`pts2d` は、「既存デッキから引き継ぎの検証済み数値」の節に記録した値のまま使う。ツールは生成した値をデッキに焼き付けた値と照合し、違えば止まる。

**データ**（`make_data`）：n 点を [0, 1]^d に一様にばらまく。ラベルは座標の合計が d/2 より大きければ 1、そうでなければ 0。各点のラベルを確率 0.1 で逆にする。

**2 次元の k-NN**：訓練データ 100 点・テストデータ 100 点は、`make_data` を `default_rng(73)` で 1 回実行し、座標を小数 3 桁に丸めてから規則を当て直したもの（逆にした点はそのまま）。seed 73 は、0〜199 の seed のうち、k ごとの Accuracy の曲線（訓練・テスト）が 200 個の平均にいちばん近いもの（1 回の引き方の偶然ではなく、ふつうの形を見せるため）。値はデッキに焼き付けてある。

- 訓練データ：ラベル 1 が 45 点、0 が 55 点、逆にした点 10 点。テストデータ：ラベル 1 が 42 点、0 が 58 点、逆にした点 13 点。同じ座標の点はない
- 規則（座標の合計 > 1）そのものでテストデータに答えると 0.870（本文「当たるのは 87 点」）
- **比較のスライド**（★ = (0.7, 0.6)）：深さ 3 の決定木（`DecisionTreeClassifier(max_depth=3, random_state=0)`）はラベル 1。近い 3 点は `X_train[72, 19, 98]`、ラベル 1・0・1、距離 0.055・0.090・0.107。ラベル 0 の点（19）はラベルを逆にした点。2 対 1 で 1
- **k = 3**：テストデータ 85/100（本文「100 点中 85 点」）。★ の予測は 1
- **k ごとの Accuracy**（訓練／テスト）：1 で 1.000／0.810、3 で 0.890／0.850、5 で 0.890／0.810、9 で 0.890／0.830、15 で 0.860／0.820、21 で 0.880／0.830、31 で 0.860／0.840、51 で 0.840／0.820、71 で 0.830／0.790 → 本文「k = 3〜31 では 0.81〜0.85」「k = 71 で 0.790」。200 seed の平均（テスト）は 0.793／0.836／0.843／0.844／0.838／0.834／0.829／0.817／0.794
- k 番目の近傍で距離が同点になる組はない
- **Tweak**：k = 1 で 81/100、k = 31 で 84/100
- **（参考）`KNeighborsClassifier(n_neighbors=3)`**：`algorithm="auto"` でも `"kd_tree"` でも 85/100。予測は `predict_knn` と全部同じ
- **いちばん近い点までの距離を測る**（訓練データ）：点 0 (0.493, 0.303) の最近傍は点 96、距離 0.078。100 点の中央値 0.052（最小 0.005、最大 0.145）

- **もう一次元特徴量があったとしよう**（3 次元の図だけに使う点 `X3`・`y3`）：`make_data(100, 3)` を `default_rng(0)` で 1 回実行し、座標を小数 2 桁に丸めてから規則（座標の合計 > 1.5）を当て直したもの（逆にした点はそのまま）。ラベル 1 が 56 点、0 が 44 点、逆にした点 10 点

**次元を上げる**（学生セルは seed なし・`eval: false`。スライドの値は、`default_rng(0)` をスライドのループの順に引いた 1 回の実行）：

- **同じ作り方で、特徴量を増やす**（`knn_dims`、k = 3、訓練 100 点・テスト 1,000 点）：2 次元 0.838／3 次元 0.808／5 次元 0.796／10 次元 0.679／20 次元 0.634。各テストデータで規則どおりに答えると 0.900〜0.909（本文「上限は 0.9 ほど」）
- **次元を増やすと、いちばん近い点が遠くなる**（`nn_median`、100 点）：2 次元 0.049／3 次元 0.121／5 次元 0.299／10 次元 **0.692**／20 次元 **1.195**
- **点を 1000 倍に増やしても、追いつかない**（`more_acc`、k = 3、テスト 1,000 点）。規則どおりに答えると 0.883〜0.914。

| 訓練データの点の数 | 2次元 | 5次元 | 10次元 | 20次元 |
|---|---|---|---|---|
| 1,000 | 0.868 | 0.786 | 0.762 | 0.682 |
| 10,000 | 0.876 | 0.839 | 0.783 | 0.705 |
| 100,000 | 0.851 | 0.863 | 0.790 | 0.739 |

**Octree の図**（空間を領域に分けておけば、近くの領域だけ測ればよい／Octree の弱点：領域の中の点の数がそろわない）：3 次元の点 `X3`（100 点）を、15 点より多い領域だけ各軸の中点で 8 つに切る。1 段目の 8 個のうち 2 個がさらに分かれ、領域は全部で 22 個。領域の点の数は 1〜14 点（本文「前のスライドの図では 1 点から 14 点まで」、棒グラフ）。★ = (0.65, 0.4, 0.6) は 2 段目の領域 [0.5, 0.75]×[0.25, 0.5]×[0.5, 0.75]（中は 3 点）に入る。比べて、訓練データ 100 点の KD-tree（葉 5 点以下）は 32 個の領域がどれも 3〜4 点（本文「図の領域は、どれも 3〜4 点」）

**KD-tree**（デッキの `build_kdtree` / `search_kdtree`：点が偶数個なら数えて半々になる 2 点の中点、奇数個なら中央値となる点で分け、軸を順に使い、葉は 5 点以下。分け目までの距離が r より近いときだけ反対側を調べる）：

- 訓練データ 100 点の木：葉 32 個（3〜4 点ずつ）。最初の分け目は特徴量 1 = 0.496
- 3 次元の点 `X3`（100 点）の木（「KD-tree を作る」の 3 次元の図）：葉 32 個（3〜4 点ずつ）。図のセルの `assert` で確認
- ★ の探索：見つかる点は全探索と同じ `X_train[72]`（距離 0.055）。距離を測った点は 100 点中 **15 点**。戻った分け目 10 か所のうち、反対側を調べたのは 4 か所
- ★ の下り方（手順 1）：特徴量 1 = 0.496 で大きい側、特徴量 2 = 0.556 で大きい側、特徴量 1 = 0.751 で小さい側、特徴量 2 = 0.881 で小さい側、特徴量 1 = 0.642 で大きい側。着いた領域は `X_train[80, 78, 19]` の 3 点で、いちばん近い `X_train[72]` = (0.693, 0.545) はこの領域の外、2 回目の分け目（特徴量 2 = 0.556）の反対側にある（ツールで確認）
- **近い k 点を探すように拡張する**（`search_kdtree_k`、★、k = 3）：見つかる 3 点は全探索と同じ `X_train[72, 19, 98]`、r = 0.107。距離を測った点は 100 点中 **21 点**（1 点だけ探すときは 15 点）
- **KD-tree で探した k 点の投票で予測する**（テストデータ 100 点、k = 3）：当たった数 85 / 100 で、予測は `predict_knn` と 100 点とも同じ。距離を測った点は 1 点あたり平均 **13.6 点**（最小 3、最大 28）
- **点を増やす**（`kd_count`、2 次元、新しい点 100 個の平均）：1,000 点で 9.7、1 万点で 11.4、10 万点で 7.6
- **次元を上げる**（`kd_dims`、1 万点、新しい点 100 個の平均）→ 本文「10 次元で約 3 割（3,220 点）、20 次元ではほぼ全部（9,999 点）」「20 次元では、いちばん近い点までの距離（中央値）が 0.92 で、反対側を調べた割合は 100%」

| 次元 | 距離を測った点 | 割合 | いちばん近い点までの距離（中央値） | 反対側を調べた割合 |
|---|---|---|---|---|
| 2 | 11.4 | 0.1% | 0.005 | 9.9% |
| 5 | 96.1 | 1.0% | 0.110 | 39.4% |
| 10 | 3,220.3 | 32.2% | 0.395 | 78.0% |
| 20 | 9,998.5 | 100.0% | 0.916 | 100.0% |

**到達チェック**（魚 120 匹。ツールで、過学習と汎化の回のデータと同じであることを照合）：

- 輝度 2.1〜9.9（標準偏差 1.91）、重さ 1,096〜2,474 g（標準偏差 285.1 g）→ 解答例「重さの差は数百 g、輝度の差は数」
- ランダムな 96/24 の分け方 1000 通り（`default_rng(0).permutation`）で、テストデータの Accuracy の平均は、深さ 3 の決定木 0.756、k = 3 の k-NN が標準化なし 0.681・標準化あり 0.741
- 標準化で上がるのは 656 通り、下がるのは 186 通り、同じは 158 通り。スライドには書かない。分け方によっては標準化しても上がらないので、手順 5 は結果ではなく、距離を決めている特徴量の変化を説明させる
- 決定木の予測が、生の値と標準化後とで全部同じになる分け方は 974/1000（残り 26 通りは一部の予測が違う）
