# 実測ログ — スライド断定数値の出どころ

**ルール**：スライドの断定的な数値・観察 callout は、このログにあるものだけ。
新しい主張はまず `tools/` で測ってここに記録し、それから本文に書く。
（2026-07-11 起票。旧 doc/course-arc.md の §実測ログ を独立させたファイル）

### Moons data and the NumPy networks (nn-logistic, nn-multilayer, nn-deep)

Data: `data/moons.csv`, written once by `tools/make_moons_data.py` (`make_moons(n_samples=200, noise=0.1, random_state=42)` rounded to 3 decimals; 100 points per class; x1 from -1.226 to 2.143, x2 from -0.632 to 1.233). The decks read this file, so the numbers below belong to the rounded data.

Printed output of the decks' own cells, saved by `tools/freeze_cells.py <deck>.qmd --write`:

- **nn-logistic, one neuron, one data point per update** (w = 0, b = 0, lr 0.5, data in file order; accuracy over all data after the epoch): epoch 1 → 86.0%, 5 → 87.5%, 10 → **87.5%** (the boundary figure)
- **nn-multilayer, 2-16-1, one data point per update** (`default_rng(0)`, `W1 = rng.normal(0, 1.0, (16, 2))` with one hidden node per row, data in file order, lr 0.1; accuracy over all data after the epoch): epoch 1 → 88.0%, 10 → 99.0%, 50 → **100.0%** (10,000 updates)
- **nn-deep, 2-8-8-1, one data point per update** (`default_rng(0)`, weights N(0, 1) drawn in the order `W1`, `W2`, `W3`, zero biases, data in file order, lr 0.1; accuracy over all data after the epoch): epoch 1 → 91.0%, 10 → 99.5%, 50 → **100.0%**

Measured by `tools/measure_nn_moons.py` (same code as the decks):

- **One neuron, one data point per update** (lr 0.5, one pass over the 200 points in file order; nn-logistic): the accuracy over all data, recorded before each update as in the deck, goes from 50.0% to 86.0% after the 200 updates and fell in 57 of the 199 steps between records. After 1, 5 and 10 epochs: 86.0%, 87.5%, 87.5%.
- **Two-layer training of nn-multilayer** (the hidden figure cells and the student code are the same: one data point per update in file order, lr 0.1, 50 epochs, weights N(0, 1) with one hidden node per row; accuracy after 50 epochs):
  - 16 hidden nodes without an activation function (seed 0, figure `frz-stacked-linear`): 86.0%, a straight boundary like one neuron's (86.0% after one pass, 86.5% with the full batch).
  - Width and seed:

    | width | seed 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 2 | 86.5% | 86.5% | 87.0% | 86.5% | 86.5% | 87.5% | 89.5% | 89.5% | 89.5% | 86.5% |
    | 4 | 87.5% | 88.5% | 99.0% | 100.0% | 99.5% | 100.0% | 99.5% | 89.5% | 89.5% | 91.0% |
    | 16 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

    The figure `frz-width-boundaries` shows width 2 with seed 6, width 4 with seed 3 and width 16 with seed 0: the seeds were picked so that each panel shows the boundary bending where it crosses the node lines (width 2 with seed 0 ends at a single straight line). Width 4 separates all points only with some seeds, so no slide says that a given width is enough.
  - Tweak slide: width 4 with `default_rng(0)` → 87.5%; with `default_rng(3)` → 100.0%.

- **Three-layer training of nn-deep** (two hidden layers of the same width, ReLU in both; otherwise as nn-multilayer: one data point per update in file order, lr 0.1, 50 epochs, weights N(0, 1); accuracy after 50 epochs):
  - `backward` of the three-layer network against a numerical derivative of every parameter (2-4-4-1, seed 0, first data point, step 1e-6): the largest difference is 1.24e-07.
  - Width of both hidden layers and seed:

    | width | seed 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 90.5% | 90.5% | 100.0% | 99.5% | 89.5% | 100.0% |
    | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% | 100.0% | 100.0% |
    | 16 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

    The deck trains width 8 with `default_rng(0)`, the seed nn-multilayer's code uses; the width was fixed before the run so that the figure `frz-node-lines` has eight lines per layer. The deck says only that the three-layer network is trained by the same procedure. It does not compare the accuracy of a deep and a wide network: on this data both reach 100%, and width 4 fails with some seeds in both.
  - Figure `frz-node-lines` draws, for the network the student cells trained, where the weighted sum of each node is 0: straight lines in layer 1, polylines in layer 2. This holds for any weights (the weighted sum of a layer-2 node is a different linear expression in each region the layer-1 lines cut), so the slide title does not depend on the run.
  - Practice problem of nn-deep: the layer v → 2 ReLU(v) − 4 ReLU(v − 1) applied 1, 2, 3, 4 times to x in [−0.5, 2.5] gives 1, 2, 4, 8 peaks of height 2 (counted once on 300,001 points with a throwaway script; no training, no randomness). The 解答例 cell draws the first three at render, and its table states 1, 2, 4.
  - Slide `peek-deep-segments` of nn-deep (hand-picked weights, no training, no randomness): every hidden layer has three nodes, two of which fold the value u they receive (ReLU(u), ReLU(u − 1), passed on as 2 ReLU(u) − 4 ReLU(u − 1)) while one passes x2 on; the output's weighted sum is x2 − u/2 − 0.25. On x1 in [0, 2] the decision boundary has 2, 4, 8, 16, 32 straight segments with 1, 2, 3, 4, 5 hidden layers (3, 6, 9, 12, 15 nodes), always between x2 = 0.25 and 1.25 (counted once with a throwaway script from the slopes of the boundary on 16,385 points of x1, after checking that the weighted sum is x2 minus a function of x1). The slide draws 1 to 4 hidden layers at render.

`tools/explorer_export.py` trains the same 2-16-1 network on `data/moons.csv` for the explorer (snapshots after 0, 1, 10, 50, 100, 500, 1000, 2000 and 4000 updates: Loss 1.0893, 0.6158, 0.3384, 0.2190, 0.1733, 0.0315, 0.0136, 0.0058, 0.0023), so the explorer shows the numbers of the deck.

### MNIST in NumPy (mnist-project)

Recipe: 784-128-10, ReLU, softmax + cross entropy, weights N(0, 0.01), biases 0, lr 0.5, batch 128, 5 epochs, `np.random.default_rng(0)` for the weights and then for `rng.shuffle(idx)` once per epoch. Data: `data/mnist.npz` (not committed; its four arrays equal the original idx files). The network trains on the first 50,000 training images; the last 10,000 are the validation data, on which every comparison (initial values, Tweak rows, app experiments, rejection threshold, rounding) is made. The test data is read once, after training.

The weight scale is 0.01 rather than 0.1 because of the weight images: both scales reach the same accuracy, but with 0.1 the initial noise stays as large as what is learned and hides the patterns.

The deck's display (`frozen/mnist-project.npz`) and the explorer's weights (`explorer/data_ai.js`) are written by one run of `tools/explorer_export.py`. Two runs on the same machine write identical files, also with 1, 4 and 14 threads; on another machine the last digits may differ (see the header of the tool).

- Per epoch (train Loss / validation accuracy): 0.4331 / 94.74%, 0.1606 / 96.27%, 0.1138 / 96.64%, 0.0866 / 97.10%, 0.0713 / **97.24%**. Test accuracy after training **97.27%** (273 mistakes in 10,000); train accuracy 98.20%. Weights rounded to 4 decimals give the same 97.27%.
- Largest |Z2| during training 25.5, so `np.exp` in the plain softmax stays far from overflow (near 709).
- Before training, first 128 training images, seed 0: weights N(0, 1) → max |Z2| 245.0, Loss 21.41; N(0, 0.01) → max |Z2| 0.02, Loss 2.3034 (ln 10 = 2.3026).
- Confusion pairs on the test data (true → predicted, of 10,000): **9→4 28**, **7→2 13**, 5→3 12, 7→9 10, 5→6 9, 7→1 8; the reverse 4→9 is 0. The heat map prints counts of 8 or more.
- Accuracy per digit (test): 0 98.9%, 1 99.3%, 2 97.2%, 3 97.5%, 4 99.3%, 5 95.4%, 6 97.7%, 7 95.5%, 8 96.6%, 9 **94.9%** (lowest; most often read as 4, 28 images). This is the 解答例 of the 練習問題.
- Most confident mistakes (probability of the wrong class, true → predicted, test index): 1.000 6→1 (2654), 0.999 9→4 (9587), 0.995 6→4 (3520), 0.992 5→6 (9729), 0.991 9→1 (3503), 0.990 2→4 (7886).
- Of the first 8 hidden nodes, two keep the look of their initial noise after training (the 5th and the 7th in the figure); the other six show a pattern.
- The numerical-derivative check on the 3-4-3 network of the deck prints 1.0193 for both values.
- `explorer/data_ai.js` is 778 KB (9 moons snapshots, all MNIST weights rounded to 4 decimals, 16 sample images).

Measured by `tools/measure_mnist.py` (same code; seed 0 unless stated; 5 epochs; accuracy on the validation data, test accuracy after the last epoch for reference only):

| change | train Loss per epoch | validation accuracy per epoch | test after training |
|---|---|---|---|
| recipe | 0.4331 0.1606 0.1138 0.0866 0.0713 | 94.74 96.27 96.64 97.10 **97.24** | 97.27 |
| weights N(0, 1), seed 0 | 1.6746 0.6915 0.5175 0.4274 0.3736 | 78.72 83.34 88.32 89.70 **90.32** | 89.28 |
| weights N(0, 1), seed 1 | 1.4875 0.5354 0.4090 0.3439 0.3048 | 84.58 88.63 89.85 89.91 91.17 | 90.71 |
| weights N(0, 1), seed 2 | 1.5237 0.5565 0.4266 0.3635 0.3217 | 82.13 86.98 89.70 90.07 89.81 | 89.17 |
| weights N(0, 0.1), seeds 0 / 1 / 2 | 0.0647 / 0.0667 / 0.0687 after 5 epochs | 97.13 / 97.20 / 96.26 after 5 epochs | |
| weights N(0, 0.01), seeds 1 / 2 | 0.0719 / 0.0724 after 5 epochs | 97.46 / 96.26 after 5 epochs | |
| full batch (`batch_size = 50000`, 5 updates) | 2.3028 2.2978 2.2922 2.2851 2.2752 | 22.56 40.41 47.22 48.62 **47.34** | 46.14 |
| lr 2.0 | 2.0289 1.9789 1.9857 2.0629 1.9882 | 19.93 21.43 22.14 19.68 21.82 | 21.71 |
| width 8 | 0.6155 0.3413 0.3103 0.3009 0.2829 | 86.29 91.28 91.73 91.97 **92.12** | 91.56 |
| width 32 | 0.4857 0.2011 0.1550 0.1295 0.1113 | 93.03 95.48 94.93 95.90 96.18 | 95.95 |
| width 512 | 0.3893 0.1477 0.1019 0.0772 0.0608 | 94.94 96.55 97.31 97.26 **97.75** | 97.65 |
| without `/ 255` | nan from the first epoch | 9.91 | 9.80 |

- 20 epochs with the recipe (epochs 1, 5, 10, 15, 20): train Loss 0.4331, 0.0713, 0.0313, 0.0141, 0.0070; validation accuracy 94.74%, 97.24%, **97.75%, 97.99%, 98.03%**; train accuracy 99.97%. The Tweak slide states that the train Loss keeps falling while the validation accuracy almost stops rising.
- The Tweak slide uses the rows N(0, 1) seed 0, full batch, widths 8 and 512, and 20 epochs. Slides state none of the rows that depend on another seed.
- Take-home code (photo of a digit): checked with test image 3 (a 0) saved as a PNG, enlarged and placed off-centre on a white sheet; it prints 予測: 0. (Checked with the earlier network trained on all 60,000 images; not rerun.)

### Using the trained network (digit-app, digit-arena)

The network is the one of mnist-project (test 97.27%, validation 97.24%, parameters with 4 decimals in `data/model.json`). Experiments that compare settings use the validation data (the last 10,000 training images); training with added images uses the first 50,000. Printed output of the decks' cells, saved by `tools/freeze_cells.py <deck>.qmd --write`:

- **Validation images moved to the right** (digit-app, `np.roll`): 0 to 4 pixels → 97.24, 94.82, 79.83, 53.73, 31.26%. Moved by 4 and centred again by the centre of mass → 97.10%.
- **Validation images turned counter-clockwise** by 0, 15, 30, 45 degrees (digit-app): 97.24, 93.31, 76.61, 49.80%. After training on the 50,000 images plus one copy each turned within ±30 degrees: 97.67, 96.75, 93.23, 80.03%.
- **How far the copies are turned** (digit-app; validation accuracy / 6 read as 9 / answer to the lying 6): ±15 → 97.49% / 0.00% / 2, ±30 → 97.67% / 0.00% / 7, ±45 → 97.10% / 0.00% / 2, ±90 → 96.65% / 0.00% / 3, ±180 → 95.62% / 0.83% / 5. The accuracy falls from ±30 on, not from ±15. One training run each (seed 0, angles from `default_rng(1)`); slides state none of the answers to the lying 6.
- **The lying 6** (`data/lying-six.png`, written in the app): 2 with 70.6%, 4 with 13.3%, 7 with 10.0%. Turned clockwise by 60 degrees → 6 with 88.3%; turned counter-clockwise by 120 degrees → 9 with 97.0% (digit-arena, drawn at render).
- **Test images turned by 180 degrees** (the 練習問題 of digit-app, an analysis of the final network): 30.39%; most frequent answer per digit 0→0 40.8%, 1→1 86.7%, 2→0 30.3%, 3→8 60.5%, 4→4 51.2%, 5→5 55.5%, 6→9 65.3%, 7→6 74.4%, 8→8 35.4%, 9→6 78.0%.
- **Parameters rounded to d decimals** (digit-arena, validation): 4 → 97.24%, 3 → 97.25%, 2 → 97.28%, 1 → 96.50%, 0 → 9.91%. W1 ranges from -0.604 to 0.423 and W2 from -1.032 to 0.944; with 1 decimal 83.6% of the parameters are 0, with 0 decimals 99.9%.
- **Answers only when the largest probability reaches the threshold** (digit-arena, validation; share answered / accuracy of the answered): 0.5 → 99.3% / 97.59%, 0.7 → 97.0% / 98.52%, 0.9 → 92.5% / 99.38%, 0.99 → 78.4% / 99.87%.
- **Images that are not digits** (digit-arena, drawn by the frozen cell): uniform noise → 8 with 67.5%, all black → 8 with 92.4%, the inverted test image 0 (a 7) → 5 with 77.4%. The reject slide names the all-black image as the one a threshold does not stop.
- **7x7 erasure** (digit-arena; analysis of the final network on test images 3, 2, 1, 18, 4, 15, 11, 0, 61, 7 for the digits 0 to 9): smallest probability of the true digit 0.051, 0.049, 0.001, 0.000, 0.294, 0.130, 0.575, 0.870, 0.003, 0.001; the answer of the 7 changes at no position.
- `data/model.json` (837 KB) equals the file the student code of mnist-project writes. The explorer, the app and the judging page share one forward pass (`explorer/digit-model.js`).

Measured by `tools/measure_augment.py` (validation accuracy as is / turned +30 / turned -30 / thicker strokes): baseline 97.24 / 76.61 / 64.53 / 89.82%; + turned within ±15 97.49 / 86.01 / 80.57 / 92.21%; ±30 97.67 / 93.23 / 93.09 / 91.64%; + thinner or thicker copies 97.67 / 79.02 / 66.74 / 96.16%; + turned within ±30 and thinner or thicker 98.05 / 92.05 / 93.18 / 96.64% (the second sample entrant, `explorer/data_more.js`, test accuracy 97.98%); starting from the saved parameters, 1 epoch of ±30 97.40 / 90.57 / 90.48 / 85.76%, 2 epochs 97.06 / 91.77 / 89.77 / 84.26%.

Not measured: the effect of adding a student's own digits (no real handwriting available). The slide states no effect.

Measured by `tools/measure_inference.py` (the recipe network, on the validation data), not on slides: averaging the probabilities of 5 networks from different seeds 97.80% (single networks of seeds 0-19 96.26 to 97.47%), averaging the parameters of 5 networks instead 77.06%; 32 of 128 hidden nodes removed 95.03%; images averaged over 2x2 blocks 96.67%; black and white inverted 3.32%; of 1,000 images of uniform noise 972 read as 8, 4.1% of all with a probability above 0.9.

### エッセンススライドの検算数値

- Softmax motivation (mnist-project): Z = (2.0, 1.0, -1.0) → sigma per value (0.881, 0.731, 0.269), sum 1.881; divided by the sum 2.0 → (1.0, 0.5, -0.5). Z = (5.0, 10.0) → sigma (0.99331, 0.99995), divided by their sum (0.498, 0.502); e^Z (148.41, 22026.47), divided by their sum (0.0067, 0.9933). Two-class softmax equals sigma(Z1 - Z0) (checked numerically).
- Two-node combination slide (nn-multilayer): h1 = σ(10 x1), h2 = σ(10 x2), p = σ(10 h1 + 10 h2 − 15); with h1, h2 at 0 or 1, z = −15, −5, −5, 5 and p = 0.0000 (3.1e−7), 0.0067, 0.0067, 0.9933. Without σ in the hidden nodes the same weights give z = 100 x1 + 100 x2 − 15
- Fold-bend slide (nn-multilayer, the hand-computed network of the Forward slides): where h1 > 0 and h2 = 0, Z2 = 0.15 x1 - 0.1 x2 - 0.05; where both are positive, Z2 = 0.27 x1 - 0.28 x2 - 0.05 (both checked against the network on 20,000 random points); where h1 = 0, Z2 <= -0.1. The boundary bends at (0.6, 0.4), on the fold of h2.
- Softmax example (mnist-project): Z = (2.0, 1.0, 0.1) → e^Z = (7.389, 2.718, 1.105), sum 11.2125, P = (0.659, 0.242, 0.099); cross entropy of the first class −log 0.659 = 0.417, and −log(1/3) = 1.099 for three equal probabilities
- pytorch-intro (reference deck; output saved by `tools/freeze_cells.py pytorch-intro.qmd --write`, `torch.manual_seed(0)`, CPU, 4 threads; a second run on the same machine saved the same text): autograd on the 2-2-1 example gives the gradients of nn-multilayer (−0.2438, −0.1219, −0.1463, −0.4875); moons 2-16-1 with SGD lr 0.5 → Loss 0.0024, 100.0% after 4000 epochs; MNIST 784-128-10 with SGD lr 0.5, batch 128, trained on the first 50,000 training images → validation accuracy 95.05, 96.78, 97.34, 96.91, 97.57% per epoch; with a second hidden layer of 64 → 95.66, 96.36, 97.00, 96.21, 97.62%. No slide states these numbers in its text
- Worked example of nn-logistic (one neuron, x = (1.0, 0.5), y = 1, w = (0.3, −0.2), b = 0.1, lr 0.5): z = 0.3, p = 0.574443, ℓ = 0.554355, delta = −0.425557, d_w = (−0.425557, −0.212779); after the update w = (0.512779, −0.093611), b = 0.312779, p = 0.685411, ℓ = 0.377736. Exercise (batch of A and x = (−1.0, 2.0), y = 0): p_B = 0.354344, d_w = (−0.389951, 0.247954), d_b = −0.035607, w = (0.494975, −0.323977), b = 0.117803
- Worked example of nn-multilayer (2-2-1, one data point as a column X = (1.0, 0.5)ᵀ, y = 1, W1 = [[0.3, −0.2], [−0.4, 0.6]] with one hidden node per row, b1 = (0.1, 0)ᵀ, W2 = [[0.5, −0.3]], b2 = −0.1, lr 0.1): Z1 = (0.3, −0.1)ᵀ, H = (0.3, 0)ᵀ, Z2 = 0.05, P = 0.512497, ℓ = 0.668460; delta2 = −0.487503, d_W2 = (−0.146251, 0), delta1 = (−0.243751, 0)ᵀ, d_W1 = [[−0.243751, −0.121876], [0, 0]]; after one update with lr 0.1, W1 = [[0.3244, −0.1878], [−0.4, 0.6]], b1 = (0.1244, 0)ᵀ, W2 = [[0.5146, −0.3]], b2 = −0.0512, and P = 0.5328 (ℓ = 0.6296). The printed output of the deck's cells shows the same values
- Exercises of nn-multilayer on the same network (columns written as tuples): X = (−1.0, 1.0), y = 0 → Z1 = (−0.4, 1.0), P = 0.4013, delta1 = (0, −0.1204); X = (0.5, 1.0), y = 0 → Z1 = (0.05, 0.4), Z2 = −0.195, P = 0.4514, delta1 = (0.2257, −0.1354)
- GD 1D 図（optimization-gradient-descent）：f=x²−4x+3 では更新後の最小点 x=2 からのずれが $(x_{\mathrm{new}}-2)=(1-2\alpha)(x-2)$。α=0.1／0.35／0.75／1.1 の倍率は **0.8／0.3／−0.5／−1.2**（順に、遅い単調収束／速い単調収束／振動しながら収束／振幅が拡大して発散）。x₀=0・α=0.3 は7回更新後に |f′(x)|=0.0065536 < 0.01
- GD 3D 図（optimization-gradient-descent）：f=w₁²+3w₂²、lr 0.25 → 縮小率は w₁ 方向 0.5、w₂ 方向 **−0.5**（符号反転＝ジグザグ）
- GD 学習率 Tweak（optimization-gradient-descent、x₀=0、最大10回）：lr=0.01 は10回後 x=0.3659（x=2 に届かない）／0.75 は9回で停止、x=2.0039／**1.0 は x=4 と 0 を往復**（倍率 −1）／1.1 は10回後 x=−10.3835
- GD 2変数の手計算と実装例（optimization-gradient-descent）：初期値 (−4, 2)、lr 0.25 → ∇f=(−8, 12)、1回更新で (−2, −1)、f は **28 → 7**。6回更新後 (−0.0625, 0.03125)、f=0.0068
- 引力圏 3D 図（付録）：f=(w₁²−1)²+0.5w₂²、lr 0.1・60歩 — スタート w₁=±0.1 で別の谷（w₁=±1）に収束
- 標準偏差の例（clustering-kmeans「（参考）標準偏差とは」）：x=(2,4,4,4,5,5,7,9) → 合計 40・平均 5、偏差 (−3,−1,−1,−1,0,0,2,4)（合計 0）、偏差²の合計 32、分散 4、標準偏差 2（`np.std` の ddof=0 と一致）
- 座標の正規化の例（clustering-kmeans「（参考）画像の座標の正規化」）：x=480 px → 横幅 1920 px では (480−960)/1920 = −0.25、横幅 640 px では (480−320)/640 = 0.25。図の赤い点 (480, 120) は 640×480 の画像で (0.25, (120−240)/480 = −0.25)

### 第1幹 Tweak の実測（2026-07-11、Tweak の観察 callout はここから）

- **1d 閾値**（20+20匹）：t=1000 → TP20/FP20、Recall **100%**・Precision 50%・Accuracy 50%。t=2500 → TP0、Recall 0%。t=1600 → Acc 72.5%／t=1800 → 77.5%／t=2000 → 65.0%
- **1d コスト**：C_FP=10000/C_FN=500 の最適は **2000g**（¥26,000）。入れ替えて C_FP=500/C_FN=10000 だと最適は **1600g**（¥34,000）に反転
- **1d ROC と AUC**（2026-11-16、デッキの「ROC曲線を描くコード」と「AUC」のセル。閾値は 40 匹の最小値 1099g から最大値 + 1 の 2475g まで 1g 刻み）：重さの AUC **0.805**（デッキのセルは ROC 曲線の隣り合う 2 点の台形の和。400 組中 322 組で Salmon のほうが重い割合とも一致、同じ重さの組は 0。デッキの非表示セルの `assert`）。1600g は (FPR 0.40, TPR 0.85)、1800g は (0.20, 0.75)、2000g は (0.10, 0.40)。「ROC曲線の見方」のスライドの良い例・悪い例は正規分布 N(2.5, 1) と N(0.5, 1) を N(0, 1) と比べた式の曲線で、データではない
- **2d 交互分割の決定木の ROC と AUC**（2026-11-16、classification-2d-boundaries の「決定境界」「決定木の ROC 曲線と AUC」のセル、80 匹すべて＝学習に使ったデータ）：4 つの領域は 1 匹（Salmon の割合 1.00）、31 匹（1.00）、37 匹（0.05）、11 匹（0.55）。スコアは 3 通りで、ROC 曲線は 4 点。AUC **0.963**（本文「スコアは 4 通り以下」）
- **k-NN の ROC と AUC**（2026-11-16、knn-curse の「k-NN の決定境界」「k-NN の ROC 曲線と AUC」のセル、テストデータ 100 点）：★ のスコア（k = 3）0.667。AUC は k = 1 で **0.797**、k = 3 で **0.879**、k = 31 で **0.844**。k = 1 はスコアが 0 と 1 だけで、曲線は 1 か所で折れる（本文の値はセルの出力を埋め込み）
- **2d 人が決めた閾値の縦線**（輝度 < t → Salmon、80匹）：t=4.8 → **87.5%（誤り10匹）**、t=5.5 → 86.3%（11匹）、t=6.2 → 85.0%
- **2d 輝度の総当たり**（全ユニーク値47個中、片側が空になる最小値を除く46候補。2026-08-15 実測）：加重平均ジニ不純度の最小は**輝度 5.00（0.167）**、この縦線の誤分類は **8匹（正答率 90.0%）**。t=5.5 のジニは 0.237
- **2d 決定木の訓練精度**（rs42）：深さ2 → 90.0%、3 → 97.5%、4 → 97.5%、5 → 98.75%、**6 → 100%**、無制限 → 100%
- **評価 ホールドアウトの運**（ロジスティック、test_size=0.2）：rs=42 → train 80.2%/test **79.2%**、rs=0 → 78.1%/83.3%、rs=1 → 76.0%/**91.7%**。test_size=0.5（訓練60匹）→ 83.3%/78.3%。深さ無制限の木は rs=42 で train 100%/test 62.5%
- **評価 交差検証**：cv=5 → 平均 0.792 ± 0.026、cv=10 → 平均 0.800 ± **0.085**（fold あたり12匹）
- k-means の値は下の「k-means 自前実装」の節へ移した（2026-11-01。旧 sklearn 版の3行はそこで置き換え）

### k-means 自前実装（clustering-kmeans、2026-11-01 実測、2026-11-10 配列2本・データ凍結のあと再実測、`tools/measure_clustering_kmeans.py`）

デッキは sklearn を使わず、distance / assign / update / init_centroids / kmeans / sse / kmeans_best を自前実装する。2026-11-10 からデータは行列ではなく1次元配列2本（輝度と重さ、または横と縦の座標）で持ち、関数もそれを受け取る（行列は旧 sklearn 版の名残で、`axis=0`・行の取り出し・ブロードキャストを増やすだけだった。行列は（参考）scikit-learn のスライドで `np.column_stack` で作るだけ）。手順1（`init_centroids`、ランダム）と手順2〜4（`kmeans`、初期重心を受け取る）を分けたので、初期重心を固定すれば結果は毎回同じ。学生のコードの手順1は seed なしのランダムのままにし、スライドに出る出力と図は固定値で作る（下の「表示用の固定値」）。

本文の書き方（2026-11-10 著者指摘、doc/deck-code.md の規約）：実行ごとに変わることは書かない。ランダムな初期値での成功率・頻度（旧「1000回中4割ほど（406回）」「4割ほど／8割ほど／ほぼ毎回」）は本文から外した。以下の頻度は、性質（「良い答えに着く保証はない」「回数を増やすほど着きやすい」）の裏付けとしてだけ記録する。乱数で作るデータは一度だけ生成してデッキに値で書き、図や本文が指す初期値は seed ではなく点の番号・座標で書く。

データ：80個の点は `brightness` と `weights` の2本。中身は前回までの Salmon 40匹 → Sea bass 40匹を `np.random.default_rng(0).permutation(80)` で混ぜた固定順。2026-11-10 に「種類のラベルと見比べる」スライドを削除した（ラベルのない回でラベルと照合するのは前提と矛盾し、後続でも使わない）ので、デッキに `y_true` はなく、種一致は測らない。同日、デッキ本文から「魚」「匹」も外した（データ1個＝点、数え方は「個」）。ツールは .qmd から `brightness`・`weights`・`bx`・`by`（山データ。スライドと Tweak 土台の2か所が同一であることを assert）・`init_A`・`init_B`・`cx_moved`・`cy_moved` を読み、スライドの1点ずつの `assign` と計測用のベクトル化 `assign` が同じ labels を返すことも確認する（450初期値）。

用語：デッキは inertia ではなく **SSE**（Sum of Squared Errors、クラスタ内二乗和）と呼ぶ（2026-11-01 改名。inertia は scikit-learn の属性名 `inertia_` 由来で、学生には通じない）。量は同じ。

- **標準化の値**：輝度は平均 5.60・標準偏差 2.25、重さは平均 1718.86・標準偏差 320.60。先頭3個の z は輝度 (1.87, −1.33, −1.07)、重さ (−0.70, 0.66, −0.45)
- **スケールなし k=2（1回）**：3000回すべて同じ分割（38/42個）。重さの閾値1本と 100% 一致（真横の輪切り）、収束 2〜9周、重心 (6.82, 1434) と (4.50, 1977)
- **標準化 k=2（1回）**：3000回中 1510回が SSE 67.79（38/42個）、1079回が 67.82（36/44）、406回が 67.82（37/43）、5回が SSE 132.84 の悪い分割。収束 2〜11周
- **空クラスタ**（標準化、1回、各 k 5000回）：k=2 0.02%、k=3 0.18%、k=4 0.14%、k=5 0.22%、k=6 0.56%、k=7 0.74%、k=8 0.92%。エルボー法（k=1〜8 を各10回）では、この割合から計算すると1レンダリング中に4回に1回ほど起きるので、`update` は「メンバーが1つもないクラスタは重心を動かさない」規則を持つ。最大周回数 28（k=5）
- **エルボー**（標準化、各 k で `kmeans_best`（n_init=10）、1000レンダリング、2026-11-10）：誤差と SSE の導入を初期値 A/B の比較へ移したので、エルボー法のスライドはランダムリスタートの後ろ（Tweak の次）に置き、`kmeans_best` を使う（2026-11-08 の `kmeans` 1回版は、SSE が k を増やして上がるレンダリングが 24.7% あった）。中央値 k=1 160.00、k=2 67.79、k=3 49.17、k=4 36.25、k=5 25.88、k=6 22.09、k=7 19.28、k=8 16.65（k=2 は最大でも 67.82。（参考）scikit-learn スライドの「自作の kmeans_best と同じ 67.79」）。k=1→2 の落ち幅が一番大きいのは 1000回すべて（落ち幅の最小 92.18、k=2 以降の落ち幅の最大 18.65。本文「このデータでは k=2 で折れている」）。k を増やして SSE が上がるレンダリングは 0回
- **5つの山データ（凍結、2026-11-10）**：初期値・SSE 比較・ローカルミニマム・ランダムリスタート・Tweak の区間で使う（2026-11-08 に「3つの山」から置き換え。3つの山は悪い答えの谷が浅く、少し動かすと抜けてしまった）。`default_rng(1)`、中心 (0,0),(4.5,0.5),(9,0),(2,4.5),(7,5)、σ=0.6、点の数 140/100/60/60/40 で一度だけ生成し、小数1桁に丸めて `bx`・`by` としてデッキに値で書いた（山データのスライドと Tweak 土台）。k=5
   - 最良 SSE 275.79。山ごとに1クラスタの分け方と一致（1000初期値すべてで「最良 ⇔ 山ごと」を確認）。Tweak の「SSE 275.79」
   - 最良以外の答えの SSE：最小 868.8（最良の 3.15倍）、中央値 916.2、最大 1741.3（Tweak のチェックポイント「SSE がずっと大きい」）
   - 初期値 A＝点 [94, 32, 225, 157, 356]（旧 seed 2 の並べ替えの先頭5個）：SSE 868.81。左下の山（140点）が 59/81 に割られ、上の2つの山（60点と40点）が1つのクラスタにまとまる（上の山の1点だけ左下側のクラスタ）。初期値 B＝点 [132, 309, 341, 196, 246]（旧 seed 0）：SSE 275.79、山ごとに1クラスタ。比 3.15（SSE スライドの出力 868.8 / 275.8、本文「B の SSE は A のおよそ 3 分の 1」）
   - 「SSE を下げていき」スライド：学生のコードはランダムな出発点（`eval: false`）。ランダムな出発点から4周を3000回試し、表示される SSE（小数2桁）は assign 後・update 後のどこでも一度も増えなかった（「結果」callout「一度も増えていない」「増えないことはどの出発点でも同じ」）。理屈でも保証される（assign は各点の誤差を、update はクラスタ内の二乗和を最小にする）。スライドに出る出力は、隠しセルで初期値 A から回したもの：1902.20 → 1192.00 → 1007.12 → 876.24 → 869.15 → 868.92 → 868.92 → 868.89
   - ローカルミニマムの図：A の各周の update 後の SSE は 1192.0 → 876.2 → 868.9 → 868.9 → 868.8 → 868.8 → 868.8（7周目で停止）。動かした重心は凍結値 `cx_moved`=(0.5, −2.3, 10.0, 5.2, 4.2)、`cy_moved`=(2.1, −0.4, 1.4, 2.1, 5.2)（A の停止位置に `default_rng(6)` の N(0, 1.0) を足して1桁に丸めたもの）。動かした直後 1765.8、そこから 1058.7 → 868.4 → 787.1 → 454.5 → 275.8 → 275.8 で最良に着く
   - ランダムリスタートの棒グラフ：10組の初期値を点の番号で凍結（旧 seed 0〜9 の並べ替えの先頭5個。1本目が B、3本目が A）。275.8, 917.3, 868.8, 275.8, 906.5, 948.1, 906.6, 275.8, 1603.3, 908.6（最小 275.8 が3本）
   - 頻度（本文には書かない。「良い答えに着く保証はない」「回数を増やすほど着きやすい」の裏付け）：1回で最良に着くのは 1000初期値中 405回。`kmeans_best` で最良に着くのは n_init=1 で 2000回中 43.2%、n_init=3 で 80.5%、n_init=10 で 1000回中 99.6%
- **4点の練習問題**（`kmeans(px, py, cx, cy)`）：初期重心 (0,0),(0,2) → labels [0,1,0,1]、重心 (2,0),(2,2)、SSE 16.0、2周。初期重心 (0,0),(4,0) → labels [0,0,1,1]、重心 (0,1),(4,1)、SSE 4.0、2周
- **表示用の固定値（2026-11-10、doc/deck-code.md「Fixed display, random student code」）**：学生のコードがランダムな箇所は `eval: false` で見せ、スライドの出力と図は、ランダムな部分を固定値に置き換えた隠しセルで作る。2回レンダリングして、17枚の図と15個の出力がすべて一致することを確認した
   - 手順1〜4：初期重心は点 [6, 48]（輝度 6.4・重さ 1381 と 輝度 2.8・重さ 2240）。5周で止まり、38/42個の真横の輪切り（ランダムな3000回と同じ分割。「これは失敗」）
   - スケールを揃えて再挑戦：同じ点 [6, 48] から。4周で止まり、SSE 67.79（38/42個。ランダムな1回で一番多い分割）
   - ランダムリスタートの出力：凍結した10組（棒グラフと同じ）の最小 275.79
   - エルボー法：学生のコードを `np.random.seed(0)` で1回回した値を凍結。160.0, 67.79, 49.17, 37.18, 25.88, 22.22, 18.81, 16.93（ツールがデッキの値と一致することを assert）
   - 限界の図（同心円・三日月、k=2）：初期重心を点の番号で固定（同心円 [0, 45]、三日月 [0, 1]）。どちらも `kmeans_best` 100回の最小 SSE（70.5951、79.1567）と同じ答えに着く。正解との一致は同心円 52.0%、三日月 78.5%（本文は「苦手」とだけ書く）

### 既存デッキから引き継ぎの検証済み数値

- logistic-regression（旧 nn-single-unit）：−log(0.4)≈0.92、−log(0.99)≈0.01（本文掲載済み・監査済み）
- logistic-regression 学習しながら正答率を表示するループ（魚80匹を標準化し Salmon・Sea bass を交互に並べた順、w = 0、b = 0、lr 0.5、1データずつ更新、更新後に全データの正答率）：最初の10データでは 85.0, 90.0, 85.0, 88.75, 85.0, 87.5, 87.5, 87.5, 88.75, 90.0%（下がるのは2回）。80データ全部では下がるのが11回、最大 96.25%、最後 95.0%（Tweak の「途中で下がる瞬間が何度もある」の根拠）
- logistic-regression 線形性の例・練習問題1：f(3)=15=5+10（5x）、f(0)=2（3x+2）、f(3)=9≠1+4（x²）、加法性成立（2x₁−x₂）— 2026-07 検証済み
- 過学習と汎化（2026-10-25 実測、`tools/measure_classification_evaluation.py`。指標は Salmon を正例とした Precision / Recall、木は rs42、分割は test_size=0.2・rs42 → 96/24、テストは Salmon 13・Sea bass 11）：同一データ P 1.000 / R 1.000／ホールドアウト 訓練 P 1.000 / R 1.000・テスト **P 0.643 / R 0.692**（TP 9・FN 4・FP 5・TN 6、無制限の木の葉は28枚）／深さ別テスト：1 → P 0.733 / R 0.846、2〜4 → **P 0.846 / R 0.846**、5 → 0.667 / 0.769、6 → 0.615 / 0.615、7以降 → 0.643 / 0.692（訓練 P は深さ7、R は深さ11で 1.000）／seed 0〜4 テスト P 0.818・0.444・0.818・0.727・0.900、R 0.643・0.500・0.562・0.615・0.692／rs4 P 0.900 / R 0.692／test_size=0.5（訓練60）P 0.710 / R 0.667／CV5（全120）Recall 0.633±0.180（folds 0.75, 0.917, 0.5, 0.417, 0.583）・Precision 0.591±0.076／CV10 Recall 0.650±0.229・Precision 0.692±0.167／fold 構成（テスト側 Salmon, Sea bass）：KFold は (24,0)(24,0)(12,12)(0,24)(0,24)、StratifiedKFold は全て (12,12)
- 過学習と汎化 深さ選択（同スクリプト [H]）：訓練96匹内の 5-fold CV 平均 Precision は深さ1〜10 で 0.676・0.767・0.747・0.690・0.736・0.693・0.709・0.720・0.737・0.737 → 最大は**深さ2**、深さ2の木のテスト P 0.846 / R 0.846。平均 Recall は 0.682・0.749・0.827・0.687・0.769・0.729・0.729・0.773・0.833・0.833 → 最大は深さ9（10 と同値）、テスト P 0.643 / R 0.692（無制限の木と同じ）。cv=10 で Recall 選択なら深さ6。旧 Accuracy ベースの記録（2026-07／2026-10-12）はこの日付の記録で置き換え
- 過学習と汎化 分割を固定しない方針（2026-10-27、sklearn 1.9.0・numpy 2.4.6、木は rs42、テスト24匹）：本編の分割は seed なしの `np.arange` ＋ `np.random.shuffle`（レンダリングごとに変わる）。本文には分割によらない主張だけを書く。上の2行のうち分割に依存する値（ホールドアウトのテスト成績・混同行列・深さ別テスト・seed 別・rs4・test_size=0.5・深さ選択の結果）は本文から外した。全120匹での CV（層化・shuffle なし）と fold 構成の値は分割に依存しないので、引き続き本文で使う。根拠はランダム分割 300 通り（深さ2〜4の行のみ 1000 通り）での成立率：
  - 本文で使う主張：テストに両種が入る 100%／無制限の木がテストで満点にならない 100%／無制限の木の訓練−テスト差 > 深さ2の差 98.7%／無制限の木で FN と FP が両方出る 96%（本文は「多い」）／Precision 選択と Recall 選択で深さが異なる 86%（本文は「多い」）
  - 使わない主張：深さ2〜4のどれかが P・R とも無制限を上回る 49.7%／CV(Precision) で選んだ木のテスト平均(P,R)が無制限を上回る 43.7%
  - 深さ別テスト平均（300 通り）：P は深さ1〜8・無制限で 0.696〜0.732 とほぼ平ら、R は深さ2〜3 で 0.79〜0.80、無制限 0.707。CV(Precision) で選んだ木のテスト平均は P 0.736 / R 0.700（無制限 0.725 / 0.709）。無制限の木のテスト P は 5〜95% で 0.50〜0.91、R は 0.455〜0.909 → 本文「24匹のテストでは分割の揺れのほうが深さの差より大きい」の根拠
  - レンダリングに UndefinedMetricWarning（Salmon と予測した魚が0匹）が出る分割は 0.7%
  - 決定木の `random_state` も両分類デッキ（2d・本デッキ）から削除（2026-10-27）。2d の魚80匹と iris では木が seed によらず同一なので、2d の記録値はそのまま有効。本デッキの全120匹 CV は木の seed で揺れる（CV5 平均 R 0.600〜0.667・P 0.571〜0.647、200 seed）ので数値は本文から外した。本文の「CV 平均でも満点よりずっと低い」「cv=10 は fold ごとのばらつきが cv=5 より大きい」は 200/200 seed で成立
- 過学習と汎化 交差検証を自前のコードに変更（2026-10-27、同スクリプト [J][K]、並べ替え・木の seed とも試行ごとに変える 1000 通り）：本編の交差検証は `cross_val_score` をやめ、並べ替え後に `np.arange(n) % k` でグループ番号を振る書き方にした（`cross_val_score` は（参考）スライドへ）。上の行の「全120匹での CV（層化・shuffle なし）」の値と 200 seed の成立率は、もう本文の根拠ではない
  - 全120匹・無制限の木の 5-fold 平均：P は 0.610〜0.840（中央値 0.720、sd 0.037）、R は 0.587〜0.841（中央値 0.712、sd 0.041）→ 本文「平均しても満点よりずっと低い」は 100%
  - 同じ並べ替えでの 96/24 ホールドアウト1回：P sd 0.128（0.333〜1.000）、R sd 0.134 → 本文「1回の分割より偶然に左右されにくい」の根拠（5-fold 平均の sd はその約 1/3）
  - k=10 のグループごとの成績の幅（max−min）が k=5 より広い（P・R とも）：91.7%、sd で比べると 83.6% → 本文は「広がることが多い」
  - k=10 の1グループ（12匹）の Salmon：中央値 6、5〜95% で 3〜9 → 本文「Salmon 6匹前後」
  - Precision か Recall が定義できないグループ（予測 Salmon 0匹か正解 Salmon 0匹）：k=5 は 0/5000、k=10 は 3/10000
  - 訓練96匹内の自前 5-fold で深さを選ぶと、Precision 選択と Recall 選択で深さが異なるのは 84.8% → 問題2の解答例「違うことが多い」。Precision で選ばれる深さは 1:218・2:283・3:212・4:68・5〜10 は計 219
- 過学習と汎化 交差検証を訓練データの中へ移す（2026-10-27、同スクリプト [L]、1000 通り）：ハイパーパラメータの節を立て、交差検証は訓練96匹の中で回す（外すグループは検証データ）。直前の行の全120匹での値（[J]）は本文の根拠から外れ、こちらに置き換え。深さ選択の成立率（[K]、84.8%）はもともと訓練96匹の中の値なので有効
  - 訓練96匹・無制限の木の 5-fold 平均：P 0.547〜0.883（中央値 0.717、sd 0.049）、R 0.511〜0.850（中央値 0.702、sd 0.053）→ 本文「平均しても満点よりずっと低い」は 100%
  - 訓練96匹を 76/20 に1回分ける：検証 P sd 0.146（0.250〜1.000）、R sd 0.149 → 本文「1回の分割より偶然に左右されにくい」の根拠（5-fold 平均の sd はその約 1/3）
  - 検証データ20匹の Salmon：中央値 10、5〜95% で 7〜13 → 本文「10匹前後」「1匹の見逃しで Recall が約 10%」
  - k=10 のグループは 9〜10匹、Salmon 中央値 5（5〜95% で 2〜7）→ 本文「9〜10匹（Salmon 5匹前後）」。グループごとの成績の幅が k=5 より広い（P・R とも）：max−min で 90.8%、sd で 87.3% → 本文「広がることが多い」
  - Precision か Recall が定義できないグループ：k=5 は 0/5000、k=10 は 28/10000（Tweak の k=10 で、1回の実行に1グループ出る見込みはおよそ 3%。sklearn の UndefinedMetricWarning が出て値は 0 になる）。76/20 の1回分割は 0/1000
- 過学習と汎化 深さ無制限の木を本文から外す（2026-10-27）：主題を「深さをどう選ぶか」に一本化し、全データで学習した無制限の木・テストでの無制限の木・境界図を削除。交差検証の実演（1回分けるだけでは揺れる・5-fold のコード）の木は深さ3にした。[L] は無制限の木で測った値で、深さ3では測り直していない。分木の深さに依存しない値（検証20匹の Salmon 数、k=10 のグループの匹数と Salmon 数）はそのまま有効。「1回の分割より偶然に左右されにくい」「k=10 で幅が広がることが多い」は無制限の木での成立率を根拠に残している。「平均しても満点よりずっと低い」は本文から削除
- 次元の呪い（dimensionality-pca、rng(0)、100点）：最近傍距離の中央値 1次元 0.003／2次元 0.042／3次元 0.121／5次元 0.306／10次元 **0.703**／20次元 1.195（2026-10-12 再計算。本文の旧記述 0.67 は誤りだったので 0.70 に修正）
- 次元の呪いの乱数データ凍結（dimensionality-pca、2026-11-10、`tools/measure_dimensionality_pca.py`。2026-11-14 に `tools/measure_knn_curse.py` へ改名、下の k-NN と次元の呪いの節）：学生に見せる2つのセル（最近傍距離、距離の変動係数）は seed なし・`eval: false` で、スライドの出力と図は非表示セルに値で書いた凍結結果から描く。最近傍距離は上の6値。図だけに使う点（中央50%の図の60点、疎の図の20点＋20点）も小数2桁の配列で凍結
- 準備／距離を測るの2次元の点（dimensionality-pca、2026-11-10）：上の rng(0) の実行で2次元のときに引いた100点を小数3桁に丸め、`P` として準備スライドの非表示セルに凍結。点 0 (0.480, 0.232) の最近傍は点 63、距離 **0.070**。100点の最近傍距離の中央値 **0.042**（最小 0.006、最大 0.224）。本文「2次元では 0.04 ほど」の根拠
- 距離の集中（dimensionality-pca、legacy `np.random.seed(42)`、一様2000点と1点の距離）：変動係数 1次元 0.689／2次元 0.451／3次元 0.357／5次元 0.265／10次元 0.177／20次元 0.126／50次元 0.077／100次元 0.054（凍結値）。最近傍・最遠傍は 10次元で 0.525／2.035（差 1.510、比 3.88）、100次元で 3.515／5.022（差 1.507、比 1.43）。差は縮まらず比が 1 に近づく → 本文「差そのものは縮まらないが、比が 1 に近づく」の根拠（数値は本文に書いていない）
- 2d 深さ無制限の木（rs42、80匹）の規則：輝度 5.35〜5.70 かつ重さ > 2205.5g で Salmon（`export_text` で確認、2026-10-12）

### 手描きの直線（logistic-regression、2026-12-07 実測、`tools/measure_logistic_regression.py`）

- 魚80匹（デッキの隠しセルの配列。学生に見せる `X` と同一であることをツールが assert）
- 人が決めた閾値（輝度 < 5.5 → Salmon）：正答率 0.8625（本文「86%」）。斜めの線 $x_2 = 120x_1 + 1050$（上 → Salmon）：0.9125（本文「91%」）


### 回帰直線（linear-regression、2026-12-02 実測、`tools/measure_linear_regression.py` の Part 0）

- 全15匹の直線（標準化、1データずつデッキの並び順に更新、lr 0.01）：周の終わりの値は 1周 a = 0.2606・MSE 0.5543、3周 0.5920・0.1838、10周 0.9337・0.0317、20周 0.9757・0.0292、30周 a = 0.9776・b = 0.0033・MSE 0.0291（本文「20周あたりから、ほとんど変わらなくなった」の根拠）
- `np.polyfit`：a = 0.9854、b = 0.0000、MSE 0.0290、元の単位で 96.85 g/cm（本文「ほぼ一致」「約 97g」の根拠）
- 30周目の中で a は 0.9776〜0.9930、b は −0.0052〜0.0048 を行き来する（学習率が一定の1データずつの更新は、厳密解の前後で揺れ続ける）
- 練習問題（点 (1, 3) → (−1, 1) の順、lr 0.1）：3回の更新で (a, b) = (0.6, 0.6)、(0.4, 0.8)、(0.76, 1.16)。100周で a = 1.0000、b = 2.0000（`np.polyfit` と同じ。2点とも直線に乗るので止まる）

### 多項式回帰と正則化のデータ（linear-regression、2026-11-25 実測、`tools/measure_linear_regression.py` の Part 1・2）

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

自作GD（重さも標準化、1データずつ並び順に更新、lr 0.01・1000周＝10,000回、「正則化の実装」のコード。2026-12-02 実測）：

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

### 係数の平面の等高線（linear-regression、2026-11-24 実測、`tools/measure_linear_regression.py` の Part 3）

アヤメ150本、花弁の長さを萼片の長さ・花弁の幅で予測（すべて標準化）。13通りの2特徴量回帰のうち、「特徴量の相関 0.2〜0.85、正則化なしの係数比 ≥ 0.25、同じノルム $c$ でラッソが角・リッジの係数比 ≥ 0.25」を満たすのはこの組だけ：

- 特徴量の相関 0.818、正則化なしの解 (0.254, 0.755)
- $c = 0.6 \times \lVert w_{\text{ols}} \rVert_2 = 0.4779$：リッジ λ=0.91717 → (0.294, 0.377)、ラッソ λ=0.96991 → (0, 0.478)
- 「ラッソ回帰を係数の空間に描く」の円とひし形の図の値。体長・輝度で重さを予測する魚80匹は、正則化なしでも輝度の係数が −0.024 で軸の上に近く、使えなかった

### 出力ニューロン1個のNN（nn-logistic、2026-08-17実測）

- 1匹の例：$x=(2,0.5)$、$y=1$、初期 $w=(-0.2,0)$、$b=0$ → $z=-0.4$、$p=0.40131234$、Loss $0.91301525$
- 1回更新（lr 0.1）：$d_w=(-1.19737532,-0.29934383)$、$d_b=-0.59868766$ → $w=(-0.08026247,0.02993438)$、$b=0.05986877$ → $p=0.47859085$、Loss $0.73690921$
- 4匹を1匹ずつ更新（lr 0.1、100 epoch）：$w=(2.18705528,2.01578706)$、$b=-0.46211169$、予測確率 $(0.99275299,0.99141081,0.02515896,0.01015764)$
- 練習問題（前回の80匹・初期 $w=(0,0)$、$b=0$、lr 0.5、1匹ずつ80匹）：平均損失 学習前 0.6931 → 10匹 0.3330 → 20匹 0.2496 → 30匹 0.2065 → 40匹 0.2016 → 50匹 0.1872 → 60匹 0.1790 → 70匹 0.1871 → 80匹 0.1811（60→70匹でわずかに上昇、全体では下降）。学習後 $w=(-2.868,\,1.498)$、$b=0.154$

### RANSAC（robust-regression、2026-12-05 実測、`tools/measure_robust_regression_ransac.py`）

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

### 外れ値に強い回帰（robust-regression、2026-12-05 実測、`tools/measure_robust_regression.py`）

デッキの MAE の部分。データ・打ち間違い・最小二乗法の直線・二乗の寄与は上の RANSAC の節と同じ。MAE の勾配降下法は全データの平均の勾配で更新する（1データずつではない）。標準化した長さと幅（打ち間違い入りの `widths_typo` の平均と標準偏差で標準化）を使い、a = b = 0 から始める（デッキの `fit_mae`）。cm への換算はデッキの `to_cm`。

- **絶対値の合計**（正しい 150 個の直線からのズレ）：正しい 148 個 23.04 cm、打ち間違い 2 個 40.07 cm（1.74 倍。本文「2 つの絶対値の和も 148 個より大きいが、二乗の和ほどの差はない」）
- **MAE で fit する**（学習率 0.1、更新 100 回）：長さ 1.0 cm と 6.9 cm の幅の予測は、1 回 1.12・1.78、3 回 0.44・2.21、10 回 0.05・2.52、50 回 0.12・2.49、100 回 0.12・2.49（本文「予測は実際の幅の範囲に収まる」。表示では 50 回と 100 回が同じ値で、止まったように見える）
- **揺れ続ける**（学習率 0.1、更新 300 回）：最後の 50 回の 1.0 cm の予測は −0.016 から 0.118（幅 0.134）
- **揺れる理由**：`widths_typo` の標準偏差 2.558、学習率 0.1 の b の 1 歩は最大 0.256 cm。正しい記録のズレ（正しい 150 個の直線から）は平均 0.156、最大 0.643。1 歩以内にある正しい記録は 82%（本文「正しい記録の大半が、直線から 1 歩以内」）
- **Tweak**（レンダリングされないので、ツールでだけ測る。最後の 50 回の 1.0 cm の予測）：`lr=0.01`（300 回）は幅 0.0083（`lr=0.1` は 0.134）。`lr=0.001`（300 回）は 0.6162 から 0.4656 へ単調に下がる途中（本文「まだ谷底へ近づいている途中」）。`lr=0.001`（3000 回）は幅 0.0008、傾き 0.4193（本文「動かなくなる」）
- **MAE の直線を、MSE の直線と比べる**（学習率 0.01、更新 1000 回）：傾き 0.419、1.0 cm で 0.04、6.9 cm で 2.51（本文「正しい 150 個の直線の傾きの近くまで戻った」。正しい 150 個は 0.416、148 個は 0.419）
- **厳密な MAE の最適解**（本文には書いていない）：傾き 0.4194、MAE 0.4193。2 点を通る直線の全組と線形計画法（scipy の `linprog`）で同じ値。最小を与える直線は 1 本
- **練習問題**：MSE の勾配降下法（学習率 0.1、100 回）a = 1.4609、b = 0.4630（本文 1.46、0.46）。MAE の勾配降下法（学習率 0.001、10000 回）a = 1.0008、b = 0.0002（本文 1.00、0.00）。厳密な MAE の最適解は t = x（MAE 1.2）

### 次元削減と PCA（dimensionality-pca、2026-12-05 実測、`tools/measure_dimensionality_pca.py`）

データは Iris（150×4、標準化）と digits（`sklearn.datasets.load_digits`、1797×64、0〜16、標準化しない）。固有値はデッキと同じく共分散行列（n − 1 で割る）を `np.linalg.eigh` で分解した値で、sklearn の `explained_variance_` と一致する。

- **花弁の長さと幅**：相関 0.963。標準化した2列の固有値 1.976 / 0.0374（寄与率 98.1% / 1.9%）、固有ベクトルは 45° と 135°。1度刻みの総当たりの最大 1.9760（45°）、最小 0.0374（135°）は固有値と一致。最小二乗法の傾き 0.963、PC1 の傾き 1.000（本文「選ばれる直線も少し違う」）
- **4特徴量（標準化）**：寄与率 73.0 / 22.9 / 3.7 / 0.5%、累積 73.0 / 95.8 / 99.5 / 100%。PC1 の重み（行）は (−0.52, 0.27, −0.58, −0.56)（がく片の長さ・花弁の長さ・花弁の幅が同じ符号でほぼ同じ大きさ）、PC2 は (0.38, 0.92, 0.02, 0.07)（ほぼがく片の幅）
- **4特徴量（標準化しない、Tweak）**：寄与率 92.5 / 5.3 / 1.7 / 0.5%。PC1 は (−0.36, 0.08, −0.86, −0.36) で花弁の長さが大半（分散は 3.116 で4特徴量のうち最大）
- **3D 表示の3特徴量**（がく片の幅・花弁の長さ・花弁の幅、標準化）：寄与率 74.1 / 24.8 / 1.2%（本文「ぺったんこな板に見える角度がある」）。ほかの3つ組は 3本目が 2.4%、4.8%、1.0%
- **2次元に圧縮**（PC1, PC2）：PC1 の範囲は setosa 1.82〜2.77、versicolor −1.36〜0.49、virginica −3.31〜−0.37（PC1 の符号は `eigh` の出力しだい）。setosa は他の2種と重ならない
- **digits**：一定の画素が 3 個。寄与率は PC1 14.9%、PC2 13.6%、PC1+PC2 28.5%（本文「2本だけでは分散の一部しか残らない」）。累積寄与率が 50% に届くのは 5 本、80% は 13 本、90% は 21 本、95% は 29 本、99% は 41 本（本文「20 本あまりで 90%」）
- **総当たりの数**：4次元の方向を1度刻みにすると約 580 万通り（本文「数百万通り」）。64次元は角度 63 個で 180⁶³ = 10^142.1（本文「10^140 通りを超える」）

### Newton法とローカルミニマムの罠（newton-method-appendix、optimization-local-minima-appendix、2026-12-05 実測、`tools/measure_optimization_appendix.py`）

両デッキの関数は f(x) = 0.1x⁴ − x³ + 2x² + 1。勾配降下法・Newton法ともに |f'(x)| < 10⁻⁶ で止める（デッキのコード）。

- **停留点**：左の谷 x = 0（f = 1、f'' = 4）、丘のてっぺん x = 1.7344（f = 2.7039、f'' = −2.80）、右の谷 x = 5.7656（f = −13.6726、f'' = 9.30）。変曲点 0.7922、4.2078
- **勾配降下法（学習率 0.1）**：x₀ = 0.5 は 30 回で x = 0（最初の 3 歩 0.37、0.261、0.1764）、x₀ = 5.5 は 6 回で右の谷
- **学習率**（最大 300 回）：x₀ = 0.5 は学習率 0.25 で 4 回。x₀ = 5.5 は学習率 0.25 で 4.9 と 6.243 を往復し 300 回でも止まらない（安定の上限 2/f''(右の谷) = 0.215。学習率 0.22 でも往復）。1/f'' は左の谷 0.25、右の谷 0.108（本文「うまくいった学習率 0.25 が 1/f'' にちょうど一致」）
- **Newton法**：x₀ = 0.5 は 5 回、x₀ = 5.5 は 4 回（勾配降下法は 30 回、6 回）。x₀ = 7 からのずれ |x − 谷底| は 1.2、3.6 × 10⁻¹、4.4 × 10⁻²、8.0 × 10⁻⁴、2.7 × 10⁻⁷、0（本文「0の桁数が1回ごとにほぼ2倍」）。x₀ = 7 に当てはめた放物線の頂点は 6.125
- **Newton法の失敗**：x₀ = 1.5 は 1.5 → 1.7609 → 1.7347 → 1.7344（丘のてっぺん、f'(1.5) = 0.6、f''(1.5) = −2.3、最初の一歩 +0.26）。x₀ = 4 は最初の一歩 −8 で x = −4 に飛び、左の谷へ
- **引力圏**（−1.5〜7.5 の 200 点）：勾配降下法は 1.711 まで左の谷、1.756 から右の谷。Newton法は左（〜0.761）、右（0.807〜0.897）、山頂（0.942〜3.52）、右（3.565）、左（3.611〜4.198）、右（4.244〜）。検査1・2入りの Newton法は勾配降下法と同じ2分割で、x₀ = 1.5 は左の谷、x₀ = 4 は右の谷
- **scipy.optimize.minimize（x₀ = 1.5）**：BFGS、Newton-CG、trust-exact のすべてが x = 0（f = 1）
- **スタート地点を変えて比べる**（学習率 0.1）：x₀ = 0 は 0 回で x = 0、x₀ = 2 は 17 回で右の谷、x₀ = 6 は 6 回で右の谷。グリッド −1, 0, …, 7 は −1〜1 が左の谷、2〜7 が右の谷
- **ランダムリスタートの表示用の 20 点**：`default_rng(2026)` の一様乱数（−1〜7）を小数 2 桁に丸めてデッキの隠しセルに値で書いた。左の谷 6、右の谷 14、最良は x₀ = 6.74 → x = 5.7656
- **MNIST のネットワーク**（mnist-project、784 → 128 → 10）：パラメータ 101,770 個。2次微分は 101,770² = 1.04 × 10¹⁰ 個、float64 で 82.9 GB（本文「約 1.0 × 10^10 個」「約 83 GB」）
- **練習問題 g(x) = x⁴ − 8x² + 3x**（学習率 0.01）：x₀ = −3 と 0 は x = −2.0879（g = −22.1346）、x₀ = 3 は x = 1.8987（g = −10.1479）

### k-NN と次元の呪い（knn-curse、2026-11-14 実測、`tools/measure_knn_curse.py`）

2026-11-14 に knn-curse を作り直した。魚のデータをやめ、1 つの作り方（`make_data`）で、2 次元の k-NN から次元を上げる流れにし、最後に KD-tree を足した。次元の呪いの節の旧数値（凍結した点 `P`、1 次元からの最近傍距離 `nn_median`（rng(0)）、`nn_hit`、`more_hit`、魚の k-NN）はデッキから消え、下の値に置き換わった。変動係数 `cv_list` と図の点 `pts`・`pts1d`・`pts2d` は前と同じ。ツールは生成した値をデッキに焼き付けた値と照合し、違えば止まる。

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
- **点を 1000 倍に増やしても、追いつかない**（`more_acc`、k = 3、テスト 1,000 点）。規則どおりに答えると 0.883〜0.914。10 万点の行は、学生セルの実行で約 17 秒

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
