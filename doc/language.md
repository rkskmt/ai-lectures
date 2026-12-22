# Language: Japanese, English, and English beside Japanese

- Content is written in **Japanese**
- Comments and docstrings in the code students see are in **Japanese**. Comments in hidden cells (`echo: false`) and in `tools/`, and commit messages, are in **English**
- **English/Japanese mix in slides — intentional, not a defect:**
  - Explanatory prose, annotations, and callouts: **Japanese**.
  - **Code is English except comments and docstrings**: everything a cell prints or draws (`print` output, figure titles, axis labels, legends, tick labels, annotations) and every other string literal.
  - **Key technical terms get English alongside Japanese at first appearance** (e.g. 過学習（overfitting）, 固有値（eigenvalue）). This is a feature — students must learn the English. When auditing, **add the English where a term first appears without it** (this is worth a dedicated inspection pass).
  - **Capitalisation of the English:** in a slide heading (`##`) or a box headline that names a method, the English is in Title Case (`## 過学習（[Overfitting]{.en}）`, `[k-Nearest Neighbors]{.en}`); in body text it is lowercase like any English common noun (`最近傍（[nearest neighbor]{.en}）`), except expansions of an acronym (`[Area Under the Curve]{.en}`). A variable keeps its case (`k-fold`, `k-Nearest`).
