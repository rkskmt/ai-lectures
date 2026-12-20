# AI Lectures

機械学習・AIに関するQuartoスライド。

## セットアップ

### 必要なもの

- [Quarto](https://quarto.org/docs/get-started/) (>= 1.8)
- conda (Miniconda / Anaconda)

### ワンコマンドセットアップ

```bash
python setup.py
conda activate ai
```

`setup.py` が以下をまとめて行う：
- `environment.yml` に基づく conda 環境 `ai` の作成・更新
- `QUARTO_PYTHON` 自動設定の activate フック

Windows でも同じコマンドで動く（`conda` が使えるシェル — Miniforge Prompt、または `conda init powershell` 後の PowerShell — で実行）。Linux との違い：
- `d2` は conda-forge ではなく公式リリースから環境内（`Library\bin`）に入れる。conda-forge のパッケージはライセンスファイルにシンボリックリンクを含み、開発者モードか管理者権限がないと conda が展開に失敗するため
- `QUARTO_PYTHON` は activate フックではなく `conda env config vars` で設定する

### ローカルプレビュー

```bash
quarto preview --port 4321
```

ブラウザで `http://localhost:4321` が開く。ファイルを保存するとホットリロードされる。

CSS・テーマの見た目だけを素早く確認するときは、対象デッキ1本に絞り、
Pythonセルを実行しない軽量プレビューを使う：

```bash
tools/preview-style classification-basics-1d.qmd
```

このモードでは計算セルの出力を生成しない。コードや図の変更を確認するときは
通常の `quarto preview`、公開前は `quarto render` を使う。

### ビルド・デプロイ

```bash
quarto render            # _site/ に出力
quarto publish gh-pages --id gh-pages --no-render  # 今ある _site/ を GitHub Pages へデプロイ
```

## 配布用PDF（ハンドアウト・著者向け）

各回スライドを配布用PDF（ハンドアウト形式 — 1スライド1ページではなく実際の高さで流し込み、コード全行・図も完全表示）にできる。**著者が手作業で作る**もので、学生のビルドには不要（ビルド自体に chromium 依存を持ち込まない）。

### 必要なもの（初回のみ）

- **PDF化ツール `qmd2pdf`**：テーマ repo [`quarto-cleanslidekit-revealjs`](https://github.com/rkskmt/quarto-cleanslidekit-revealjs) の `tools/qmd2pdf`。このrepoの隣に clone しておく（例：`../quarto-cleanslidekit-revealjs`）。
- **Chromium**（HTMLをブラウザ印刷してPDF化するため）：`quarto install chromium`（一度だけ。`~/.local/share/quarto/chromium` に入り、ツールが自動検出する）
- **node**（ツールが使う一時ローカルサーバ用）

### 生成

```bash
quarto render                                   # まず _site/ をビルド
tools/handouts                                  # 全講義
# tools/handouts digit-app.qmd digit-arena.qmd   # 指定した回だけ作る場合
```

`tools/handouts` は `qmd2pdf` に `--base-url https://rkskmt.github.io/ai-lectures/` を渡す。省略すると、PDF内のアプリやデータへのリンクが印刷用の一時サーバーを指す。

`handouts.qmd` から各回の `pdf/<name>.pdf` を開ける。上の手順では生成後すぐに `_site/pdf/` にもコピーする。次回以降のレンダリングでは `_quarto.yml` の `resources: pdf/**` でコピーされる。1枚=1ページ版が要るときは `qmd2pdf` に `--mode slides` も渡す。

### 公開と更新

- `pdf/` は **`.gitignore`**（生成物なので git には入れない）。`quarto publish gh-pages` 時に手元の `pdf/` が `_site/` 経由で公開サイトへ載る。
- スライドを直したら、その回だけ再生成して publish すればよい（毎回全部作る必要はない）。

## ファイル構成

```
_quarto.yml       サイト設定・resources
_metadata.yaml    スライド共通設定（cleanslidekit-revealjs 形式・d2 フィルタ・Quarto 組み込みの lightbox）
environment.yml   conda 環境定義
index.qmd         トップページ（リンク一覧）
*.qmd             各回のスライド
imgs/             画像ファイル
pdf/              配布用ハンドアウトPDF（生成物・gitignore、上記参照）
doc/              執筆ガイド・トラブルシュート
_extensions/      Quarto 拡張（cleanslidekit テーマ＝CSS/UI JS/Lua フィルタ同梱、d2）
```

Lua フィルタ（`hl.lua`・`cite-image.lua` 等）は cleanslidekit 拡張に同梱されている（ルート直下には置かない）。

## スライドの書き方

### 基本ルール

- スライド区切りは `##`（`---` は使わない）
- 本文はバレットポイントで書く（地の文は避ける）
- 重要概念は Quarto callout（`.callout-note`, `.callout-tip`, `.callout-warning`）を使う

### 新しいスライドを追加する

1. `xxx.qmd` を作成
2. `index.qmd` にリンクを追加

ナビゲーションは `index.qmd` のみ（全ページが revealjs スライドのため、`_quarto.yml` の navbar は表示されない。navbar は置かない）。

### インラインコード（バッククォート）

本文中の `` `code` `` は **太字・青（`#005cc5`）・等幅** で表示される。  
コードブロックのシンタックスハイライトと同系色。

```markdown
NumPy では `@` が内積の演算子
```

### ハイライトマーカー（`==text==`）

`hl.lua` フィルタにより、`==text==` と書くと縁取り付きのハイライト表示になる。  
バッククォートのインラインコードとは別のスタイル（白文字＋シアン縁取り）。

```markdown
NumPy では ==@== が内積の演算子
```

スペースを含む語句もそのまま書ける：

```markdown
==a @ b==
```

`[a @ b]{.hl}` も使用できる。数式や比較演算子の `a == b` はハイライトにならない。

### Matplotlib で日本語

```python
import japanize_matplotlib  # これだけでOK
```

`rcParams['font.family']` は使わない（動作が不安定）。

### D2 図（ダイアグラム）

コードブロックで `.d2` を指定すると図が描画される（quarto-d2 拡張。`d2` バイナリは `environment.yml` で導入済み）。

````markdown
```{.d2 sketch="true" width="80%"}
A -> B: ラベル
```
````

Mermaid は使わない（図は D2 で描く）。

### 数式の `\vec{}` の高さ揃え

`\vec{a}` と `\vec{b}` で矢印の高さが揃わない問題の対処：

```latex
\vec{\vphantom{b}a}   ← b と高さが揃う
```

## 画像・引用記法

### 部分画像 + 引用オーバーレイ

```markdown
::: {.fig-cite src="imgs/image.png" height="400px"}

::: {.cite}
出典: <https://example.com>
:::

:::
```

### 全画面スライド + 引用オーバーレイ

```markdown
## スライドタイトル {.bg-cover src="imgs/image.png"}

::: {.cite}
出典: <https://example.com>
:::
```

### コンテンツボックス

```markdown
::: {.content-box}
内容
:::

::: {.content-box .pos-br}
右下に配置
:::

::: {.content-box .pos-cl}
中央・左寄せ
:::
```

### その他の CSS クラス

| クラス | 効果 |
|---|---|
| `.fig-small` | 画像の最大高さを 300px に制限 |
| `.fig-medium` | 画像の最大高さを 400px に制限 |
| `.no-header` | スライドの h2 を非表示 |
| `.fig-fullscreen` | 画像を全画面表示 |

## 参考ドキュメント

- [doc/measured-log.md](doc/measured-log.md) — スライド断定数値の実測ログ（新しい数値はまず tools/ で測ってここへ）
- [doc/engaging-lecture-design.md](doc/engaging-lecture-design.md) — 講義設計の装置（コールドオープン等）
- [doc/slide-tone-rules.md](doc/slide-tone-rules.md) — スライドの語り口、タイトル、言葉の選び方
- [doc/slide-clarity-rules.md](doc/slide-clarity-rules.md) — 記号・数値・数式・コードの曖昧さを残さない編集ルール
- [doc/slide-tone-rules.md](doc/slide-tone-rules.md) — スライドの語り口ルール（機能ラベルのタイトル、ゲーム語彙禁止、正確さ優先）
- [doc/knowhow/css.md](doc/knowhow/css.md)・[doc/knowhow/stale-cache.md](doc/knowhow/stale-cache.md) — CSS変更時の注意点（編集すべき custom.css の場所、キャッシュ）
