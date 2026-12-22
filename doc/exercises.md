# Exercises: 練習問題 and 演習

Designing an exercise (subject, surprise): [engaging-lecture-design.md](engaging-lecture-design.md) §練習問題と演習の設計.

- **Exercise/task statements:** a 練習問題 or 演習 uses the exam-problem register — directive and concise beats polite filler, as long as it doesn't turn harsh:
   - **Problem statement**: one prose sentence in **命令形** (`…を自分のコードで確かめよ`, `…を実装せよ`). Name the concrete action (`CSVで読み込み`), not vague framing (`〜を使って`).
   - **Steps**: a numbered list in **体言止め** — drop trailing する/出す (`columns で列名を確認`, `平均を比較`). Setup (data download) is **step 0** so the whole list aligns.
   - **Required outputs are explicit**: state them in parentheses (`（差分値も表示）`) instead of leaving what to print implicit.
   - Do NOT cram instructions into bullets or arrow chains (`まず予想 → 何度ちがう？ → 自分で書く`), and don't spoon-feed what students can discover with a taught tool.
- **Never require untaught syntax.** Exercises (練習問題 and 演習) must be solvable with only what earlier slides have introduced — a one-line preview in a callout is fine, quizzing on it is not. Related consistency checks: introduce a feature on its **first** use (not silently one slide early), and back-references must be literally true (「前ページのコード」 only if it *is* the previous page; otherwise 「さっきのコード」).
- **Work every 練習問題 and 演習 through before shipping, from the state a student is in.** Run all student-visible cells of the deck in slide order as one script, then carry out the steps with the code the problem gives. The functions in scope are the last ones defined: after a slide that redefines a function under the same name (the batch `weighted_sum` in `nn-deep.qmd`), an exercise written for the earlier version stops with an error or computes something else. Repeat this whenever a function the exercise uses changes. The worked solution of a 演習 stays outside this repository.
- **練習問題 and 演習 are two different things; the slide title says which.** Both are done outside class.
   - **練習問題** (`## 練習問題：…`): practice that is not handed in. It gets a 解答例 (a `code-fold` cell for code) whenever it has a definite answer.
   - **演習** (`## 演習：… {.badge-practice}`): work students hand in. It gets no 解答例, and its answer is not written anywhere in this repository (tools, `doc/`, commit messages), because the repository is public.
