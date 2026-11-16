#import "common.typ": *
#show: setup.with(week: 9, topic: "Git & Testing")

// ---------- local helpers ----------
#let tiny-note(body) = block(above: 4pt, below: 2pt, text(size: 8pt, fill: palette.muted, body))
#let area(title, sub, color) = box(
  width: 100%, fill: soft(color, amount: 88%), stroke: 0.6pt + color, radius: 3pt, inset: (x: 4pt, y: 4pt),
)[#align(center)[#text(weight: "bold", fill: color, size: 9pt, title) \ #text(size: 8pt, fill: palette.muted, sub)]]
#let arrow-lbl(body) = align(center + horizon)[#text(size: 8pt, fill: palette.ink)[#body] \ #text(size: 11pt, fill: palette.muted)[→]]
#let pc(bad, good) = [#pitfall(bad) \ #check(good)]
#let gap = v(4pt)

#let cnode(x, y, c: palette.navy) = place(top + left, dx: x - 4pt, dy: y - 4pt, circle(radius: 4pt, fill: c, stroke: none))
#let cedge(x1, y1, x2, y2) = place(top + left, line(start: (x1, y1), end: (x2, y2), stroke: 1.2pt + palette.muted))
#let clabel(x, y, body, c: palette.navy) = place(top + left, dx: x, dy: y, text(size: 8pt, weight: "bold", fill: c, body))
#let ff-graph = box(width: 100%, height: 50pt)[
  #clabel(0pt, 0pt, [fast-forward], c: palette.ink)
  #cedge(8pt, 22pt, 92pt, 22pt)
  #cnode(8pt, 22pt) #cnode(36pt, 22pt) #cnode(64pt, 22pt, c: palette.purple) #cnode(92pt, 22pt, c: palette.purple)
  #clabel(22pt, 29pt, [main (before)], c: palette.muted)
  #clabel(40pt, 39pt, [main + feat (after)])
]
#let merge-graph = box(width: 100%, height: 50pt)[
  #clabel(0pt, 0pt, [three-way merge], c: palette.ink)
  #cedge(6pt, 20pt, 52pt, 20pt) #cedge(52pt, 20pt, 86pt, 30pt)
  #cedge(28pt, 20pt, 42pt, 40pt) #cedge(42pt, 40pt, 66pt, 40pt) #cedge(66pt, 40pt, 86pt, 30pt)
  #cnode(6pt, 20pt) #cnode(28pt, 20pt) #cnode(52pt, 20pt)
  #cnode(42pt, 40pt, c: palette.purple) #cnode(66pt, 40pt, c: palette.purple)
  #cnode(86pt, 30pt, c: palette.red)
  #clabel(36pt, 9pt, [main], c: palette.navy)
  #clabel(14pt, 36pt, [feat], c: palette.purple)
  #clabel(93pt, 20pt, [merge], c: palette.red)
  #clabel(93pt, 30pt, [commit], c: palette.red)
]

#sheet-title(9, [Git, GitHub & Testing for AI Projects], subtitle: [Save points, parallel experiments, safe collaboration — and the tests + CI that catch breakage before your teammates do.], part: "eng")
#banner[Commit small, explained snapshots on a branch; let tests and CI check every change before it reaches `main`.]
#v(3pt)

// =============================== PAGE 1 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Mental model: three areas])
  #card[
    #grid(columns: (1fr, auto, 1fr, auto, 1fr), column-gutter: 2pt,
      area([Working dir], [your desk: you edit], palette.amber),
      arrow-lbl[`add`],
      area([Staging], [the envelope], palette.blue),
      arrow-lbl[`commit`],
      area([Repository], [the vault: history], palette.green),
    )
    #v(3pt)
    - A *commit* = snapshot of the staged files + message + author + parent, named by a hash (`a1b2c3d`).
    - *HEAD* = where you are now, usually the tip of the current branch.
    - Everything is *local* until you `git push`; GitHub hosts a shared copy.
  ]

  #gap
  #section-title([2 · The core loop (do it 20× a day)])
  #card(accent: palette.teal)[
    ```bash
    git status         # what changed? staged?
    git diff           # unstaged edits
    git add train.py utils.py  # stage by name
    git diff --staged  # what will I commit?
    git commit -m "Add stratified split to loader"
    git log --oneline --graph --all
    ```
    #tiny-note[Once per machine: `git config --global user.name "…"`, `… user.email "…"`, `… init.defaultBranch main`.]
  ]

  #gap
  #section-title([3 · Good commit messages])
  #card(accent: palette.green)[
    Complete the sentence *"If applied, this commit will \_\_\_."* — imperative mood, ≤ 50-char subject, optional body saying *why*. \
    #check[`Add horizontal-flip augmentation`, `Fix off-by-one in batch loader`] \
    #pitfall[`stuff`, `fix`, `asdfgh`, `final_FINAL_v3`] \
    One logical change per commit: easy to review, revert and search.
  ]

  #gap
  #section-title([4 · `.gitignore` for ML — create it first])
  #card(accent: palette.amber)[
    #grid(columns: (1fr, 1fr), column-gutter: 4pt,
    ```gitignore
    # Python / envs
    __pycache__/
    *.pyc
    .venv/
    # Secrets
    .env
    *.pem
    # OS / editor
    .DS_Store
    .vscode/
    ```,
    ```gitignore
    # Data + weights
    data/
    models/*.pt
    *.ckpt
    *.safetensors
    # Notebook / tracking
    .ipynb_checkpoints/
    mlruns/
    wandb/
    trackio/
    ```)
    #tiny-note[Already tracked? `git rm --cached <file>` (keeps it on disk), then commit.]
  ]
],
[
  #section-title([5 · Never commit secrets], accent: palette.red)
  #card(accent: palette.red, fill: soft(palette.red, amount: 96%))[
    Keys live in `.env` (ignored); commit a `.env.example` with dummy values.
    ```python
    import os
    from dotenv import load_dotenv
    load_dotenv()          # .env -> os.environ
    api_key = os.environ["GEMINI_API_KEY"]
    ```
    *Leaked an API key?* Bots scan public GitHub within minutes.
    + *Revoke / rotate the key at the provider first* — the only step that actually stops misuse.
    + Move it out of the code into `.env`; `git rm --cached .env`; commit.
    + Optionally purge history (`git filter-repo`, BFG) and force-push — but clones and forks may already hold it. *Rewriting history alone is never enough.*
    + Check the provider's usage / billing page.
  ]

  #gap
  #section-title([6 · Modern commands (Git ≥ 2.23)])
  #card(accent: palette.blue)[
    `git checkout` did too many jobs; use the two focused commands:
    #cmd-table(
      [Command], [Does],
      [`git switch main`], [go to an existing branch],
      [`git switch -c exp/lr`], [create a branch *and* switch to it],
      [`git restore f.py`], [discard *unstaged* edits (no undo!)],
      [`git restore --staged f.py`], [unstage; edits stay in the file],
      [`git branch -d exp/lr`], [delete a merged branch],
    )
  ]

  #gap
  #section-title([7 · Stash: pause half-done work])
  #card[
    ```bash
    git stash push -m "wip: new loss"  # shelve
    git switch main         # fix the urgent thing
    git switch feat/loss    # come back
    git stash list          # stash@{0}: wip…
    git stash pop           # re-apply + drop it
    ```
    #tiny-note[`git stash -u` also shelves untracked files. For a long pause, prefer a WIP commit on your branch.]
  ]

  #gap
  #section-title([8 · Start a project the right way])
  #card(accent: palette.green)[
    ```bash
    mkdir my-proj && cd my-proj && git init
    git add .gitignore README.md   # first!
    git commit -m "Initial commit"
    gh repo create my-proj --private \
       --source=. --push       # GitHub + push
    ```
  ]
],
)

#pagebreak()
// =============================== PAGE 2 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([9 · Branches are pointers; two kinds of merge])
  #card(accent: palette.purple)[
    A branch is a tiny file holding one commit hash: creating one is instant and copies nothing. Each commit moves the *current* branch forward.
    #table(columns: (0.8fr, 1fr),
      [Situation], [`git merge feat` gives…],
      [`main` has *no* new commits], [*fast-forward*: `main` pointer slides to `feat`'s tip; no new commit],
      [both have new commits], [*three-way merge*: a merge commit with *two parents*],
      [both changed the *same lines*], [*conflict*: Git stops and asks you],
    )
    #grid(columns: (0.85fr, 1fr), column-gutter: 4pt, ff-graph, merge-graph)
    ```bash
    git switch main
    git merge feat/augment      # FF or merge
    git branch -d feat/augment  # tidy the label
    ```
  ]

  #gap
  #section-title([10 · Resolving a conflict])
  #card(accent: palette.amber)[
    ```text
    <<<<<<< HEAD          (your current branch)
      learning_rate: 0.01
    =======
      learning_rate: 0.001
    >>>>>>> exp/low-lr    (branch being merged)
    ```
    + Open the file; read *both* versions; understand the intent.
    + Edit to the final text; delete *all three* marker lines.
    + `git add config.yaml` → `git commit` (or `git merge --continue`).
    #tiny-note[Panic button: `git merge --abort`. Whole side: `git restore --ours <f>` / `--theirs <f>`. Leftover markers: `git diff --check`.]
  ]

  #gap
  #section-title([11 · Working with AI coding assistants])
  #card(accent: palette.purple)[
    + *Commit (or branch) before* letting an agent edit: a clean "before" to compare with and return to.
    + Read `git diff --stat`, then `git diff`: review every hunk like a stranger's PR.
    + Run the tests yourself (`pytest -q`); don't trust "all tests pass".
    + Accept selectively with `git add -p`; reject all with `git restore .` (+ `git clean -fdn`, then `-fd`, for new files).
    + Watch for new dependencies, deleted tests, weakened asserts, hard-coded keys.
  ]

],
[
  #section-title([12 · Remotes: clone, fetch, pull, push])
  #card(accent: palette.teal)[
    #cmd-table(
      [Command], [Direction · meaning],
      [`git clone <url>`], [remote → new local copy (first time)],
      [`git fetch`], [remote → local, *download only*: updates `origin/main`, never touches your files],
      [`git pull`], [`fetch` + integrate into your branch (merge, or `--rebase`)],
      [`git push -u origin x`], [local → remote; `-u` remembers the upstream],
    )
    Push `rejected (fetch first)`? Someone pushed before you: `git pull`, fix conflicts, rerun tests, `git push`. *Never* `git push --force` to a shared branch.
  ]

  #gap
  #section-title([13 · The GitHub pull-request workflow])
  #card(accent: palette.green)[
    ```bash
    git switch main && git pull    # fresh main
    git switch -c feat/augment     # 1 branch
    # …edit, test, commit in small steps…
    git push -u origin feat/augment   # 2 publish
    gh pr create --fill            # 3 open a PR
    # 4 CI runs + teammate reviews; more pushes
    #   update the same PR
    # 5 "Squash and merge" on GitHub
    git switch main && git pull    # 6 sync…
    git branch -d feat/augment     #   …and tidy
    ```
    Protect `main` (Settings → Rules): require a PR and passing CI.
  ]

  #gap
  #section-title([14 · Big files and notebooks])
  #card(accent: palette.amber)[
    Git keeps *every version forever*; binaries barely compress or diff.
    #table(columns: (auto, 1fr),
      [Artifact], [Where it belongs],
      [datasets], [HF Hub dataset repo; DVC (`dvc add data/raw.csv`, commit the small `.dvc` pointer); cloud bucket],
      [weights], [HF Hub model repo (`hf upload`); `git lfs track "*.pt"` if you must],
      [notebooks], [in git, but *without outputs*:],
    )
    ```bash
    pip install nbstripout
    nbstripout --install  # strip on commit
    ```
    #tiny-note[GitHub warns at 50 MB, rejects files over 100 MB. Notebook outputs (base64 plots) cause huge diffs and endless conflicts.]
  ]


],
)

#pagebreak()
// =============================== PAGE 3 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([15 · Undo table], accent: palette.red)
  #card(accent: palette.red)[
    #table(columns: (1fr, auto),
      [I want to…], [Command],
      [throw away edits to a file], [`git restore f.py`],
      [unstage a file], [`git restore --staged f.py`],
      [reword / extend the last *unpushed* commit], [`git commit --amend`],
      [undo last commit, keep changes *staged*], [`git reset --soft HEAD~1`],
      [undo last commit, keep changes *unstaged*], [`git reset --mixed HEAD~1`],
      [undo last commit *and delete* its changes], [`git reset --hard HEAD~1` ⚠],
      [undo a commit already *pushed / shared*], [`git revert <hash>`],
      [find "lost" commits after a bad reset], [`git reflog`],
    )
    *Rule:* `reset` rewrites history → only for commits nobody else has. `revert` adds a new "undo" commit → safe on shared branches. Recover with `git reflog` → `git switch -c rescue <hash>`.
    #tiny-note[Only *uncommitted* work can be truly lost: `restore` and `reset --hard` destroy it.]
  ]

  #gap
  #section-title([16 · Safety net 1: pytest])
  #card(accent: palette.teal)[
    Files `test_*.py`, functions `test_*`, plain `assert`. Run `pytest -q` from the repo root.
    ```python
    # src/data.py
    import pandas as pd

    def clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.dropna(subset=["age"])
        if not df["age"].between(0, 120).all():
            raise ValueError("age out of range")
        return df
    ```
    ```python
    # tests/test_data.py
    import pandas as pd
    import pytest
    from src.data import clean

    def test_drops_missing_age():
        df = pd.DataFrame({"age": [25, None, 40]})
        assert len(clean(df)) == 2

    def test_rejects_impossible_age():
        bad = pd.DataFrame({"age": [25, 300]})
        with pytest.raises(ValueError):
            clean(bad)
    ```
    #tiny-note[`$ pytest -q` → `2 passed in 0.41s`. If `from src…` fails, add `pythonpath = ["."]` under `[tool.pytest.ini_options]` in `pyproject.toml`.]
  ]

  #gap
  #section-title([17 · Before every push])
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    #check[`git status`: no data, weights, `.env` or outputs staged] \
    #check[`git diff --staged` read line by line] \
    #check[`pytest -q` green locally] \
    #check[messages say *what* and *why* (`git log --oneline -5`)] \
    #check[`git pull` first; resolve conflicts; re-test]
  ]
],
[
  #section-title([18 · Test the model, not just the data])
  #card(accent: palette.teal)[
    ML code rarely crashes — it silently returns wrong numbers. Test *properties* that must always hold:
    ```python
    # tests/test_model.py
    import numpy as np
    from sklearn.linear_model import (
        LogisticRegression)
    from sklearn.model_selection import (
        train_test_split)

    def test_shape_and_probabilities():
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 4))
        y = (X[:, 0] > 0).astype(int)
        model = LogisticRegression().fit(X, y)
        proba = model.predict_proba(X[:7])
        assert proba.shape == (7, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_no_leakage_between_splits():
        ids = np.arange(100)
        tr, te = train_test_split(
            ids, test_size=0.2, random_state=0)
        assert set(tr).isdisjoint(te)
    ```
    #tiny-note[Keep tests tiny (seconds): synthetic data, fixed seeds. Also good: no NaNs after preprocessing, label set unchanged, same seed → same prediction, beats a majority-class baseline.]
  ]

  #gap
  #section-title([19 · Safety net 2: GitHub Actions CI])
  #card(accent: palette.blue)[
    Save as `.github/workflows/ci.yml`, commit, push: every push and PR now runs your tests on a fresh machine.
    ```yaml
    name: CI
    on: [push, pull_request]
    jobs:
      test:
        runs-on: ubuntu-latest
        steps:
          - uses: actions/checkout@v7
          - uses: actions/setup-python@v7
            with:
              python-version: "3.12"
              cache: pip
          - run: pip install -r requirements.txt
          - run: pytest -q
    ```
    Green ✓ / red ✗ shows on the commit and PR; red → don't merge. CI also proves `requirements.txt` is complete.
  ]

  #gap
  #section-title([20 · pytest: one test, many cases])
  #card(accent: palette.teal)[
    ```python
    @pytest.mark.parametrize("age, ok", [
        (0, True), (120, True),
        (-1, False), (300, False)])
    def test_age_bounds(age, ok):
        df = pd.DataFrame({"age": [age]})
        if ok:
            assert len(clean(df)) == 1
        else:
            with pytest.raises(ValueError):
                clean(df)
    ```
  ]
],
)

#pagebreak()
// =============================== PAGE 4 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([21 · A repo layout that works with all of this])
  #card(accent: palette.navy)[
    ```text
    my-project/
    ├── .github/workflows/ci.yml  # runs pytest
    ├── .gitignore         # data/, .env, *.pt
    ├── .env.example       # key NAMES only
    ├── README.md          # install, run, test
    ├── requirements.txt   # pinned (Week 10)
    ├── pyproject.toml     # pytest config
    ├── src/               # data.py, model.py
    ├── tests/             # test_*.py
    └── notebooks/         # outputs stripped
    ```
  ]

  #gap
  #section-title([22 · Reading history])
  #card(accent: palette.purple)[
    #cmd-table(
      [Command], [Answers],
      [`git log --oneline -- f.py`], [which commits touched this file?],
      [`git log -S "dropna"`], [when was this code added / removed?],
      [`git show HEAD~5:train.py`], [the file as it was 5 commits ago],
      [`git diff main..feat/x`], [what does the branch change?],
      [`git blame train.py`], [who last changed each line?],
    )
  ]

  #gap
  #section-title([23 · Worked example: weights stay out of git], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    You commit `model.pt` (40 MB) after each of 25 epochs.
    - History grows by $25 times 40 "MB" approx 1 "GB"$: weights look like random floats, so compression saves almost nothing.
    - `git rm model.pt` later? History still holds all 25 copies: *every* future `git clone` downloads ≈ 1 GB.
    - A 180 MB checkpoint is rejected outright (GitHub: 100 MB per file).
    - Instead: upload the *final* weights once to the HF Hub (40 MB) and commit a tiny pointer (repo id + revision) plus the config: *≈ 25× less* to store and clone.
  ]

  #gap
  #section-title([24 · Decision guide])
  #card(accent: palette.navy)[
    #table(columns: (1fr, 1.2fr),
      [If…], […then],
      [starting any project], [`git init`, `.gitignore`, first commit],
      [trying a risky idea], [`git switch -c exp/<idea>`; delete if it fails],
      [mistake not yet pushed], [`restore` / `reset` / `commit --amend`],
      [mistake already pushed], [`git revert` — never rewrite shared history],
      [file > a few MB, or binary], [HF Hub / DVC; `git lfs` as last resort],
      [you just fixed a bug], [add a test that fails without the fix],
      [anything going to `main`], [PR + green CI + a review],
    )
  ]
],
[
  #section-title([25 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pc[`git add .` blindly — commits data, `.env`, checkpoints.][`git status` first; stage by name; keep `.gitignore` current.]
    #v(2pt)
    #pc[Adding `.env` to `.gitignore` *after* committing it.][`git rm --cached .env`, commit — and rotate the key.]
    #v(2pt)
    #pc[`git reset --hard` / `push --force` on a shared branch.][`git revert`; force-push only your own branch (`--force-with-lease`).]
    #v(2pt)
    #pc[Weeks on `main`, then one giant merge at the deadline.][Short-lived branches, small PRs, merge often.]
    #v(2pt)
    #pc[Leaving `<<<<<<<` markers in the code after a conflict.][`git diff --check` and run the tests before committing.]
    #v(2pt)
    #pc[Tests that need the 2 GB dataset or a GPU; CI times out.][Tiny synthetic fixtures; mark slow tests `@pytest.mark.slow`.]
    #v(2pt)
    #pc[`assert model.score(X, y) == 0.9132` — breaks on any library update.][Assert shapes, ranges, invariants, or `acc > baseline`.]
    #v(2pt)
    #pc[Accepting an AI agent's edits unread.][Commit first, review `git diff`, run `pytest`, then commit.]
  ]

  #gap
  #section-title([26 · Self-check])
  #card(accent: palette.green)[
    + You ran `git add model.py`, then edited it again. What do `git diff` and `git diff --staged` each show?
    + `main` gained no commits since you created `feat/x`. What does `git merge feat/x` do, and why is there no merge commit?
    + A teammate already pulled a bad commit you pushed. `reset` or `revert`? Why?
    + You pushed `GEMINI_API_KEY=…` to a public repo an hour ago. Your first three actions, in order?
    + Write a pytest test that catches a data loader silently returning an empty DataFrame.
    #v(2pt)
    #tiny-note[*Answers.* (1) unstaged edits vs. what will be committed. (2) fast-forward — `main`'s pointer just moves to `feat/x`. (3) revert — reset rewrites history others already have. (4) revoke/rotate the key; move it out of code into an ignored `.env`; check usage/billing (a history purge is an optional extra). (5) `def test_not_empty(): assert len(load_data()) > 0`.]
  ]
],
)
