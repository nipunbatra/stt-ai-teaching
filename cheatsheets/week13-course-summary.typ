#import "common.typ": *
#show: setup.with(week: 14, topic: "Course Summary")

// ---------- local helpers ----------
#let tiny-note(body) = block(above: 4pt, below: 2pt, text(size: 8pt, fill: palette.muted, body))
#let pc(bad, good) = [#pitfall(bad) \ #check(good)]
#let gap = v(4pt)
#let wk(n, part) = box(fill: part-color.at(part), radius: 2pt, inset: (x: 3pt, y: 1.5pt), text(size: 8pt, weight: "bold", fill: white, str(n)))
#let D = "data"
#let M = "models"
#let E = "eng"

#sheet-title(14, [Course Summary: the Whole Pipeline on 4 Pages], subtitle: [Fourteen weeks, one project: from raw data to a monitored, optimised model and an agent that acts.], part: "eng")
#banner[Every stage has one tool that makes it easy and one pitfall that silently ruins everything downstream — learn both.]
#v(3pt)

#section-title([1 · Pipeline map: stage → question → key tool → key pitfall])
#{
  set text(size: 9pt)
  table(columns: (auto, auto, 1fr, 1.25fr, 1.35fr),
    [Wk], [Stage], [Question it answers], [Key tool / API], [Key pitfall],
    wk(1, D), [Collect], [Can I get the data reliably?], [`requests` (`timeout`, `raise_for_status`), BeautifulSoup], [no timeout / ignored status codes; not saving the raw copy],
    wk(2, D), [Validate], [Is each record what I expect?], [Pydantic `BaseModel` + `Field(ge=, le=)`], [validating after training — garbage already learned],
    wk(3, D), [Label], [Do humans agree on the labels?], [Label Studio; `cohen_kappa_score`; IoU], [no written guidelines; quoting raw % agreement instead of κ],
    wk(4, D), [Label smarter], [Which labels are worth paying for?], [active learning (entropy), Snorkel LFs, LLM pre-labels], [trusting weak / LLM labels without a hand-checked sample],
    wk(5, D), [Augment], [Can I get more data for free?], [`albumentations`, `torchvision.transforms.v2`], [label-changing transforms (6 ↔ 9); augmenting val/test],
    wk(6, M), [LLM APIs], [Can an LLM do it — reliably?], [`google-genai`, structured output `response_schema`], [parsing free text; key in code; no output validation],
    wk(7, M), [Evaluate], [How good is it, honestly?], [`Pipeline` + `StratifiedKFold` + `cross_val_score`], [*leakage*: scaling / selecting features before the split],
    wk(8, M), [Tune & track], [Which settings, and which run was best?], [Optuna, random search; `trackio`], [tuning on the test set; unlogged runs],
    wk(9, E), [Git & tests], [Can a team change it safely?], [`git switch -c`, PRs, `pytest`, GitHub Actions], [committing data / secrets; no tests, so breakage is silent],
    wk(10, E), [Reproduce], [Can anyone re-run it anywhere?], [`venv`, pinned `requirements.txt`, seeds, Docker], [unpinned deps; absolute paths; missing seeds],
    wk(11, E), [Drift], [Is it *still* good in production?], [`ks_2samp`, `chisquare`, PSI, Evidently], [monitoring accuracy only — labels arrive too late],
    wk(12, E), [Profile & shrink], [Is it fast and small enough?], [`cProfile`, `quantize_dynamic`, ONNX Runtime], [optimising before profiling; loading the model per request],
    wk(13, E), [Agents], [Can it take actions?], [LLM + tool schemas + loop (Gemma 4 / Gemini)], [`eval()` on model output; no `max_steps`],
  )
}
#v(2pt)
#align(center)[#wk("Data", D) weeks 1–5 #h(8pt) #wk("Models", M) weeks 6–8 #h(8pt) #wk("Engineering", E) weeks 9–13 · week 14: this sheet]

#v(4pt)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([2 · The mental model in five lines])
  #card[
    + *Data sets the ceiling*; the model only decides how close you get.
    + *Every number needs an honest split*: no test-set peeking, no preprocessing before splitting.
    + *If it isn't versioned, tested and pinned, it doesn't exist* — for your teammates or future you.
    + *The world moves*: what was 95 % accurate at launch decays silently.
    + *Measure before optimising*, and re-measure accuracy after every speed/size trick.
  ]

  #gap
  #section-title([3 · The production loop never ends])
  #card(accent: palette.teal)[
    monitor (Wk 11) → drift alert → *collect* recent data (1) → *validate* (2) → *label* a sample (3–4) → retrain with tracked config (8) → honest eval on the *latest* period (7) → PR + green CI (9) → pinned, reproducible build (10) → shrink if needed (12) → redeploy → monitor again.
  ]
],
[
  #section-title([4 · Worked example: when accuracy lies], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    1 000 transactions, 10 are fraud. The model flags 20, of which 8 are real: TP = 8, FP = 12, FN = 2, TN = 978. \
    Accuracy $= (8 + 978) / 1000 = 98.6 %$ — *worse* than "always say no fraud" (99.0 %). Precision $= 8 / 20 = 0.40$, recall $= 8 / 10 = 0.80$, $F_1 = 2 dot 0.4 dot 0.8 / 1.2 = 0.53$. Choose metrics by the cost of errors (Wk 7); re-check them when the fraud rate drifts (Wk 11).
  ]

  #gap
  #section-title([5 · Numbers worth remembering])
  #card(accent: palette.navy)[
    #table(columns: (auto, 1fr),
      [Number], [Meaning],
      [κ > 0.6], [substantial annotator agreement; < 0.4 → fix guidelines],
      [PSI 0.1 / 0.25], [moderate / significant drift],
      [$1 - 0.95^50 = 0.92$], [chance of ≥ 1 false alarm testing 50 stable features],
      [4 / 2 / 1 / 0.5], [bytes per param: FP32 / FP16 / INT8 / INT4],
    )
  ]
],
)

#pagebreak()
// =============================== PAGE 2 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([6 · Code you should be able to write — data], accent: palette.teal)
  #card(accent: palette.teal)[
    *Collect* (Wk 1)
    ```python
    import requests
    r = requests.get(URL, params={"page": 1},
                     timeout=10)
    r.raise_for_status()      # fail loudly
    data = r.json()
    ```
    *Validate* (Wk 2)
    ```python
    from pydantic import BaseModel, Field

    class Reading(BaseModel):
        temp_c: float = Field(ge=-50, le=60)
        humidity: float = Field(ge=0, le=100)

    row = Reading.model_validate(raw)  # raises
    ```
    *Label agreement* (Wk 3) and *active learning* (Wk 4)
    ```python
    from sklearn.metrics import cohen_kappa_score
    kappa = cohen_kappa_score(ann_a, ann_b)

    p = model.predict_proba(X_pool)
    H = -(p * np.log(p + 1e-12)).sum(axis=1)
    ask = np.argsort(H)[-10:]   # 10 most unsure
    ```
    *Augment* (Wk 5) — training data only
    ```python
    import albumentations as A
    aug = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3)])
    out = aug(image=img)["image"]
    ```
  ]

  #gap
  #section-title([7 · Key formulas])
  #card(accent: palette.navy)[
    #table(columns: (auto, 1fr),
      [Idea], [Formula],
      [Cohen's κ (Wk 3)], [$kappa = (p_o - p_e) / (1 - p_e)$],
      [IoU (Wk 3)], [$"IoU" = abs(A inter B) \/ abs(A union B)$],
      [uncertainty (Wk 4)], [$H(p) = -sum_k p_k log p_k$],
      [precision, recall], [$P = "TP" / ("TP" + "FP"), R = "TP" / ("TP" + "FN")$],
      [F1 (Wk 7)], [$F_1 = 2 P R \/ (P + R)$],
      [KS (Wk 11)], [$D = max_x |F_"ref" (x) - F_"cur" (x)|$],
      [chi-squared], [$chi^2 = sum (O - E)^2 \/ E$],
      [PSI], [$sum (p_i - r_i) ln(p_i \/ r_i)$; 0.1 / 0.25],
      [INT8 (Wk 12)], [$s = max abs(W) \/ 127$, $q = "round"(W \/ s)$],
      [memory], [params × bytes (4 / 2 / 1 / 0.5)],
    )
  ]

  #gap
  #section-title([8 · Evaluation essentials])
  #card(accent: palette.amber)[
    #check[Start with a baseline: `DummyClassifier(strategy="most_frequent")`.] \
    #check[Pick the metric from the cost of errors: recall for missed fraud / disease, precision for spam filters.] \
    #check[Look at the confusion matrix and per-class scores, not one number.] \
    #check[Split by group (patient, user) or time when rows are related.] \
    #check[Bias–variance: train ≫ val → overfit (simplify, regularise, more data); both low → underfit.]
  ]
],
[
  #section-title([9 · Code you should be able to write — models], accent: palette.amber)
  #card(accent: palette.amber)[
    *Structured LLM output* (Wk 6)
    ```python
    from google import genai
    client = genai.Client()   # GEMINI_API_KEY
    resp = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt,
        config={"response_mime_type":
                    "application/json",
                "response_schema": Review})
    review = resp.parsed    # a Review object
    ```
    *Leak-free evaluation* (Wk 7)
    ```python
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import (
        StandardScaler)
    from sklearn.linear_model import (
        LogisticRegression)
    from sklearn.model_selection import (
        StratifiedKFold, cross_val_score)

    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression())
    cv = StratifiedKFold(5, shuffle=True,
                         random_state=0)
    s = cross_val_score(pipe, X, y, cv=cv)
    print(f"{s.mean():.3f} ± {s.std():.3f}")
    ```
    *Tune and track* (Wk 8)
    ```python
    import optuna, trackio

    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 1e2,
                                log=True)
        pipe.set_params(logisticregression__C=C)
        return cross_val_score(pipe, X, y,
                               cv=cv).mean()

    study = optuna.create_study(
        direction="maximize")
    study.optimize(objective, n_trials=50)

    trackio.init(project="cs203",
                 config=study.best_params)
    trackio.log({"cv_acc": study.best_value})
    trackio.finish()
    ```
    #tiny-note[The scaler sits *inside* the pipeline, so each fold fits it on its own training part only. Keep a final test set that tuning never touches.]
  ]

  #gap
  #section-title([10 · LLM hygiene (Wk 6)])
  #card(accent: palette.purple)[
    - Ask for *structured output* (schema) and validate it (Pydantic) — never regex free text.
    - Keep prompts in files under git; change one thing at a time and re-run a fixed test set.
    - Temperature ≈ 0 for extraction / labelling; log model name + prompt version.
    - Budget tokens and cost; cache repeated calls; keys only in environment variables.
    - LLMs are a tool, not a default: dates, maths, exact lookups → plain code.
  ]
],
)

#pagebreak()
// =============================== PAGE 3 ===============================
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([11 · Code you should be able to write — engineering], accent: palette.red)
  #card(accent: palette.red)[
    *Git + tests + CI* (Wk 9)
    ```bash
    git switch -c feat/x && git add -p
    git commit -m "Add age check to cleaner"
    git push -u origin feat/x   # then open a PR
    pytest -q                   # CI runs it too
    ```
    *Reproduce* (Wk 10)
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt  # pinned
    ```
    ```python
    import random, numpy as np, torch
    random.seed(0); np.random.seed(0)
    torch.manual_seed(0)
    ```
    *Drift* (Wk 11)
    ```python
    from scipy.stats import ks_2samp, chisquare
    # ref_n, cur_n: counts per category
    D = ks_2samp(ref["km"], cur["km"]).statistic
    f_exp = cur_n.sum() * ref_n / ref_n.sum()
    stat, p = chisquare(cur_n, f_exp)
    ```
    *Profile and shrink* (Wk 12)
    ```python
    import cProfile, torch, torch.nn as nn
    from torch.ao.quantization import (
        quantize_dynamic)
    cProfile.run("predict(batch)", sort="cumtime")
    q = quantize_dynamic(model.eval(),
            {nn.Linear}, dtype=torch.qint8)
    ```
    *Agent loop* (Wk 13)
    ```python
    for step in range(max_steps):
        reply = llm(msgs, tools=TOOLS)
        if not reply.get("tool_calls"):
            break                   # final answer
        msgs.append({"role": "assistant",
                     **reply})
        for c in reply["tool_calls"]:
            f = c["function"]
            out = run_tool(f["name"],
                           f["arguments"])
            msgs.append({"role": "tool",
                         "name": f["name"],
                         "content": out})
    ```
  ]

  #gap
  #section-title([12 · Before you submit or ship])
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    #check[Fresh clone → `pip install -r requirements.txt` → runs in 5 min.] \
    #check[`pytest -q` green locally *and* in CI.] \
    #check[No data, weights, outputs or keys in git history.] \
    #check[Seeds + config committed; best run logged with its git commit.] \
    #check[Numbers come from CV / an untouched test set, with a baseline.] \
    #check[Size, latency and accuracy measured after any optimisation.] \
    #check[README: what, how to run, how to test, known limits.]
  ]
],
[
  #section-title([13 · A project skeleton that passes every week's checklist])
  #card(accent: palette.navy)[
    ```text
    my-project/
    ├── .github/workflows/ci.yml  # pytest
    ├── .gitignore        # data/ .env *.pt
    ├── .env.example      # key names only
    ├── README.md         # run it in 5 min
    ├── requirements.txt  # pinned versions
    ├── config.yaml       # paths, seeds, HPs
    ├── data/             # gitignored; HF Hub
    ├── src/
    │   ├── collect.py  validate.py
    │   ├── train.py    evaluate.py
    │   └── monitor.py  (drift checks)
    ├── tests/            # test_*.py
    └── notebooks/        # outputs stripped
    ```
  ]

  #gap
  #section-title([14 · Worked example: Cohen's κ], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 94%))[
    Two annotators label 100 emails spam / not-spam and agree on 85. A says "spam" 60 % of the time, B 50 %.
    - Observed agreement $p_o = 0.85$.
    - Chance agreement $p_e = 0.6 dot 0.5 + 0.4 dot 0.5 = 0.50$.
    - $kappa = (0.85 - 0.50) / (1 - 0.50) = 0.70$ → substantial.
    85 % "agreement" sounds great, but half of it would happen by chance. Below ≈ 0.4: fix the guidelines before labelling more.
  ]

  #gap
  #section-title([15 · Decision guide: which tool when?])
  #card(accent: palette.purple)[
    #table(columns: (1fr, 1fr),
      [If…], […reach for],
      [labels are expensive], [active learning + weak supervision; LLM pre-labels + human check],
      [≤ 2 hyperparameters], [grid search; more → random / Optuna],
      [patients / users repeat], [`GroupKFold`; time series → `TimeSeriesSplit`],
      [task needs exact maths or fresh data], [an LLM *with a tool*, not a bigger prompt],
      [steps are fixed and known], [plain Python, not an agent],
      [inputs shift, labels are late], [drift tests on inputs + confidence],
      [too slow], [profile → load once → batch → quantize],
    )
  ]

  #gap
  #section-title([16 · A debugging method that always works])
  #card(accent: palette.navy)[
    + *Reproduce* it with the smallest input and a fixed seed.
    + *Read the traceback bottom-up*: last line = what, the frames above = where.
    + *Print shapes, dtypes, `df.describe()`, value counts* at each step.
    + *Bisect*: it worked last week? `git log`, check out older commits until it breaks.
    + *Write the failing case as a test*, fix, keep the test forever.
  ]
],
)

#pagebreak()
// =============================== PAGE 4 ===============================
#section-title([17 · When things go wrong: symptom → cause → first check], accent: palette.red)
#{
  set text(size: 9pt)
  table(columns: (1.15fr, 1fr, 1.5fr, auto),
    [Symptom], [Likely cause], [First check / fix], [Wk],
    [scraper returns nothing, 429 or 403], [rate limit, pagination, JS-rendered page], [print status code + headers; back off and retry; respect `robots.txt`], wk(1, D),
    [crash or nonsense on new data], [schema / units changed upstream], [validate at the boundary (Pydantic); log rejected rows], wk(2, D),
    [annotators disagree (κ < 0.4)], [ambiguous task], [guidelines with examples; adjudicate hard cases], wk(3, D),
    [augmented model got worse], [transform changes the label or is unrealistic], [look at 20 augmented samples; augment train only], wk(5, D),
    [LLM output won't parse / varies], [free-text answers], [structured output with a schema; validate; set temperature], wk(6, M),
    [99 % in CV, 70 % in production], [leakage, or train ≠ production data], [preprocessing inside `Pipeline`; group / time splits; drift check], wk(7, M),
    [accuracy changes every run], [no seeds; one lucky split], [fix seeds; report mean ± std over folds / seeds], wk(7, M),
    [can't reproduce the best run], [config not recorded], [track every run (`trackio`) with config + git commit], wk(8, M),
    [teammate's change broke training], [no tests, no CI], [`pytest` for data + model invariants; Actions on every PR], wk(9, E),
    [pushed an API key], [secret in code / `.env` committed], [*revoke / rotate first*, then clean the repo], wk(9, E),
    [works on my laptop only], [unpinned deps, absolute paths], [`venv` + pinned `requirements.txt` (+ Docker); relative paths], wk(10, E),
    [accuracy decays after launch], [data / label / concept drift], [KS / chi-squared / PSI on inputs; confidence; label a sample], wk(11, E),
    [API is slow], [model loaded per request; no batching], [`cProfile`; load once; batch], wk(12, E),
    [model too big for the device], [FP32 weights], [INT8 / INT4 quantization, ONNX; re-check accuracy], wk(12, E),
    [LLM gets maths / today's facts wrong], [no tool access], [give it a tool (safe calculator, search)], wk(13, E),
    [agent loops forever, bill grows], [no stopping rule], [`max_steps`, budgets, log each step], wk(13, E),
  )
}

#v(4pt)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([18 · The ten most common project mistakes], accent: palette.red)
  #card(accent: palette.red)[
    #pc[Scaling / feature selection before splitting.][Everything that learns goes inside the `Pipeline`.]
    #v(1pt)
    #pc[One train/test split reported as "the" accuracy.][k-fold CV: mean ± std, plus an untouched test set.]
    #v(1pt)
    #pc[Tuning while peeking at the test set.][Tune on CV / validation; test once at the end.]
    #v(1pt)
    #pc[No seeds, unpinned packages, hard-coded paths.][Seeds, `requirements.txt`, `config.yaml`, relative paths.]
    #v(1pt)
    #pc[API keys and datasets committed to git.][`.env` + `.gitignore`; data on HF Hub / DVC.]
    #v(1pt)
    #pc[`except Exception: pass` hiding failures.][Validate loudly; catch only what you can handle.]
    #v(1pt)
    #pc[Optimising the wrong bottleneck.][Profile first; it is usually loading or Python loops.]
    #v(1pt)
    #pc[Augmenting before the split, or augmenting test data.][Split first; augment the training set only.]
    #v(1pt)
    #pc[Trusting LLM / weak labels blindly.][Hand-check a random sample; measure agreement.]
    #v(1pt)
    #pc[No README; nobody else can run it.][README with install, run and test commands.]
  ]
],
[
  #section-title([19 · Self-check: the whole course])
  #card(accent: palette.green)[
    + Two annotators agree 90 %; each says "yes" 50 % of the time. What is κ?
    + Your CV accuracy is 99 % and production is 80 %. Name two different causes and how to tell them apart.
    + Why must `StandardScaler` sit inside the `Pipeline` passed to `cross_val_score`?
    + A 7 B LLM at INT4 — weights alone, in GB? Does it fit an 8 GB laptop?
    + Production fraud rate doubled but features look unchanged. Which drift, and what do you re-tune?
    #v(2pt)
    #tiny-note[*Answers.* (1) $p_e = 0.5$, $kappa = (0.9 - 0.5) / 0.5 = 0.8$. (2) leakage (fix the pipeline; CV drops) vs. drift (KS / PSI on production inputs show a shift). (3) otherwise it is fitted on the validation fold too — leakage. (4) $7 times 0.5 = 3.5$ GB (≈ 4 GB real): yes. (5) label drift $P(Y)$; the decision threshold.]
  ]

  #gap
  #section-title([20 · Where to go next])
  #card(accent: palette.purple)[
    #table(columns: (auto, 1fr),
      [Topic], [Start here],
      [deep learning], [CNNs, transformers, fine-tuning (fast.ai, d2l.ai)],
      [ML systems], [Chip Huyen, _Designing ML Systems_],
      [MLOps], [_Made With ML_; model registries, pipelines],
      [agents], [MCP servers; evaluation of agents],
    )
    You now know enough to be the person who adds seeds, tests, tracking and monitoring to a project that has none.
  ]
],
)
