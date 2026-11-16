#import "common.typ": *
#show: setup.with(week: 8, topic: "Tuning & Tracking")

// Local helper: self-check question with a short muted answer.
#let keep(body) = block(breakable: false, width: 100%, body)
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(8, [Hyperparameter Tuning & Experiment Tracking], subtitle: [Search the knobs efficiently, keep the test set sealed, and record every run.], part: "models")
#banner[Tuning is a search over an expensive, noisy function: spend trials where they matter, judge them with CV, and log every one.]

#v(3pt)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Parameters vs hyperparameters], accent: palette.amber)
  #card(accent: palette.amber)[
    #table(columns: (auto, 1fr, 1fr),
      [], [Parameters], [Hyperparameters],
      [Set by], [training (`fit`)], [you, before `fit`],
      [Examples], [weights, split thresholds], [`max_depth`, `C`, learning rate],
      [Chosen with], [the training data], [CV on the training data],
    )
    #v(2pt)
    *The tuning loop*: a search strategy proposes a configuration $lambda$ → score it with $K$-fold CV → record → propose the next. The objective $f(lambda) = "CV score"$ is *expensive* (K fits) and *noisy* (fold luck), and you get a fixed budget of trials.
  ]

  #section-title([2 · Grid search], accent: palette.amber)
  #card(accent: palette.amber)[
```python
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold)
cv = StratifiedKFold(5, shuffle=True,
                     random_state=0)
pipe = make_pipeline(StandardScaler(),
                     LogisticRegression())
grid = GridSearchCV(
    pipe,
    {"logisticregression__C":
         [0.01, 0.1, 1, 10, 100]},
    cv=cv, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
grid.best_params_, grid.best_score_
grid.best_estimator_   # refit on all X_train
```
    *Cost* $= product_j |"values"_j| times K$ fits (+1 refit). \
    _Example_: 3 × 3 × 3 = 27 configs × 5 folds = *135* fits. Add two knobs with 5 values each: 675 × 5 = *3,375* fits. Grids explode exponentially with the number of knobs.
  ]

  #section-title([3 · Random search], accent: palette.amber)
  #card(accent: palette.amber)[
```python
from scipy.stats import loguniform, randint
from sklearn.model_selection import (
    RandomizedSearchCV)
space = {
  "n_estimators": randint(50, 500),
  "max_depth":    randint(2, 30),
  "max_features": loguniform(0.05, 1.0)}
rs = RandomizedSearchCV(
    RandomForestClassifier(random_state=0),
    space, n_iter=60, cv=cv, scoring="f1",
    random_state=0, n_jobs=-1)
rs.fit(X_train, y_train)
```
    *Why random beats grid* (Bergstra & Bengio, 2012): usually only 1–2 knobs really matter. A 5 × 5 grid tries only *5* distinct values of the important knob; 25 random trials try *25*.
  ]

  #keep[
  #section-title([Worked example · the "60 random trials" rule], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    Suppose the best 5% of the search space counts as "good". Each random trial lands there with probability 0.05, independently, so
    $ P("at least one good in" n) = 1 - 0.95^n $
    $n = 20$: $1 - 0.95^20 approx 0.64$. #h(6pt) $n = 60$: $1 - 0.95^60 approx 0.95$. \
    60 trials find a top-5% configuration 95% of the time, *however many dimensions* the space has. A grid gives no such guarantee.
  ]]
],
[
  #section-title([4 · Bayesian optimisation (the idea)], accent: palette.blue)
  #card(accent: palette.blue)[
    Grid and random search ignore past results. BayesOpt learns from them:
    + Fit a *surrogate* model to the trials so far: a guess $mu(lambda)$ plus an uncertainty $sigma(lambda)$ (a Gaussian process, or Optuna's TPE).
    + Score every candidate with an *acquisition function*, e.g. Expected Improvement: how much better than the current best could this point be? High $mu$ = *exploit*; high $sigma$ = *explore*.
    + Evaluate the best candidate, add it, repeat.
    #table(columns: (auto, 1fr, 1fr),
      [], [Active learning], [Bayesian optimisation],
      [Goal], [learn $f$ everywhere], [find $arg max f$],
      [Sample where], [$sigma$ is largest], [EI (or UCB) is largest],
      [Used for], [choosing what to label], [choosing hyperparameters],
    )
    Gold-mining analogy (Agnihotri & Batra, _Distill_ 2020): every drill costs money, so drill where gold is likely *or* where you know least.
  ]

  #section-title([5 · Optuna], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import optuna

def objective(trial):
    params = {
      "n_estimators": trial.suggest_int(
          "n_estimators", 50, 500),
      "max_depth": trial.suggest_int(
          "max_depth", 2, 30),
      "max_features": trial.suggest_float(
          "max_features", 0.05, 1.0,
          log=True),
      "criterion": trial.suggest_categorical(
          "criterion", ["gini", "entropy"]),
    }
    model = RandomForestClassifier(
        **params, random_state=0)
    return cross_val_score(model, X_train,
        y_train, cv=cv, scoring="f1").mean()

study = optuna.create_study(
    direction="maximize",   # or "minimize"
    sampler=optuna.samplers.TPESampler(
        seed=0))
study.optimize(objective, n_trials=50)
study.best_params, study.best_value
study.trials_dataframe()     # every trial
optuna.importance.get_param_importances(
    study)          # which knobs mattered
```
    #cmd-table(cols: (1.45fr, 1fr),
      [Call], [Meaning],
      [`suggest_int(name, lo, hi)`], [integer in [lo, hi]],
      [`suggest_float(..., log=True)`], [sample on a log scale],
      [`suggest_categorical(name, [...])`], [pick from a list],
      [`TPESampler(seed=0)`], [default sampler; seed it],
      [`optuna.samplers.GPSampler()`], [Gaussian-process BayesOpt],
    )
    *Pruning* stops hopeless trials early (iterative training, e.g. epochs); create the study with `pruner=optuna.pruners.MedianPruner()` and inside the training loop:
```python
trial.report(val_score, step=epoch)
if trial.should_prune():
    raise optuna.TrialPruned()
```
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([6 · Decision guide: which search?], accent: palette.green)
  #card(accent: palette.green, inset: 5pt)[
    #table(columns: (1.2fr, 1fr),
      [Situation], [Use],
      [1–2 knobs, few values, cheap fits], [`GridSearchCV`],
      [3+ knobs, or you don't know which matter], [`RandomizedSearchCV`, 30–60 trials],
      [Each fit is slow (minutes+), budget < 100 trials], [Optuna (TPE / GP)],
      [Neural nets, gradient boosting with epochs], [Optuna + pruning],
      [Which model family at all?], [CV a few families with defaults first (Week 7), then tune the winner],
    )
  ]

  #section-title([7 · Designing the search space], accent: palette.green)
  #card(accent: palette.green)[
    - *Log scale* for scale-like knobs: `C`, `alpha`, learning rate. Try $10^(-3), 10^(-2), ..., 10^2$, not $0.1, 0.2, 0.3$.
    - Start with the 2–4 knobs that matter (trees: depth, leaf size, features; boosting: learning rate, n_estimators; SVM: `C`, `gamma`).
    - If the best value sits on the *edge* of a range, widen the range and re-run.
    - Pipelines: prefix with the step name: `"svc__C"`, `"logisticregression__C"`.
    - Fix the metric (`scoring=`) before you start.
  ]

  #section-title([8 · Overfitting the validation set], accent: palette.red)
  #card(accent: palette.red)[
    Every trial's CV score is true score + noise. The *maximum* over many trials picks up the luckiest noise.
    *Worked example*: 100 configurations, all truly 80% accurate; each CV estimate has standard error 2 points. The expected maximum of 100 standard normals is about 2.5, so the "best" trial reports about $80 + 2.5 times 2 = 85%$. Nothing is better than any other; you selected noise. \
    #check[Report a *fresh test set* or *nested CV* (Week 7), never `best_score_`.] \
    #check[Among configurations within one std of the best, prefer the simplest.] \
    #pitfall[Tuning, peeking at the test score, tuning again: the test set has become a validation set.]
  ]
],
[
  #section-title([9 · Experiment tracking with Trackio], accent: palette.teal)
  #card(accent: palette.teal)[
    Local-first, free (Hugging Face): logs to SQLite under `~/.cache/huggingface/trackio`; no account needed.
```python
import trackio

trackio.init(project="cs203-week08",
             name="rf-optuna",
             config={"sampler": "TPE",
                     "n_trials": 50,
                     "seed": 0})

def objective(trial):
    ...                       # as in §5
    score = cross_val_score(...).mean()
    trackio.log(
        {"cv_f1": score,
         "max_depth": params["max_depth"]},
        step=trial.number)
    return score

study.optimize(objective, n_trials=50)
trackio.log({"best_cv_f1": study.best_value})
trackio.finish()
```
```bash
trackio show --project cs203-week08
trackio list runs --project cs203-week08
```
    One `init` … `finish` = one *run*; each `log` call adds a step. Runs in the same project are overlaid on the dashboard. `trackio.alert(title=..., text=...)` flags problems (e.g. a large train–val gap).
  ]

  #section-title([10 · What to record for every run], accent: palette.teal)
  #card(accent: palette.teal, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Config], [all hyperparameters, model class, data version, seed],
      [Metrics], [CV mean *and* std, train score, per-step curves],
      [Artifacts], [the saved model, plots, confusion matrix],
      [Environment], [git commit hash, package versions (Week 10)],
      [Notes], [a meaningful run name (`rf-depth10-seed0`), tags],
    )
    Storage is cheap; re-running last Tuesday's experiment is not.
  ]
],
)

#pagebreak(weak: true)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([11 · Tuning checklist], accent: palette.navy)
  #card(accent: palette.navy)[
    + Split off a test set (or plan nested CV). Do not touch it.
    + Baselines: `DummyClassifier`, then a simple model.
    + Pick the metric and the CV splitter (Week 7).
    + Put preprocessing in a `Pipeline` so it is refit per fold.
    + Random search (or Optuna) over 2–4 important knobs, 30–60 trials, log-scale where needed.
    + Seed everything: estimator `random_state`, splitter, search `random_state` / `TPESampler(seed=…)`.
    + Log every trial; inspect the top few, not just the best.
    + Refit the chosen config on all training data; score the test set once; report mean ± std.
  ]
],
[
  #section-title([12 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[`C` in `[0.1, 0.2, 0.3]`.] #check[`loguniform(1e-3, 1e2)` / `log=True`.] \
    #pitfall[Huge grid over 6 knobs.] #check[60 random trials.] \
    #pitfall[Scaling `X` before `GridSearchCV`.] #check[Scaler inside the pipeline.] \
    #pitfall[Reporting `best_score_` as final accuracy.] #check[Test set or nested CV.] \
    #pitfall[Best value at the edge of the range.] #check[Widen the range.] \
    #pitfall[Results in notebook printouts only.] #check[`trackio.log` every trial.] \
    #pitfall[Unseeded sampler; can't rerun the study.] #check[`TPESampler(seed=0)`.] \
    #pitfall[Optuna `n_jobs > 1` and expecting identical reruns.] #check[Parallel trials change the order.]
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([13 · Reading the results], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import pandas as pd
res = pd.DataFrame(rs.cv_results_)
cols = ["params", "mean_test_score",
        "std_test_score", "rank_test_score"]
res[cols].sort_values(
    "rank_test_score").head()
```
    - Several configs within one `std_test_score` of the top? They are tied; pick the simplest or cheapest.
    - Optuna plots (need `plotly`), all in `optuna.visualization`: `plot_optimization_history`, `plot_param_importances`, `plot_contour`; each takes the `study`.
    - Best-so-far curve flat for the last half of the trials → budget was enough.
  ]
],
[
  #section-title([14 · AutoML: find the ceiling], accent: palette.purple)
  #card(accent: palette.purple)[
    AutoML = loop over model *families* and their hyperparameters, keep the best (tools: AutoGluon, FLAML, auto-sklearn). The DIY version is a few lines:
```python
families = {
  "logreg": (pipe, {"logisticregression__C":
                   [0.01, 1, 100]}),
  "rf": (RandomForestClassifier(),
         {"max_depth": [5, 10, None]}),
}
for name, (est, grid) in families.items():
    g = GridSearchCV(est, grid, cv=cv,
                     scoring="f1")
    g.fit(X_train, y_train)
    print(name, round(g.best_score_, 3))
```
    If a simple, interpretable model is within noise of the AutoML ceiling, ship the simple one.
  ]
],
)

#section-title([15 · Self-check], accent: palette.navy)
#card(accent: palette.navy)[
  #grid(columns: (1fr, 1fr), gutter: 6mm,
  [
    #set enum(spacing: 5pt)
    + #qa([A grid has 4 knobs × 5 values with 5-fold CV. How many fits?], [$5^4 times 5 = 3125$ (+1 refit).])
    + #qa([Why does random search often beat grid search with the same budget?], [more distinct values of the knobs that matter.])
    + #qa([Why sample the learning rate with `log=True`?], [its effect is multiplicative; 0.001 vs 0.01 matters as much as 0.1 vs 1.])
  ],
  [
    #set enum(spacing: 5pt, start: 4)
    + #qa([Optuna's best trial has CV 0.91 after 300 trials. Is 0.91 your expected test score?], [no: max of noisy scores is biased up; use a test set.])
    + #qa([How does Bayesian optimisation differ from active learning?], [same surrogate; BO samples where the max is likely, AL where uncertainty is largest.])
  ],
  )
]
