#import "common.typ": *
#show: setup.with(week: 7, topic: "Model Evaluation")

// Local helper: self-check question with a short muted answer.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(7, [Model Evaluation], subtitle: [Train/test splits, cross-validation, the right metric, and how not to fool yourself.], part: "models")
#banner[A score means something only if it was measured on data the model and every choice you made never saw, split the way the model will meet the world.]

#v(3pt)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · The mental model], accent: palette.amber)
  #card(accent: palette.amber)[
    Data are samples from an unknown distribution $D$ over $(x, y)$. We want the *generalisation error*
    $ E_"test" = EE_((x,y) tilde D) [cal(L)(f(x), y)] $
    and can only estimate it on $n$ held-out points:
    $ hat(E)_"test" = 1/n sum_(i=1)^n cal(L)(f(x_i), y_i) $
    This works when train and test points are *i.i.d.*: drawn from the same $D$, independently. Time order and repeated subjects (patients, speakers) break the "independent" part, so the split must change (§6).
    #table(columns: (auto, 1fr),
      [Train], [fit the parameters (`model.fit`)],
      [Validation / CV], [choose: model family, depth, features],
      [Test], [sealed envelope: open *once*, at the end],
    )
  ]

  #section-title([2 · Under- vs over-fitting], accent: palette.amber)
  #card(accent: palette.amber)[
    #table(columns: (auto, auto, 1fr),
      [Train], [Test], [Diagnosis → fix],
      [70%], [68%], [*underfit* (high bias) → richer model, better features],
      [85%], [83%], [*good fit* → ship, then monitor],
      [100%], [65%], [*overfit* (high variance) → simpler model, regularise, more data],
    )
    As complexity (tree depth, polynomial degree) grows, training error keeps falling while test error falls then rises: the U-curve. For squared loss,
    $ "expected error" = "bias"^2 + "variance" + "noise" $
    #pitfall[100% training accuracy is a warning, not a result.]
  ]

  #section-title([3 · Essential scikit-learn calls], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #cmd-table(cols: (1.25fr, 1fr),
      [Call], [Use],
      [`train_test_split(..., stratify=y)`], [one hold-out split, class ratio kept],
      [`cross_val_score(est, X, y, cv=cv)`], [array of $K$ fold scores],
      [`cross_validate(..., scoring=[...])`], [several metrics (+ `return_train_score`)],
      [`StratifiedKFold(5, shuffle=True)`], [$K$ folds, same class ratio],
      [`GroupKFold(5)` + `groups=ids`], [no group in two folds],
      [`TimeSeriesSplit(5)`], [train on past, test on future],
      [`make_pipeline(scaler, model)`], [preprocessing + model = one estimator],
      [`DummyClassifier()`], [majority-class baseline: the floor],
    )
    `cv=5` on a classifier already means stratified, but *without* shuffling. Pass a splitter with `shuffle=True, random_state=…` to be explicit and reproducible.
  ]
],
[
  #section-title([4 · K-fold cross-validation], accent: palette.blue)
  #card(accent: palette.blue)[
    Split the data into $K$ folds; each fold is the validation set once while the other $K-1$ train. Report *mean ± std* of the $K$ scores.
```python
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score)

cv = StratifiedKFold(n_splits=5, shuffle=True,
                     random_state=0)
scores = cross_val_score(model, X, y, cv=cv)
print(scores.mean(), scores.std())
# 0.828 0.017 -> "82.8% ± 1.7% (5-fold CV)"
```
    #table(columns: (auto, auto, 1fr),
      [$K$], [Train share], [Trade-off],
      [5], [80%], [default; good balance],
      [10], [90%], [less pessimistic, 2× the fits of $K=5$],
      [$n$ (LOO)], [$n-1$], [tiny data only; slow, high-variance],
    )
    One train/test split can swing 10+ points with the random seed; CV averages that luck away and tells you how big it is. After choosing, *refit the winner on all non-test data*.
  ]

  #section-title([5 · Leakage-free preprocessing: `Pipeline`], accent: palette.red)
  #card(accent: palette.red)[
    Anything *fitted* (scaler, imputer, feature selector, PCA, target encoder) must be fitted on the training fold only.
```python
# ✗ WRONG: scaler/selector saw every fold
Xs = StandardScaler().fit_transform(X)
cross_val_score(LogisticRegression(), Xs, y)

# ✓ RIGHT: refit inside each training fold
from sklearn.pipeline import make_pipeline
pipe = make_pipeline(StandardScaler(),
                     LogisticRegression())
cross_val_score(pipe, X, y, cv=cv)
```
    *Worked leakage example* (try it): 100 rows, 5,000 pure-noise features, random 0/1 labels, so the honest accuracy is 50%. Pick the 20 "best" features on *all* rows, then 5-fold CV: *85%*. Same selector inside a pipeline: *48%*. The 35-point gain was leaked from the test folds.
```python
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)
```
  ]

  #section-title([6 · Decision guide: which splitter?], accent: palette.green)
  #card(accent: palette.green, inset: 5pt)[
    #table(columns: (1.2fr, 1fr),
      [Your data], [Splitter],
      [Classification, i.i.d. rows], [`StratifiedKFold`],
      [Regression, i.i.d. rows], [`KFold(shuffle=True)`],
      [Several rows per patient / user / speaker / document], [`GroupKFold`],
      [Groups *and* imbalanced classes], [`StratifiedGroupKFold`],
      [Few subjects (wearables, clinical)], [`LeaveOneGroupOut`],
      [Ordered in time (prices, sensors, sales)], [`TimeSeriesSplit`],
      [Under ~50 rows], [`LeaveOneOut` / repeated K-fold],
    )
    Ask: *"how will the model meet new data?"* New patients → split by patient. Next month → split by time. The split must mimic deployment.
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([7 · Metrics beyond accuracy], accent: palette.purple)
  #card(accent: palette.purple)[
    *Confusion matrix* (sklearn layout: rows = true, columns = predicted):
    #align(center, table(columns: (auto, auto, auto),
      [], [pred 0], [pred 1],
      [true 0], [TN], [FP],
      [true 1], [FN], [TP],
    ))
    #table(columns: (auto, auto, 1fr),
      [Metric], [Formula], [Answers],
      [Accuracy], [$("TP"+"TN") slash N$], [fraction right overall],
      [Precision], [$"TP" slash ("TP"+"FP")$], [when I say "yes", am I right?],
      [Recall], [$"TP" slash ("TP"+"FN")$], [of real "yes", how many found?],
      [F1], [$2 P R slash (P + R)$], [harmonic mean of $P$, $R$],
    )
    *ROC-AUC*: area under the true-positive-rate vs false-positive-rate curve as the threshold moves = probability a random positive gets a higher score than a random negative (0.5 = chance, 1 = perfect). Needs *scores*, not 0/1 predictions.
```python
from sklearn.metrics import (confusion_matrix,
    classification_report, roc_auc_score)
y_pred = pipe.predict(X_te)
tn, fp, fn, tp = confusion_matrix(
    y_te, y_pred).ravel()
print(classification_report(y_te, y_pred))
p1 = pipe.predict_proba(X_te)[:, 1]  # scores
print(roc_auc_score(y_te, p1))  # not y_pred
```
    In CV: `scoring="f1"`, `"recall"`, `"precision"`, `"roc_auc"`, `"average_precision"` (PR-AUC), `"f1_macro"` (multi-class); regression: `"neg_root_mean_squared_error"`, `"r2"`.
  ]
],
[
  #section-title([Worked example · when accuracy lies], accent: palette.purple)
  #card(accent: palette.purple, fill: soft(palette.purple, amount: 95%))[
    Screening 1,000 patients; 50 (5%) have the disease.
    #table(columns: (1fr, auto, auto, auto, auto),
      [Model], [Acc.], [Prec.], [Recall], [F1],
      [Always "healthy"], [*95%*], [—], [0.00], [0.00],
      [Model M: TP 40, FN 10, FP 60, TN 890], [93%], [0.40], [*0.80*], [0.53],
    )
    Model M: accuracy $= (40 + 890) slash 1000 = 0.93$, precision $= 40 slash 100 = 0.40$, recall $= 40 slash 50 = 0.80$, F1 $= 2(0.4)(0.8) slash 1.2 approx 0.53$. \
    The useless model has *higher accuracy*. M finds 80% of sick patients at the cost of 60 false alarms, which is usually the right trade for screening. With imbalanced classes, always show the confusion matrix and a `DummyClassifier` baseline.
  ]

  #section-title([8 · Decision guide: which metric?], accent: palette.purple)
  #card(accent: palette.purple, inset: 5pt)[
    #table(columns: (1.3fr, 1fr),
      [Situation], [Report],
      [Balanced classes, equal error costs], [accuracy],
      [Missing a positive is costly (disease, fraud)], [recall (at usable precision)],
      [False alarm is costly (spam to inbox, arrests)], [precision],
      [Imbalanced, need one number], [F1 or PR-AUC],
      [Ranking quality, threshold chosen later], [ROC-AUC],
      [Regression], [MAE (robust), RMSE (punishes big errors)],
    )
    Pick the metric *before* tuning, and use the same one in CV, tuning and the final report. Predictions come from a threshold on scores (default 0.5); moving it trades precision for recall.
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([9 · Time series and grouped data], accent: palette.teal)
  #card(accent: palette.teal)[
```python
from sklearn.model_selection import (
    TimeSeriesSplit, GroupKFold)

tscv = TimeSeriesSplit(n_splits=5)
for tr, te in tscv.split(X):        # 198 rows
    print(tr[0], tr[-1], "->", te[0], te[-1])
# 0 32 -> 33 65     0 65 -> 66 98   ...
# 0 164 -> 165 197   (train grows,
#                       test is the future)

gkf = GroupKFold(n_splits=5)
scores = cross_val_score(pipe, X, y, cv=gkf,
                         groups=patient_ids)
```
    #pitfall[Shuffled K-fold on daily prices: the model trains on Thursday to "predict" Wednesday.] \
    #pitfall[Ten scans per patient split at random: the model learns to recognise *patients*, not disease.]
  ]

  #section-title([10 · Nested CV: tune *and* evaluate honestly], accent: palette.navy)
  #card(accent: palette.navy)[
    `GridSearchCV.best_score_` is the *maximum* over many tries, so it is optimistically biased. Nested CV puts the whole search inside an outer CV loop:
```python
from sklearn.model_selection import (
    GridSearchCV)
inner = StratifiedKFold(3, shuffle=True,
                        random_state=0)
outer = StratifiedKFold(5, shuffle=True,
                        random_state=1)
search = GridSearchCV(
    pipe, {"logisticregression__C":
           [0.01, 0.1, 1, 10]},
    cv=inner, scoring="f1")
scores = cross_val_score(search, X, y,
                    cv=outer, scoring="f1")
print(scores.mean())  # honest estimate
search.fit(X, y)  # final model, best params
```
    Cost: $5 times (4 times 3 + 1) = 65$ fits. The outer score estimates the *whole procedure* (search + fit); the final model comes from `search.fit` on all data. Step names in `make_pipeline` are the lower-cased class names.
  ]
],
[
  #section-title([11 · Comparing models: the protocol], accent: palette.green)
  #card(accent: palette.green)[
    + Fix the metric and the splitter (§6, §8) and a test set if you have enough data.
    + Baseline: `DummyClassifier` (the floor) and a simple model (logistic regression).
    + Same `cv` object for every candidate (same folds = fair comparison).
    + Compare mean ± std; differences smaller than the std are not convincing.
    + Prefer the simpler model when scores are close.
    + Refit the winner on all training data; score the test set once.
```python
cands = {"dummy": DummyClassifier(),
         "logreg": pipe,
         "rf": RandomForestClassifier(
                   random_state=0)}
for name, m in cands.items():
    s = cross_val_score(m, X, y, cv=cv,
                        scoring="f1")
    print(name, s.mean(), s.std())
```
  ]

  #section-title([12 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[Scoring on training data.] #check[Held-out data or CV.] \
    #pitfall[Picking hyper-parameters by test score.] #check[Choose by CV; test once.] \
    #pitfall[Scaling / selecting features before CV.] #check[`Pipeline` inside CV.] \
    #pitfall[Reporting the best of many seeds or splits.] #check[Mean ± std over folds/seeds.] \
    #pitfall[Accuracy on a 95/5 dataset.] #check[Confusion matrix, recall, F1, PR-AUC.] \
    #pitfall[`roc_auc_score(y, model.predict(X))`.] #check[Pass scores: `predict_proba(X)[:, 1]`.] \
    #pitfall[Random K-fold on time series or repeated subjects.] #check[`TimeSeriesSplit`, `GroupKFold`.] \
    #pitfall[Quoting `best_score_` as the final estimate.] #check[Nested CV or a fresh test set.]
  ]

  #section-title([13 · Self-check], accent: palette.navy)
  #card(accent: palette.navy)[
    #set enum(spacing: 5pt)
    + #qa([Train 99%, test 60%. What happened and what do you try?], [overfitting; simpler model, regularise, more data.])
    + #qa([3 recordings each from 40 speakers. Which splitter?], [`GroupKFold` with speaker id.])
    + #qa([Fraud is 1% of transactions; your model is 99% accurate. Good?], [unknown: the dummy also scores 99%; check recall / PR-AUC.])
    + #qa([Why does `StandardScaler().fit_transform(X)` before CV inflate scores?], [the test folds' mean/std leaked into training.])
    + #qa([`GridSearchCV` reports 0.91. Why might the true score be lower?], [it is the best of many tries; use nested CV.])
  ]
],
)
