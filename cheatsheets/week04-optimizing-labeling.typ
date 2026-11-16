#import "common.typ": *
#show: setup.with(week: 4, topic: "Optimizing Labeling")

// Local override: keep each section title on the same page as its card.
#let _section-title = section-title
#let section-title(title, accent: palette.navy) = block(sticky: true, _section-title(title, accent: accent))
// Local helper: self-check question with a short answer hint.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(4, [Optimizing the Labeling Process], subtitle: [Active learning, weak supervision, LLM labelling and noisy-label detection, each in a few lines of numpy and scikit-learn.], part: "data")
#banner[Spend human effort only where it adds information: let the model choose what to label, let code and LLMs label the easy bulk, and audit everything against a small gold set.]

#v(3pt)
// ---------------------------------------------------------------- page 1
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Four levers on labelling cost], accent: palette.teal)
  #card(accent: palette.teal, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Lever], [Idea → typical gain],
      [Active learning], [model picks the *most informative* items → 2–10× fewer labels],
      [Weak supervision], [*labelling functions* (rules) → 10–100× faster],
      [LLM labelling], [LLM annotates, humans audit → 10–50× cheaper],
      [Noisy labels], [find and fix wrong labels → a few % accuracy],
    )
    #tiny-note[Order-of-magnitude figures from the lecture; your mileage depends on the task. All four combine (§9).]
  ]

  #section-title([2 · The active learning loop], accent: palette.blue)
  #card(accent: palette.blue)[
    + Label a small random *seed* set $L$ (10–50 items, every class present).
    + Train a model on $L$.
    + Score every item in the unlabelled *pool* $U$ by uncertainty.
    + Send the top-$k$ items to a human (the *oracle*); move them from $U$ to $L$.
    + Retrain; repeat until the budget is spent or accuracy plateaus.
    #v(2pt)
    *Why it works*: confident items ("Amazing film!") teach little; items near the decision boundary ("Not bad", "It was okay") move it the most.
  ]

  #section-title([3 · Three uncertainty scores], accent: palette.purple)
  #card(accent: palette.purple)[
    For predicted class probabilities $p_1 >= p_2 >= dots >= p_K$:
    #v(2pt)
    #table(columns: (auto, auto, 1fr),
      [Strategy], [Score], [Query the item with…],
      [Least confident], [$1 - p_1$], [*largest* score],
      [Margin], [$p_1 - p_2$], [*smallest* gap],
      [Entropy], [$-sum_k p_k ln p_k$], [*largest* entropy],
    )
    #v(2pt)
    Two classes: all three pick the item nearest $p = 0.5$. Three or more: they can disagree (§4).
  ]

  #section-title([4 · Worked example: they disagree], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
    Two unlabelled reviews, classes (Pos, Neu, Neg): $p_A = (0.50, 0.30, 0.20)$ and $p_B = (0.45, 0.45, 0.10)$.
    #v(2pt)
    #table(columns: (auto, 1fr, 1fr, 1fr), align: center,
      [Item], [$1 - p_1$ ↑], [$p_1 - p_2$ ↓], [entropy ↑],
      [A], [0.50], [0.20], [*1.03*],
      [B], [*0.55*], [*0.00*], [0.95],
    )
    #v(2pt)
    $H_A = -(0.5 ln 0.5 + 0.3 ln 0.3 + 0.2 ln 0.2) = 0.347 + 0.361 + 0.322 = 1.03$. Least-confident and margin query *B* (a two-way tie); entropy queries *A* (mass spread over all three classes).
  ]
],
[
  #section-title([5 · Active learning from scratch], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import numpy as np
from sklearn.linear_model import (
    LogisticRegression)

def least_confident(P):
    return 1 - P.max(axis=1)
def margin(P):              # small = unsure
    s = np.sort(P, axis=1)
    return s[:, -1] - s[:, -2]
def entropy(P):
    return -(P * np.log(P + 1e-12)).sum(1)

rng = np.random.default_rng(0)
labeled = list(rng.choice(len(X_pool), 20,
                          replace=False))
for rnd in range(10):
    model = LogisticRegression(max_iter=1000)
    model.fit(X_pool[labeled],
              y_pool[labeled])
    print(rnd, len(labeled),
          model.score(X_test, y_test))
    pool = np.setdiff1d(
        np.arange(len(X_pool)), labeled)
    P = model.predict_proba(X_pool[pool])
    top = np.argsort(-entropy(P))[:10]
    labeled += list(pool[top])   # ask oracle
```
    #tiny-note[In a lab simulation `y_pool` is already known, so "asking the oracle" just reveals it. For the *random baseline* use `top = rng.choice(len(pool), 10, replace=False)` instead; plot test accuracy against labels used for both. Libraries such as modAL wrap this loop but are no longer maintained; the loop above is all you need.]
  ]

  #section-title([6 · Active learning in practice], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Issue], [What to do],
      [Cold start], [early uncertainty is noise: seed randomly (stratified), then switch],
      [Batches], [query 10–50 at a time; retrain per batch],
      [Duplicates], [top-$k$ are often near-copies: k-means on the top 100, take one per cluster],
      [Rare classes], [mix in random or class-stratified picks],
      [Stopping], [budget spent, or learning curve flat],
      [Bias], [$L$ is no longer random: test on a *random* set],
      [Committee], [several models; query where votes split most],
      [Regression], [query where ensemble predictions spread most],
    )
```python
# diverse batch: 1 item per cluster of the
# 100 most uncertain (cand is sorted by H)
from sklearn.cluster import KMeans
cand = pool[np.argsort(-entropy(P))[:100]]
g = KMeans(n_clusters=10).fit_predict(
        X_pool[cand])
batch = [cand[g == k][0] for k in range(10)]
```
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 2
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([7 · Weak supervision: labelling functions], accent: palette.teal)
  #card(accent: palette.teal)[
    A *labelling function* (LF) encodes one heuristic. It returns a label or *abstains*. Many noisy LFs, combined, label thousands of items in seconds.
```python
import numpy as np
POS, NEG, ABSTAIN = 1, 0, -1

def lf_good(x):              # keyword
    t = x["text"].lower()
    return POS if "good" in t else ABSTAIN
def lf_terrible(x):          # keyword
    t = x["text"].lower()
    return NEG if "terrible" in t else ABSTAIN
def lf_rating(x):            # metadata rule
    if x["rating"] > 7: return POS
    if x["rating"] < 4: return NEG
    return ABSTAIN

lfs = [lf_good, lf_terrible, lf_rating]
L = np.array([[lf(x) for lf in lfs]
              for x in rows])  # items x LFs

fires = L != ABSTAIN
coverage = fires.mean(axis=0)     # per LF
overlap = (fires.sum(axis=1) >= 2).mean()
conflict = ((L == POS).any(axis=1)
            & (L == NEG).any(axis=1)).mean()
```
    #tiny-note[*Accuracy* $alpha$ = how often an LF is right *when it votes*. LF types: keywords/regex, metadata rules (rating, awards), external lists (IMDb top 250), other models (a sentiment lexicon, an LLM). Snorkel automates this but is no longer actively maintained; plain Python is enough.]
  ]

  #section-title([8 · Majority vote], accent: palette.blue)
  #card(accent: palette.blue)[
```python
def majority_vote(row):
    pos = (row == POS).sum()
    neg = (row == NEG).sum()
    if pos == neg:         # tie or no votes
        return ABSTAIN
    return POS if pos > neg else NEG

y_mv = np.array([majority_vote(r) for r in L])
```
    #tiny-note[Treats every LF as equally reliable. Drop items where all LFs abstain (or ties) before training.]
  ]

  #section-title([9 · Putting the levers together], accent: palette.navy)
  #card(accent: palette.navy)[
    + Hand-label a *gold set* (a few hundred items) first: it measures everything below.
    + *LFs* label the easy bulk; estimate their $alpha$ on the gold set; weighted vote.
    + An *LLM* labels items where the LFs abstain or conflict.
    + *Active learning* sends the items the model is least sure about to humans.
    + *Out-of-fold* checks flag suspicious labels for a second look.
    + Train the final model; report accuracy on an untouched, randomly drawn test set.
  ]
],
[
  #section-title([10 · Weighted vote: trust accurate LFs more], accent: palette.purple)
  #card(accent: palette.purple)[
    Give LF $i$ (accuracy $alpha_i$) the log-odds weight
    #align(center)[$w_i = ln alpha_i / (1 - alpha_i)$]
    Add the weights of the LFs voting each way, $S_"pos" = sum_(i "votes POS") w_i$ and $S_"neg" = sum_(i "votes NEG") w_i$; then
    #align(center)[$P("POS") = sigma(S_"pos" - S_"neg") = e^(S_"pos") / (e^(S_"pos") + e^(S_"neg")).$]
    #tiny-note[$sigma(z) = 1 \/ (1 + e^(-z))$: a two-class softmax over $(S_"pos", S_"neg")$. Assumes independent LFs and balanced classes (naive Bayes).]
```python
alpha = np.array([0.80, 0.95, 0.90])
w = np.log(alpha / (1 - alpha))
def p_pos(row):
    s = (w[row == POS].sum()
         - w[row == NEG].sum())
    return 1 / (1 + np.exp(-s))

p = np.array([p_pos(r) for r in L])
keep = fires.any(axis=1)   # not all abstain
y_weak = (p[keep] > 0.5).astype(int)
conf = np.abs(2 * p[keep] - 1)    # 0..1
clf = LogisticRegression()
clf.fit(X[keep], y_weak, sample_weight=conf)
```
  ]

  #section-title([11 · Worked example: two LFs], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
    LF#sub[1] ("good" → POS) has $alpha_1 = 0.8$: $w_1 = ln 4 = 1.39$. \
    LF#sub[2] (rating rule) has $alpha_2 = 0.9$: $w_2 = ln 9 = 2.20$.
    #v(2pt)
    #table(columns: (1fr, auto, auto, auto, auto),
      [Review], [LF#sub[1]], [LF#sub[2]], [$S_"pos" - S_"neg"$], [$P("POS")$],
      ["good movie" (8.0)], [POS], [POS], [$3.58$], [$36\/37 = 0.97$],
      ["good, boring" (5.0)], [POS], [—], [$1.39$], [$4\/5 = 0.80$],
      ["terrible" (2.0)], [—], [NEG], [$-2.20$], [$1\/10 = 0.10$],
      ["good fun" (3.0)], [POS], [NEG], [$-0.81$], [$4\/13 = 0.31$],
    )
    #v(2pt)
    Since $e^(w_i) = alpha_i \/ (1 - alpha_i)$, the numbers are simple odds: in the conflict row the odds are $4 : 9$. Majority vote calls that row a tie; the weighted vote sides with the more accurate LF.
  ]

  #section-title([12 · Where do the accuracies come from?], accent: palette.amber)
  #card(accent: palette.amber)[
    *Simplest*: hand-label a small dev set (100–200 items) and measure each LF where it fires:
```python
f = L_dev[:, j] != ABSTAIN
alpha_j = (L_dev[f, j] == y_dev[f]).mean()
```
    *Without any labels* (what Snorkel's label model does): for binary LFs that err independently, two LFs agree when both are right or both are wrong,
    #align(center)[$P("agree"_(i j)) = alpha_i alpha_j + (1 - alpha_i)(1 - alpha_j).$]
    Write $a_i = 2 alpha_i - 1$ and $c_(i j) = 2 P("agree"_(i j)) - 1$; then $c_(i j) = a_i a_j$. Three LFs give three equations, so $a_1 = sqrt(c_(12) c_(13) \/ c_(23))$, and so on. E.g. agreements $0.85, 0.80, 0.90$ give $alpha approx (0.86, 0.98, 0.91)$. With more LFs, fit the over-determined system by least squares.
    #tiny-note[Two LFs give one equation in two unknowns: not solvable. Correlated LFs (two keyword lists for the same idea) break the independence assumption and inflate confidence.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 3
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([13 · LLM labelling with Gemini], accent: palette.blue)
  #card(accent: palette.blue)[
```python
# pip install google-genai pydantic
from typing import Literal
from pydantic import BaseModel
from google import genai
from google.genai import types

client = genai.Client()  # GEMINI_API_KEY env

Sentiment = Literal["POSITIVE", "NEGATIVE",
                    "NEUTRAL"]
class Label(BaseModel):
    label: Sentiment
    confidence: float     # self-reported 0-1

SYSTEM = """Classify the sentiment of a movie
review. POSITIVE: the reviewer enjoyed it.
NEGATIVE: they did not. NEUTRAL: no clear
opinion. Examples:
"Loved it!" -> POSITIVE
"Two hours I will never get back" -> NEGATIVE
"""

def llm_label(review: str) -> Label:
    r = client.models.generate_content(
        model="gemini-flash-latest",
        contents=f"Review: {review}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0,
            response_mime_type=
                "application/json",
            response_schema=Label))
    return r.parsed       # a validated Label
```
    #check[Clear label definitions + a few examples (few-shot); `temperature=0`; structured output, so no string parsing.] \
    #check[Before trusting a batch: label 50–100 items by hand and compute `cohen_kappa_score(human, llm)`.] \
    #check[*Hybrid*: send an item to a human when confidence is low, when the LLM disagrees with the LF vote, or at random (≈5%, audit).] \
    #pitfall[Trusting self-reported confidence: it is poorly calibrated; use it only to rank items for review. LLMs also struggle with sarcasm, jargon and fine 5-level scales.]
  ]

  #section-title([14 · Decision guide], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, 1fr),
      [Situation], [Start with],
      [< 1,000 items], [just label them by hand],
      [1k–10k items, fixed budget], [active learning],
      [clear rules/keywords exist], [weak supervision (+ AL for leftovers)],
      [no rules, API budget available], [LLM labelling + human audit],
      [high precision required], [humans (+ AL to choose items)],
      [existing labels look noisy], [out-of-fold confidence check],
    )
  ]
],
[
  #section-title([15 · Finding wrong labels], accent: palette.red)
  #card(accent: palette.red)[
    Label noise of 5–20% is common. Idea: if a model trained *without* an item is confident that item's label is wrong, flag it. The predictions must be *out-of-sample*; a model scored on its own training data has memorised the bad labels.
```python
from sklearn.model_selection import (
    cross_val_predict)
P = cross_val_predict(
    LogisticRegression(max_iter=1000),
    X, y, cv=5, method="predict_proba")
p_given = P[np.arange(len(y)), y]
suspects = np.argsort(p_given)[:50]  # review
```
    #tiny-note[`y` must hold class indices 0..K−1. The `cleanlab` library refines this ("confident learning"): `find_label_issues(labels=y, pred_probs=P)`.]
    #table(columns: (auto, 1fr),
      [Noise level], [Response],
      [< 5%], [usually tolerable],
      [5–15%], [review the suspects: relabel important ones, drop the rest],
      [> 15%], [fix the labelling process (guideline, annotators, LFs)],
    )
  ]

  #section-title([16 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[Uncertainty sampling from a 5-example model: noise, not information.] \
    #pitfall[Evaluating on the actively selected items. Keep a random test set.] \
    #pitfall[Writing `softmax(Σw_pos − Σw_neg)`: softmax of one number is always 1. Use $sigma(S_"pos" - S_"neg")$.] \
    #pitfall[Scoring label errors with in-sample predictions.] \
    #pitfall[Two near-identical LFs counted as independent evidence.] \
    #check[A hand-labelled gold set guards every method on this sheet.]
  ]

  #section-title([17 · Self-check], accent: palette.purple)
  #card(accent: palette.purple)[
    + #qa([$p = (0.6, 0.4)$ vs $(0.9, 0.1)$: which is queried?], [$(0.6, 0.4)$ under all three scores.])
    + #qa([An LF has $alpha = 0.5$. Its weight?], [$ln 1 = 0$: a coin flip carries no information.])
    + #qa([LF weights 1.39 (POS) vs 1.39 (NEG). $P("POS")$?], [$sigma(0) = 0.5$.])
    + #qa([Why `cross_val_predict` for noise detection?], [In-sample predictions agree with memorised wrong labels.])
    + #qa([What does AL do to the class balance of $L$?], [Skews it; keep an untouched random test set.])
  ]
],
)
