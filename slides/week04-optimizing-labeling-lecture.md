---
marp: true
theme: lecture-hall
paginate: true
---

<!-- _class: title-slide -->

# Optimizing the Labeling Process

## Week 4 · CS 203: Software Tools and Techniques for AI

**Prof. Nipun Batra**
*IIT Gandhinagar*


<!-- BEGIN thread-map -->

---

<!-- _class: thread-slide -->

# Where we are · Week 4 of 14

<div class="thread-map">
<div class="tm-parts"><span class="tm-part data" style="flex:5">Data</span><span class="tm-part models" style="flex:3">Models</span><span class="tm-part eng" style="flex:6">Engineering</span></div>
<ol class="tm-track">
<li class="done data"><b>1</b><span>Collect</span></li>
<li class="done data"><b>2</b><span>Validate</span></li>
<li class="done data"><b>3</b><span>Label</span></li>
<li class="now data"><b>4</b><span>Label smarter</span></li>
<li class="next data"><b>5</b><span>Augment</span></li>
<li class="next models"><b>6</b><span>LLM APIs</span></li>
<li class="next models"><b>7</b><span>Evaluate</span></li>
<li class="next models"><b>8</b><span>Tune & track</span></li>
<li class="next eng"><b>9</b><span>Git & tests</span></li>
<li class="next eng"><b>10</b><span>Reproduce</span></li>
<li class="next eng"><b>11</b><span>Drift</span></li>
<li class="next eng"><b>12</b><span>Profile & shrink</span></li>
<li class="next eng"><b>13</b><span>Agents</span></li>
<li class="next eng"><b>14</b><span>Wrap-up</span></li>
</ol>
</div>

<div class="tm-cards">
<div class="tm-card q"><small>Today's question</small><p>Can we get labels for a fraction of the cost?</p></div>
<div class="tm-card gain"><small>What our project gains today</small><p>Many more labels via active learning, weak supervision and LLMs</p></div>
<div class="tm-card next"><small>Next</small><p>Week 5 · Augment: Can we get more training data for free?</p></div>
</div>

<!-- END thread-map -->

---

<!-- _class: lead -->

# Part 1: The Labeling Cost Problem

*Why we need smarter approaches*

---

# Previously on CS 203...

| Week | What We Did | Outcome |
|------|-------------|---------|
| **Week 1** | Collected movie data from APIs | Raw dataset |
| **Week 2** | Validated and cleaned the data | Clean dataset |
| **Week 3** | Labeled data with quality control | 1,000 labeled movies |

**The Problem**: We need 100,000 labeled movies!

| Metric | Calculation | Total |
|--------|-------------|-------|
| Cost | 99,000 × ₹25/movie | **₹24.75 lakhs** |
| Time | 99,000 × 5 min | **8,333 hours** |

**Can we do better?**

---

# The Labeling Bottleneck

**Traditional Approach**: Label everything, then train

Unlabeled Data (100K) → **Label ALL** → Labeled Data → Train Model

| | Cost | Time |
|--|------|------|
| Labeling 100K examples | ₹25 lakhs | 8,333 hours |
| Training model | Minimal | Hours |

**The bottleneck is labeling, not training!**

What if we could label *smarter* instead of labeling *everything*?

---

# Four Strategies to Reduce Labeling Cost

| Strategy | How It Works | Savings |
|----------|--------------|---------|
| **Active Learning** | Model picks hardest examples for humans | 2-10x fewer labels |
| **Weak Supervision** | Write labeling functions (code) instead of manual labels | 10-100x faster |
| **LLM Labeling** | Use LLMs as cheap annotators | 100x+ cost reduction |
| **Noisy Label Handling** | Detect and fix label errors | +10-20% accuracy |

**Today**: All four techniques + how to combine them!

---

<!-- _class: lead -->

# Part 2: Active Learning

*Label smarter, not harder*

---

<!-- _class: tight -->

# What is Active Learning?

**Core Idea**: Let the model choose which examples to label.

![w:480](images/week04/passive_vs_active_learning.jpg)

| Passive Learning | Active Learning |
|------------------|-----------------|
| Random sampling | Model picks "hard" examples |
| Wastes labels on easy examples | Focuses on informative examples |

**Why it works**: Not all examples are equally informative!

---

# The Teaching Analogy

**Imagine you're learning to drive:**

| | Passive Learning | Active Learning |
|--|------------------|-----------------|
| **Approach** | Instructor randomly picks roads | You tell instructor what you struggle with |
| **Highways** | 50 trips (easy, repetitive) | 10 trips (got it!) |
| **Parking lots** | 3 trips (never practiced!) | 20 trips (need practice) |
| **Rain driving** | 2 trips (rare but important!) | 15 trips (challenging!) |
| **Result** | Wasted time on easy stuff | Focused on weak areas |

**Active learning focuses effort where it helps most!**

---

# Active Learning: The Intuition

**Easy Examples** (Model is confident → Don't label)
- *"I loved this movie! Best film ever!"* → Model: **99% POSITIVE**
- *"Terrible waste of time."* → Model: **98% NEGATIVE**

**Hard Examples** (Model is uncertain → **LABEL THESE!**)
- *"The movie was... interesting."* → Model: **48% POS, 52% NEG**
- *"It was okay, I guess."* → Model: **51% POS, 49% NEG**

| Example Type | Model Confidence | Action |
|--------------|------------------|--------|
| Easy | > 90% | Skip (already knows) |
| Hard | ~50% | **Label** (most informative) |

**Hard examples teach the model the most!**

---

# Movie Review Example: Why Uncertainty Matters

```python
# Our movie review classifier after training on 100 examples

reviews = [
    "Best movie ever! 10/10!",           # Model: 99% POS - Already knows this
    "Terrible waste of time.",            # Model: 98% NEG - Already knows this
    "It was okay, I guess.",              # Model: 52% POS - UNCERTAIN!
    "Interesting but flawed.",            # Model: 55% NEG - UNCERTAIN!
    "Not bad, not great.",                # Model: 49% POS - VERY UNCERTAIN!
]

# Which should we label next?
# The uncertain ones! They define the decision boundary.
```

**The model already "knows" extreme reviews. Label the ambiguous ones!**

---

# The Decision Boundary Intuition

**Example**: Classifying handwritten digits 3 vs 5

![w:550](images/week04/decision_boundary_3vs5.jpg)

- Far from boundary → Easy to classify (don't need labels)
- Near boundary → **Ambiguous** (model confused) → **Label these!**

**Active learning focuses on the decision boundary!**

---

# The Active Learning Loop

![w:700](images/week04/active_learning_loop.jpg)

**Repeat until budget exhausted or accuracy target reached**

---

<!-- _class: tight -->

# Query Strategies: How to Pick Examples

**Model predicts class probabilities** → Use them to find informative examples

| Example | P(Pos) | P(Neu) | P(Neg) | Which to label? |
|---------|--------|--------|--------|-----------------|
| "Amazing film!" | 0.95 | 0.03 | 0.02 | ✗ Confident |
| "Terrible movie" | 0.02 | 0.03 | 0.95 | ✗ Confident |
| "It was okay" | 0.35 | 0.40 | 0.25 | ✓ Uncertain (lowest max) |
| "Interesting..." | 0.45 | 0.10 | 0.45 | ✓ Uncertain (top-2 tied) |
| "Not bad" | 0.48 | 0.04 | 0.48 | ✓ Uncertain (top-2 tied) |

**Three ways to measure "uncertainty":**

| Strategy | Formula | Picks Example With... |
|----------|---------|----------------------|
| **Uncertainty** | 1 - max(P) | Lowest max probability |
| **Margin** | P₁ - P₂ | Smallest gap between top 2 |
| **Entropy** | -Σ P·log₂(P) | Most spread distribution |

---

# Visualizing Uncertainty: Binary Case

![w:750](images/week04/uncertainty_binary.png)

**Both peak at P(+) = 0.5** — maximum uncertainty when model is 50-50!

---

<!-- _class: tight -->

# Query Strategies: 3-Class Comparison

| Example | Probs [A, B, C] | 1-max(P) | P₁-P₂ | Entropy (bits) | Picked by |
|---------|-----------------|----------|-------|---------|-----------|
| Ex 1 | [0.80, 0.10, 0.10] | 0.20 | 0.70 | 0.92 | — |
| Ex 2 | [0.50, 0.49, 0.01] | 0.50 | **0.01** | 1.07 | **Margin** |
| Ex 3 | [0.40, 0.38, 0.22] | **0.60** | 0.02 | 1.54 | **Uncertainty** |
| Ex 4 | [0.42, 0.29, 0.29] | 0.58 | 0.13 | **1.56** | **Entropy** |

Entropy uses log₂ (max for 3 classes = log₂3 ≈ 1.58). The three strategies can pick **different** examples.

| Strategy | What it finds | Best for |
|----------|---------------|----------|
| **Uncertainty** (1-max) | Least confident overall | General exploration |
| **Margin** (P₁-P₂) | Near decision boundary | Binary-like decisions |
| **Entropy** | Maximum confusion | Multi-class spread |

---

# Active Learning: The Algorithm

```
INPUTS:
  - Small labeled set: L = {(x₁,y₁), ..., (x₁₀,y₁₀)}
  - Large unlabeled pool: U = {x₁, x₂, ..., x₁₀₀₀₀}
  - Query budget: B = 100

ALGORITHM:
  1. Train model M on L
  2. For i = 1 to B:
       a. For each x in U: compute uncertainty(x)
       b. Select x* = argmax uncertainty(x)
       c. Get human label y* for x*
       d. L = L ∪ {(x*, y*)}
       e. U = U \ {x*}
       f. Retrain M on L
  3. Return M
```

---

<!-- _class: tight -->

# Active Learning: Python Pseudocode

```python
# Initialize
model = RandomForestClassifier()
model.fit(X_labeled, y_labeled)
pool = X_unlabeled.copy()

# Active learning loop
for i in range(budget):
    # 1. Get model's uncertainty on pool
    probs = model.predict_proba(pool)
    uncertainty = 1 - probs.max(axis=1)

    # 2. Select most uncertain example
    query_idx = uncertainty.argmax()

    # 3. Get human label (simulated or real)
    y_new = get_human_label(pool[query_idx])

    # 4. Add to training set & retrain
    X_labeled = np.vstack([X_labeled, pool[query_idx]])
    y_labeled = np.append(y_labeled, y_new)
    pool = np.delete(pool, query_idx, axis=0)
    model.fit(X_labeled, y_labeled)
```

---

# How many labels would we save?

![w:965](../figures/lecture-hall/learning-curves.svg)

**Illustrative learning curves** · Compare the same test set at two budgets.

- At 90% accuracy, active learning uses 200 labels instead of 400. That saves **50%**.
- At 200 labels, the scores are 90% and 75%. The gap is **15 percentage points**.

---

# Batch Active Learning: The Problem

**Problem**: Querying one at a time is slow. Let's query a batch!

![w:1000](images/week04/batch_similar_problem.png)

All 5 are uncertain "3 vs 5" — labeling all gives ~same info as labeling 1!

---

# Batch Active Learning: The Solution

**Solution**: Select *diverse* uncertain examples

![w:1000](images/week04/batch_diverse_solution.png)

Each example covers a **different confusion** — each label teaches something new!

---

# Diversity in Batch Selection

![w:750](images/week04/diversity_clustering.png)

📖 **Further Reading**: BALD (Houlsby et al., 2011), BatchBALD (Kirsch et al., 2019)

---

# Practical Issue 1: Cold Start Problem

**Problem**: Initial model is bad → uncertainty estimates are meaningless!

| Round | Model Quality | Uncertainty Estimates |
|-------|---------------|----------------------|
| Round 1 | Random guessing | **Unreliable** |
| Round 5 | Slightly better | Still noisy |
| Round 20 | Decent model | **Now useful!** |

**Solutions**:
- Start with random/stratified sample (10-50 examples)
- Use diversity sampling for first few rounds
- Switch to uncertainty after model stabilizes

---

# Practical Issue 2: When to Stop?

**Problem**: How do you know when you have enough labels?

| Stopping Criterion | How It Works |
|-------------------|--------------|
| **Budget exhausted** | Fixed ₹ or time limit |
| **Accuracy plateau** | No improvement for N rounds |
| **Uncertainty threshold** | All remaining examples have confidence > 95% |

**Practical tip**: Plot learning curve live!
- If accuracy plateaus → stop (more labels won't help)
- If still rising steeply → continue

---

# Practical Issue 3: Class Imbalance

**Problem**: Uncertainty sampling may ignore rare classes!

| Class | Frequency | Model Behavior |
|-------|-----------|----------------|
| "Positive" | 90% | High confidence (lots of examples) |
| "Negative" | 10% | **Always uncertain** (few examples) |

**What happens**: Model never learns rare class well

**Solutions**:
- Stratified sampling (ensure all classes represented)
- Class-balanced uncertainty (normalize by class frequency)
- Hybrid: uncertainty + random sampling from rare classes

---

# Practical Issue 4: Batch vs Sequential

| Mode | Pros | Cons |
|------|------|------|
| **Sequential** | Most efficient per label | Slow (retrain after each) |
| **Batch** | Faster (parallel labeling) | Less efficient per label |

**Practical choice**: Almost always use batch!

- Batch size 10-50 is typical
- Retrain every batch (not every label)
- Use diversity to avoid redundant batches

---

<!-- _class: tight -->

# Query By Committee (QBC)

**Idea**: Train multiple models, query where they *disagree*

| Model | Prediction for "It was okay" |
|-------|------------------------------|
| Model 1 (SVM) | POSITIVE |
| Model 2 (RF) | NEGATIVE |
| Model 3 (NB) | POSITIVE |
| Model 4 (LR) | NEGATIVE |

**Vote Entropy**: 2 POS, 2 NEG → High disagreement → **Label this!**

| Measure | Formula | Interpretation |
|---------|---------|----------------|
| **Vote Entropy** | -Σ (votes/n) log(votes/n) | High = disagreement |
| **KL Divergence** | Avg divergence from consensus | High = disagreement |

**When to use**: When you can train multiple diverse models cheaply

---

# Active Learning for Regression

**Problem**: No class probabilities! How to measure uncertainty?

| Strategy | Formula | Intuition |
|----------|---------|-----------|
| **Predicted Variance** | σ²(x) from ensemble | Models disagree on value |
| **QBC Std Dev** | std([f₁(x), f₂(x), ...]) | Committee predictions vary |
| **Gaussian Process** | Posterior variance | Epistemic uncertainty |

**Example**: Predicting house prices

| House | Model 1 | Model 2 | Model 3 | **Std Dev** |
|-------|---------|---------|---------|-------------|
| A | ₹50L | ₹52L | ₹51L | ₹1L (low) |
| B | ₹40L | ₹60L | ₹45L | **₹10L (high)** ✓ |

→ Query House B — models are uncertain about its price!

---

# Active Learning for Other Tasks

**Key Insight**: Adapt uncertainty measure to your output structure!

| Task | Output | Uncertainty Measure |
|------|--------|---------------------|
| **NER** | Token labels | Token-level entropy |
| **Object Detection** | Boxes + classes | Detection confidence |
| **Segmentation** | Pixel masks | Pixel/region entropy |
| **Translation** | Sequences | Sequence probability |

---

# AL for NER: Token-Level Uncertainty

![w:800](images/week04/al_ner_example.jpg)

**Aggregate strategies**: Query sentence if *any* token is uncertain, or by *average* uncertainty.

---

# AL for Object Detection

![w:800](images/week04/al_object_detection.jpg)

**Query images where**: detector unsure if object exists, confused about class, or uncertain about box location.

---

# AL for Semantic Segmentation

![w:800](images/week04/al_segmentation.jpg)

**Query pixels/regions at boundaries** — clear sky and buildings don't need more labels!

---

# Bayesian Active Learning

**Idea**: Use model uncertainty from Bayesian inference

| Approach | How It Works |
|----------|--------------|
| **MC Dropout** | Run model multiple times with dropout, measure variance |
| **Deep Ensembles** | Train multiple neural nets, measure disagreement |
| **BALD** | Maximize mutual information between predictions and model parameters |

**BALD (Bayesian Active Learning by Disagreement)**:
- Select examples that would most reduce model uncertainty
- Considers both *what* the model is uncertain about and *why*

**Libraries**: `baal` (Bayesian Active Learning), `uncertainty-toolbox`

---

# Active Learning Tools

| Tool | Description | Best For |
|------|-------------|----------|
| **modAL** | Python library, sklearn-compatible | Research, prototyping |
| **Label Studio ML** | ML backend for Label Studio | Production annotation |
| **Prodigy** | Commercial, built-in active learning | NLP tasks |
| **BaaL** | Bayesian active learning | Deep learning |

```bash
# Install modAL
pip install modAL-python

# Install Label Studio with ML backend
pip install label-studio
pip install label-studio-ml
```

---

<!-- _class: lead -->

# Part 3: Weak Supervision

*Label with code, not clicks*

---

# Weak Supervision: The Big Picture

![w:800](images/week04/weak_supervision_pipeline.jpg)

Write **labeling functions** (heuristics) → Snorkel combines noisy votes → probabilistic labels

---

# What is Weak Supervision?

**Core Idea**: Write labeling functions (code) instead of labeling examples.

```python
# Traditional: Label 10,000 examples by hand

# Weak Supervision: Write 10 labeling functions
def lf_contains_love(text):
    return "POSITIVE" if "love" in text.lower() else None

def lf_contains_terrible(text):
    return "NEGATIVE" if "terrible" in text.lower() else None

def lf_exclamation_count(text):
    if text.count("!") > 3:
        return "POSITIVE"
    return None
```

**Trade-off**: Labels are noisier, but you get many more of them!

---

# The Expert Knowledge Intuition

**You're a movie critic. How do you know a review is positive?**

| Signal | Rule | Label |
|--------|------|-------|
| Keywords | "amazing", "loved", "masterpiece" | → Positive |
| Keywords | "boring", "waste", "terrible" | → Negative |
| Rating | Mentions score > 8/10 | → Positive |
| Punctuation | Multiple !!! | → Probably positive |
| Awards | Mentions "Oscar" | → Probably positive |
| Length | Very short review | → Often negative |

**Weak supervision = encoding your expert intuition as code!**

---

<!-- _class: tight -->

# Labeling Functions: Netflix Example

```python
# A labeling function is just a Python function: vote or abstain
POSITIVE, NEGATIVE, ABSTAIN = 1, 0, -1

def lf_high_rating(movie):
    """Movies rated > 8 on IMDb are usually good."""
    if movie.imdb_rating and movie.imdb_rating > 8.0:
        return POSITIVE
    return ABSTAIN

def lf_oscar_winner(movie):
    """Oscar winners are good movies."""
    if "Won" in str(movie.awards) and "Oscar" in str(movie.awards):
        return POSITIVE
    return ABSTAIN

def lf_low_box_office(movie):
    """Very low box office often means a bad movie."""
    if movie.box_office and movie.box_office < 1_000_000:
        return NEGATIVE
    return ABSTAIN
```

Libraries such as Snorkel add a `@labeling_function` decorator, but the idea is the same.

---

# Labeling Functions: Characteristics

![w:700](images/week04/lf_characteristics.jpg)

**Key tradeoff**: Each LF may be weak alone, but combining many gives coverage + accuracy!

---

<!-- _class: tight -->

# Labeling Functions: Types

**1. Keyword/Pattern-based**
```python
def lf_keyword_positive(text):
    keywords = ["amazing", "excellent", "loved", "great"]
    return "POS" if any(k in text.lower() for k in keywords) else None
```

**2. Heuristic-based**
```python
def lf_short_reviews_negative(text):
    # Short reviews tend to be complaints
    return "NEG" if len(text.split()) < 10 else None
```

**3. External Knowledge**
```python
def lf_known_good_movie(text, movie_title):
    top_movies = load_imdb_top_250()
    return "POS" if movie_title in top_movies else None
```

---

# Labeling Function Conflicts

**Problem**: LFs often disagree!

```python
text = "I love how terrible this movie is!"

lf_contains_love(text)     # Returns: "POSITIVE"
lf_contains_terrible(text) # Returns: "NEGATIVE"

# Which one is right?
```

**Solution**: Use a **Label Model** to combine LF outputs.

---

# Snorkel: The Weak Supervision Framework

```python
from snorkel.labeling import labeling_function

ABSTAIN, NEGATIVE, POSITIVE = -1, 0, 1

@labeling_function()
def lf_contains_good(x):
    return POSITIVE if "good" in x.text.lower() else ABSTAIN

@labeling_function()
def lf_contains_bad(x):
    return NEGATIVE if "bad" in x.text.lower() else ABSTAIN

@labeling_function()
def lf_high_rating(x):
    return POSITIVE if x.rating > 8 else ABSTAIN
```

📁 **Demo**: `lecture-demos/week04/snorkel_weak_supervision.py`

---

# Worked Example: Our 5 Movie Reviews

**Task**: Label these 5 reviews as POS/NEG (we don't know true labels!)

| # | Review | Rating |
|---|--------|--------|
| 1 | "A **good** movie with great acting" | 8.0 |
| 2 | "**Good** visuals but boring plot" | 5.0 |
| 3 | "Absolutely **terrible**, waste of time" | 2.0 |
| 4 | "Decent film, worth watching" | 7.5 |
| 5 | "**Good** fun but poorly made" | 4.0 |

**2 Labeling Functions:**
- **LF₁**: "good" in text → vote POS (else abstain)
- **LF₂**: rating > 7 → vote POS; rating < 4 → vote NEG (else abstain)

---

# Step 1: Apply LFs → Label Matrix

| # | Review | LF₁ (keyword) | LF₂ (rating) |
|---|--------|---------------|--------------|
| 1 | "good movie" (8.0) | POS | POS |
| 2 | "good but boring" (5.0) | POS | — |
| 3 | "terrible" (2.0) | — | NEG |
| 4 | "decent film" (7.5) | — | POS |
| 5 | "good but poor" (4.0) | POS | — |

**Coverage**: LF₁ fires on 3/5 = **60%**, LF₂ fires on 3/5 = **60%**

---

# Step 2: Find Overlaps & Conflicts

**Overlap** = both LFs vote on same review

| # | LF₁ | LF₂ | Both vote? | Agree? |
|---|-----|-----|------------|--------|
| 1 | POS | POS | ✅ Yes | ✅ Yes |
| 2 | POS | — | No | — |
| 3 | — | NEG | No | — |
| 4 | — | POS | No | — |
| 5 | POS | — | No | — |

**Only 1 overlap** — not enough to estimate accuracy! Let's scale up...

---

# Step 3a: What is α (Accuracy)?

**α = probability that a labeling function is correct when it votes**

| LF | α (accuracy) | Meaning |
|----|--------------|---------|
| LF₁ | α₁ = 0.80 | When LF₁ votes, it's correct 80% of the time |
| LF₂ | α₂ = 0.90 | When LF₂ votes, it's correct 90% of the time |

**Problem**: We don't know the true labels, so we can't directly compute α!

**Snorkel's trick**: Estimate α from **agreement patterns** between LFs.

---

# Step 3b: Scaling to 1000 Reviews

**Same LFs applied to 1000 reviews:**

| Statistic | Value |
|-----------|-------|
| LF₁ fires on | 300 reviews (30%) |
| LF₂ fires on | 250 reviews (25%) |
| **Both fire on** | **100 reviews** (overlaps) |
| Both agree | 74 reviews |
| Both disagree | 26 reviews |

**Observed agreement rate** = 74/100 = **74%**

---

# Step 3c: The Agreement Equation

**Key insight**: When do LF₁ and LF₂ agree on a review?

1. **Both correct**: LF₁ right AND LF₂ right → probability = α₁ × α₂
2. **Both wrong**: LF₁ wrong AND LF₂ wrong → probability = (1-α₁) × (1-α₂)

$$P(\text{agree}) = \alpha_1 \alpha_2 + (1-\alpha_1)(1-\alpha_2)$$

**We observed 74% agreement**, so:

$$0.74 = \alpha_1 \alpha_2 + (1-\alpha_1)(1-\alpha_2)$$

One equation, two unknowns (α₁, α₂). Need a 3rd LF!

---

# Step 3d: Solving with 3 LFs

**Add LF₃**: "great"/"loved" → POS; "boring"/"waste" → NEG (a new signal). Now we have 3 pairwise agreements:

| Pair | Agreement | Equation |
|------|-----------|----------|
| LF₁, LF₂ | 74% | α₁α₂ + (1-α₁)(1-α₂) = 0.74 |
| LF₁, LF₃ | 71% | α₁α₃ + (1-α₁)(1-α₃) = 0.71 |
| LF₂, LF₃ | 78% | α₂α₃ + (1-α₂)(1-α₃) = 0.78 |

**3 equations, 3 unknowns** → Can solve! (Answer: α₁ = 0.80, α₂ = 0.90, α₃ = 0.85; check: 0.8·0.9 + 0.2·0.1 = 0.74 ✓)

---

# Generalizing: N Labeling Functions, K Examples

**With N labeling functions:**

| N (# LFs) | Pairwise Equations | Unknowns (α's) | Status |
|-----------|-------------------|----------------|--------|
| 2 | 1 | 2 | ❌ Underdetermined (can't solve) |
| 3 | 3 | 3 | ✓ Exactly determined |
| 4 | 6 | 4 | ✓ Overdetermined |
| 5 | 10 | 5 | ✓ Overdetermined |
| N | N(N-1)/2 | N | ✓ if N ≥ 3 |

**Key insight**: We need **at least 3 LFs** to solve for accuracies!

---

# What Does "Overdetermined" Mean?

| Term | Equations vs Unknowns | Example | Reliability |
|------|----------------------|---------|-------------|
| **Underdetermined** | Fewer equations | 1 eq, 2 unknowns | ❌ Infinite solutions |
| **Exactly determined** | Equal | 3 eq, 3 unknowns | ⚠️ One solution (fragile) |
| **Overdetermined** | More equations | 6 eq, 4 unknowns | ✅ Most reliable! |

**Why is overdetermined better?**

- Real data has **noise** (agreement rates aren't perfectly measured)
- With exactly 3 equations: noise in any equation → wrong solution
- With 6+ equations: find **best fit** that satisfies all (least squares)
- Extra equations **cross-check** each other → robust to noise

**Analogy**: Asking 3 witnesses vs 10 witnesses — more witnesses = more reliable!

---

# Effect of Dataset Size (K Examples)

| K (# examples) | Agreement Estimate Quality | Solution Reliability |
|----------------|---------------------------|---------------------|
| 100 | Noisy (±5-10%) | ⚠️ Rough estimates |
| 1,000 | Reasonable (±1-3%) | ✓ Good estimates |
| 10,000+ | Very accurate (±0.5%) | ✅ Highly reliable |

**Both matter for reliability:**
- **More LFs (N)** → overdetermined system → robust to equation noise
- **More examples (K)** → accurate agreement rates → less noise to begin with

---

<!-- _class: compact -->

# Step 3e: Solving with Gradient Descent (PyTorch)

```python
import torch
# Observed agreement rates
obs = torch.tensor([0.74, 0.71, 0.78])  # LF pairs: (1,2), (1,3), (2,3)

# Initialize α's as learnable parameters
α = torch.tensor([0.7, 0.7, 0.7], requires_grad=True)

for i in range(200):
    # Predicted agreement: αᵢαⱼ + (1-αᵢ)(1-αⱼ)
    pred = torch.stack([   # stack (not torch.tensor) keeps the gradient graph
        α[0]*α[1] + (1-α[0])*(1-α[1]),  # LF1, LF2
        α[0]*α[2] + (1-α[0])*(1-α[2]),  # LF1, LF3
        α[1]*α[2] + (1-α[1])*(1-α[2])   # LF2, LF3
    ])
    loss = ((pred - obs)**2).sum()
    loss.backward()
    with torch.no_grad():
        α -= 0.5 * α.grad; α.grad.zero_()
        α.clamp_(0.5, 1.0)  # keep in valid range
```
```
Iter 10:  α=[0.811, 0.909, 0.861], loss=0.0008
Iter 200: α=[0.800, 0.900, 0.850], loss=0.0000 ✓
```

📁 **Notebook**: `lecture-demos/week04/solve_lf_accuracy_torch.ipynb`

---

# Step 4: Convert Accuracy → Voting Weight

**Weight formula** (log-odds of accuracy):

$$w = \log\frac{\alpha}{1-\alpha}$$

| LF | Accuracy (α) | Calculation | Weight (w) |
|----|--------------|-------------|------------|
| LF₁ | 0.80 | log(0.8/0.2) = log(4) | **1.39** |
| LF₂ | 0.90 | log(0.9/0.1) = log(9) | **2.20** |

**Intuition**: Higher accuracy → higher weight → more influence in vote

---

# Step 5: Compute Final Probabilities

Using learned weights: **w₁ = 1.39** (α₁=0.80), **w₂ = 2.20** (α₂=0.90)

**Formula**: $P(\text{POS}) = \sigma(S_{\text{POS}} - S_{\text{NEG}}) = \frac{e^{S_{\text{POS}}}}{e^{S_{\text{POS}}} + e^{S_{\text{NEG}}}}$, where $S = \sum w_i$ over LFs voting that class

| # | Review Text | LF₁ Vote | LF₂ Vote | Score POS | Score NEG |
|---|-------------|----------|----------|-----------|-----------|
| 1 | "good movie" (8.0) | ✓ POS | ✓ POS | 1.39+2.20=**3.59** | 0 |
| 2 | "good but boring" (5.0) | ✓ POS | — | **1.39** | 0 |
| 3 | "terrible" (2.0) | — | ✓ NEG | 0 | **2.20** |
| 4 | "decent film" (7.5) | — | ✓ POS | **2.20** | 0 |

---

# Step 5: Full Calculation Table

| # | Score POS | Score NEG | e^(POS) | e^(NEG) | Sum | **P(POS)** |
|---|-----------|-----------|---------|---------|-----|------------|
| 1 | 3.59 | 0 | 36.2 | 1.0 | 37.2 | **97.3%** |
| 2 | 1.39 | 0 | 4.0 | 1.0 | 5.0 | **80.0%** |
| 3 | 0 | 2.20 | 1.0 | 9.0 | 10.0 | **10.0%** |
| 4 | 2.20 | 0 | 9.0 | 1.0 | 10.0 | **90.0%** |

<br>

**Interpretation:**
- Review 1: Both LFs agree → very confident (97%)
- Review 2: Only weaker LF₁ votes → moderately confident (80%)
- Review 3: Strong LF₂ says NEG → confident negative (10% POS)
- Review 4: Only strong LF₂ votes → confident (90%)

---

# Step 5: Conflicting Votes Example

What if LFs **disagree**? The more accurate LF wins!

| # | Review | LF₁ (w=1.39) | LF₂ (w=2.20) | Score POS | Score NEG | **P(POS)** |
|---|--------|--------------|--------------|-----------|-----------|------------|
| 5 | "good acting, bad plot" (3.0) | ✓ POS | ✓ NEG | 1.39 | 2.20 | **31%** |
| 6 | "poor quality, great story" (8.5) | — (no "good") | ✓ POS | 2.20 | 0 | **90%** |

**Calculation for Review 5:**
$$P(\text{POS}) = \frac{e^{1.39}}{e^{1.39} + e^{2.20}} = \frac{4.0}{4.0 + 9.0} = \frac{4.0}{13.0} = 31\%$$

→ LF₂ has higher accuracy (α₂=0.90 > α₁=0.80), so its vote dominates! (Review 6: LF₁ only ever votes POS, so it abstains; no conflict.)

---

<!-- _class: tight -->

# Worked Example: Step 5 — Train Final Model

```python
p = label_model.predict_proba(L_train)[:, 1]   # P(POS), e.g. [0.97, 0.80, 0.10, ...]

# Soft labels: each review appears twice, as POS (weight p) and NEG (weight 1-p)
n = len(X)
X2 = np.vstack([X, X]); y2 = np.r_[np.ones(n), np.zeros(n)]
model = LogisticRegression().fit(X2, y2, sample_weight=np.r_[p, 1 - p])
```
(Simpler but lossy: hard labels `(p > 0.5).astype(int)` throw away the confidence.)

**Full pipeline summary:**
1. Write 10-20 labeling functions (heuristics)
2. Apply LFs → get noisy vote matrix
3. Train Label Model → learn LF reliabilities
4. Get probabilistic labels → train your real model

📁 **Complete code**: `lecture-demos/week04/snorkel_weak_supervision.py`

---

# When to Use Weak Supervision

**Good candidates:**
- Patterns can be encoded as rules
- You have domain knowledge
- Labels have clear heuristics
- Data is too large for manual labeling

**Bad candidates:**
- Task requires human judgment (e.g., humor detection)
- No clear patterns or heuristics
- Very small dataset (just label it manually)
- High precision required (weak labels are noisy)

---

<!-- _class: lead -->

# Part 4: LLM-Based Labeling

*AI labeling your data*

---

# The LLM Labeling Revolution

**2022-2024**: Large Language Models became viable annotators.

```python
# Before: Hire annotators
cost_per_label = 0.30  # USD
human_labels = 10000
total_cost = 3000  # USD

# Now: Use a small LLM (Flash-Lite class)
cost_per_label = 0.0001  # USD (short review, Nov 2026)
llm_labels = 10000
total_cost = 1  # USD

# ~3000x cheaper (but is it as good?)
```

**But**: Are LLM labels as good as human labels?

---

# Why LLMs Can Label Data

![w:800](images/week04/why_llms_can_label.jpg)

**LLMs = Crowdsourced human knowledge, distilled into a model**

---

# LLM Labeling: ChatGPT Interface

![w:700](images/week04/llm_chatgpt_labeling.jpg)

**It's this simple!** Just ask the LLM to classify text. But how do we scale this to 10,000 reviews?

---

# LLM Labeling: System vs User Messages

| Role | Purpose | Example |
|------|---------|---------|
| **System** | Define the task, persona, output format | "You are a movie critic. Classify as POSITIVE/NEGATIVE/NEUTRAL" |
| **User** | The actual text to classify | "Review: 'Mind-blowing visuals!'" |

```python
messages = [
    {"role": "system", "content": "Classify movie reviews as POSITIVE/NEGATIVE/NEUTRAL"},
    {"role": "user", "content": "Review: 'Mind-blowing visuals! Nolan does it again!'"}
]
# Response: "POSITIVE"
```

---

# LLM Labeling: API for Scale

```python
from google import genai
client = genai.Client()           # reads GEMINI_API_KEY from env
MODEL = "gemini-flash-latest"

def label_review(review):
    response = client.models.generate_content(
        model=MODEL,
        contents=f"Review: {review}",
        config={"system_instruction":
                "Classify as POSITIVE/NEGATIVE/NEUTRAL. Reply with only the label."},
    )
    return response.text.strip()

# Label 1000 reviews
labels = [label_review(r) for r in reviews]
```

📁 **Demo**: `lecture-demos/week04/llm_labeling.py`

---

# Better Prompts = Better Labels

| Technique | Example | Benefit |
|-----------|---------|---------|
| **Clear labels** | "POSITIVE/NEGATIVE/NEUTRAL" | No ambiguity |
| **Definitions** | "POSITIVE: Reviewer enjoyed the movie" | Consistent criteria |
| **Few-shot** | Give 2-3 examples first | Much higher accuracy |
| **JSON output** | "Respond in JSON: {label, confidence}" | Easy parsing |

```python
prompt = """Examples:
"Loved it!" → POSITIVE
"Terrible" → NEGATIVE

Now classify: "The movie was okay I guess"
Label:"""
```

**Few-shot examples can improve accuracy by 10-20%!**

---

# LLM Labeling Quality Control

![w:1100](../figures/lecture-hall/label-check.svg)

Start with 50–100 examples sampled across classes. Which errors recur?

- Compare human and model labels for each class. Check the disagreements by hand.
- If you route by confidence, measure accuracy in each confidence range on held-out data.
- Send uncertain cases to a person and audit a sample of the accepted labels.

---

<!-- _class: tight -->

# When LLMs Struggle

**1. Subjective Tasks**
```
"This movie is so bad it's good"
LLM: NEGATIVE (wrong - it's ironic praise!)
```

**2. Domain-Specific Knowledge**
```
"The mise-en-scene was pedestrian but the diegetic sound..."
LLM: ? (needs film theory knowledge)
```

**3. Nuanced Categories**
```
5-point scale: Very Negative, Negative, Neutral, Positive, Very Positive
LLM accuracy drops significantly with more categories
```

**4. Ambiguous Guidelines**
```
What exactly counts as "slightly negative"?
```

---

<!-- _class: tight -->

# Hybrid Approach: LLM + Human

```python
def hybrid_labeling(texts, confidence_threshold=0.8):
    llm_labels = []
    human_queue = []

    for i, text in enumerate(texts):
        label, confidence = label_with_confidence(text)

        if confidence >= confidence_threshold:
            llm_labels.append((i, label, "llm"))
        else:
            human_queue.append(i)

    print(f"LLM labeled: {len(llm_labels)}")
    print(f"Need human: {len(human_queue)}")

    # Send human_queue to annotation platform
    return llm_labels, human_queue
```

**Use LLMs for easy examples, humans for hard ones!**

---

# LLM Labeling: Cost Comparison

| Method | Cost/1000 labels | INR/1000 | Quality | Speed |
|--------|------------------|----------|---------|-------|
| Expert humans | $300-500 | ₹25,000-42,000 | Highest | Slow |
| Crowdsourcing | $50-100 | ₹4,200-8,400 | Medium | Medium |
| Large frontier LLM | ~$0.30-2 | ~₹25-170 | Good | Fast |
| Small LLM (Gemini Flash-Lite class) | ~$0.01-0.10 | ~₹1-10 | Moderate-Good | Very Fast |
| Open source LLM | ~$0 | ~₹0 (compute) | Varies | Depends |

LLM rows: short reviews (~100 tokens), API prices as of Nov 2026; prices fall fast, so check the provider's pricing page.

**Sweet spot**: small LLM for first pass, humans for validation

---

<!-- _class: lead -->

# Part 5: Handling Noisy Labels

*Garbage in, garbage out?*

---

# Sources of Label Noise

| Source | Example | How common |
|--------|---------|------------|
| **Annotator error** | Tired annotator clicks wrong button | 5-15% |
| **Task ambiguity** | "The movie was okay" - POS or NEG? | 10-20% |
| **Weak supervision** | Heuristic "good" → POS catches "not good" | 15-30% |
| **Data entry errors** | Columns swapped, typos | 1-5% |

**Real-world datasets often have 5-20% label noise!**

---

# Detecting Label Errors with Cleanlab

**Idea**: Train model → find where model strongly disagrees with label

| Review | Given Label | Model says | Suspicious? |
|--------|-------------|------------|-------------|
| "Loved it!" | POS | 95% POS | ✅ No |
| "Not good at all" | **POS** | 92% NEG | ⚠️ **Yes!** |
| "Meh, it was fine" | NEG | 60% NEG | ✅ No |

```python
from cleanlab.filter import find_label_issues
from sklearn.model_selection import cross_val_predict
# Out-of-sample probabilities: each row is predicted by a model that never saw it
pred_probs = cross_val_predict(LogisticRegression(), X, y, cv=5, method="predict_proba")
mislabeled = find_label_issues(labels=y, pred_probs=pred_probs)  # boolean mask, one per row
```

📁 **Notebook**: `lecture-demos/week04/cleanlab_noisy_labels.ipynb`

---

# What to Do With Noisy Labels?

| Strategy | When to use | Code |
|----------|-------------|------|
| **Remove** | Few errors, enough data | `X_clean, y_clean = X[~mislabeled], y[~mislabeled]` |
| **Re-label** | Important examples | Send back to humans |
| **Label smoothing** | Many errors | `y = [0.9, 0.05, 0.05]` instead of `[1,0,0]` |

**Rule of thumb**:
- <5% noise → probably fine, ignore it
- 5-15% noise → use cleanlab to remove/fix
- \>15% noise → fix your labeling process!

---

<!-- _class: lead -->

# Part 6: Combining Approaches

*The best of all worlds*

---

# Decision Tree: Which Technique?

| Data Size | First Choice | Add if... |
|-----------|--------------|-----------|
| **<1,000** | Manual labeling | — |
| **1k-10k** | Active Learning | + Weak supervision if patterns exist |
| **>10k** | Weak Supervision or LLM | + Active Learning for hard cases |

**Quick decision guide:**

| Question | Yes → | No → |
|----------|-------|------|
| Can you write labeling heuristics? | Weak Supervision | LLM Labeling |
| Do you have budget for LLM API? | LLM Labeling | Weak Supervision |
| Is high precision critical? | Active Learning + humans | LLM or Weak Supervision |

---

# Cost-Benefit Analysis

| Approach | Setup Cost | Per-Label Cost | Quality |
|----------|------------|----------------|---------|
| Manual only | Low | $0.30 | High |
| + Active Learning | Medium | $0.30 (fewer) | High |
| + Weak Supervision | High | ~$0 | Medium |
| + LLM Labeling | Low | $0.002 | Medium-High |
| + Noise Cleaning | Medium | ~$0 | Improved |

**Typical savings**: 5-20x cost reduction with hybrid approach

---

<!-- _class: lead -->

# Part 7: Key Takeaways

---

# Key Takeaways

1. **Active Learning** - Let model pick what to label (2-10x savings)

2. **Weak Supervision** - Write labeling functions (10-100x savings)

3. **LLM Labeling** - Use LLMs as annotators (100x+ cheaper than humans)

4. **Noisy Labels** - Detect and handle with cleanlab

5. **Combine approaches** - Hybrid pipelines give best results

6. **Quality matters** - Validate with human spot-checks

7. **Tools exist** - modAL, Snorkel, cleanlab, OpenAI API

---

<!-- _class: lead -->

# Part 8: Lab Preview

*What you'll build today*

---

# This Week's Lab

| Part | What you build |
|:--|:--|
| **1. Active learning from scratch** | Uncertainty sampling vs random sampling; plot learning curves |
| **2. Weak supervision from scratch** | Labeling functions, majority vote + accuracy-weighted vote, LF quality |
| **3. LLM labeling (Gemini)** | Prompt for annotation, compare with ground truth, compute cost savings |

---

# Lab Setup Preview

```bash
# Install required packages
pip install cleanlab google-genai scikit-learn

# Verify installations
python -c "from google import genai; print('google-genai OK')"
python -c "import cleanlab; print('cleanlab OK')"
python -c "import sklearn; print('sklearn OK')"
```

**You'll implement a complete labeling optimization pipeline!**

---

# Next Week Preview

**Week 5: Data Augmentation**

- Why augmentation improves models
- Text augmentation techniques
- Image augmentation with Albumentations
- Audio and video augmentation
- When (not) to augment

**More data from existing data - without labeling!**

---

# Resources

**Libraries:**
- modAL: https://modal-python.readthedocs.io/
- Snorkel: https://snorkel.ai/
- cleanlab: https://cleanlab.ai/
- OpenAI API: https://platform.openai.com/

**Papers:**
- "Data Programming" (Snorkel paper)
- "Confident Learning" (cleanlab paper)

**Reading:**
- Snorkel tutorials: https://www.snorkel.org/use-cases/

---

<!-- _class: lead -->

# Questions?

---

<!-- _class: lead -->

# Thank You!

See you in the lab!
