#import "common.typ": *
#show: setup.with(week: 3, topic: "Data Labeling")

// Local override: keep each section title on the same page as its card.
#let _section-title = section-title
#let section-title(title, accent: palette.navy) = block(sticky: true, _section-title(title, accent: accent))
// Local helper: self-check question with a short answer hint.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(3, [Data Labeling & Annotation], subtitle: [Choose the annotation task, set up Label Studio, and measure whether your labels can be trusted.], part: "data")
#banner[A label is only as good as its guideline. Measure agreement between annotators, corrected for chance, before you label at scale.]

#v(3pt)
// ---------------------------------------------------------------- page 1
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · The mental model], accent: palette.teal)
  #card(accent: palette.teal)[
    Raw data is plentiful; *labelled* data is scarce and often costs more than collecting the data did. Humans disagree ("This movie was okay": positive, neutral or negative?), so the *guideline* defines the truth.
    #v(3pt)
    #align(center)[*define task + guideline* → *pilot* (50–100 items, 2–3 annotators) → *measure agreement* → *fix guideline* (repeat) → *production* (gold items, redundancy) → *adjudicate* → *export*]
  ]

  #section-title([2 · Pick the simplest task that solves the problem], accent: palette.blue)
  #card(accent: palette.blue, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Modality], [Tasks, roughly from cheap to expensive],
      [Text], [classification (binary → multi-class → multi-label) · sentiment (document → sentence → aspect) · NER spans · question answering · relation extraction],
      [Image], [classification · bounding boxes (detection) · keypoints (pose) · semantic segmentation · instance segmentation],
      [Audio], [clip label · sound-event timestamps · transcription · speaker diarisation],
      [Video], [clip label · action segments · object tracking across frames · dense captions],
    )
    #v(2pt)
    #table(columns: (auto, 1fr, 1fr, auto),
      [Domain], [Simple task], [Complex task], [×],
      [Text], [class ₹2/item], [relations ₹80/item], [40],
      [Image], [label ₹2/img], [instance seg. ₹400/img], [200],
      [Video], [label ₹8/clip], [dense captions ₹800/min], [100],
    )
    #tiny-note[Indicative prices. Boxes before masks; document labels before NER spans.]
  ]

  #section-title([3 · Throughput: budget the hours], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #table(columns: (1fr, auto, 1fr, auto),
      [Task], [per hour], [Task], [per hour],
      [text class.], [200–500], [boxes], [20–50 img],
      [sentiment], [150–300], [masks], [5–15 img],
      [NER], [50–150], [transcripts], [15–30 min],
      [image class.], [100–300], [video tracks], [5–10 min],
    )
  ]

  #section-title([4 · Where annotators disagree, by task], accent: palette.red)
  #card(accent: palette.red)[
    *NER*: span boundaries ("Dr. Smith" or "Smith"?), nested entities. *Detection*: tight vs loose boxes, occluded and tiny objects. *Segmentation*: semantic (one mask per class) vs instance (one per object). *Audio*: overlapping speakers. *Video*: keeping the same ID through occlusion. Write a rule for each in the guideline.
  ]
],
[
  #section-title([5 · Label Studio quick start], accent: palette.purple)
  #card(accent: palette.purple)[
```bash
pip install label-studio
label-studio start   # http://localhost:8080
```
    Create a project → paste a *labelling config* (XML) → import tasks (JSON/CSV) → annotate → *Export* (JSON, CSV, COCO, YOLO, …).
```xml
<!-- single-choice classification -->
<View>
  <Text name="text" value="$text"/>
  <Choices name="sentiment" toName="text"
           choice="single">
    <Choice value="Positive"/>
    <Choice value="Negative"/>
    <Choice value="Neutral"/>
  </Choices>
</View>
```
```xml
<!-- NER: highlight spans -->
<View>
  <Labels name="ner" toName="text">
    <Label value="PERSON"/>
    <Label value="ORG"/>
  </Labels>
  <Text name="text" value="$text"/>
</View>
```
```xml
<!-- object detection -->
<View>
  <Image name="img" value="$image"/>
  <RectangleLabels name="bbox" toName="img">
    <Label value="Car"/>
    <Label value="Person"/>
  </RectangleLabels>
</View>
```
    #tiny-note[Import a JSON list of tasks such as `[{"data": {"text": "..."}}]`; `$text` reads the `text` key and `toName` must match the `name` of the labelled object. Other tags: `PolygonLabels`, `BrushLabels`, `KeyPointLabels`, `TextArea` (transcripts), `Rating`.]
  ]

  #section-title([6 · Annotation formats], accent: palette.teal)
  #card(accent: palette.teal, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Format], [Encoding of one box],
      [Pascal VOC], [`[x_min, y_min, x_max, y_max]` in pixels],
      [COCO], [`[x_min, y_min, width, height]` in pixels],
      [YOLO], [`class cx cy w h`, all divided by image size (0–1)],
      [Label Studio], [`x, y, width, height` in *percent* (0–100)],
    )
    #tiny-note[NER spans are `(start_char, end_char, label)`. Segmentation is stored either as a binary mask per pixel or as a polygon (list of vertices), which is cheaper to draw.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 2
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([7 · Why percent agreement misleads], accent: palette.red)
  #card(accent: palette.red)[
    Two annotators who each say "Spam" 60% of the time *at random* still agree on $0.6^2 + 0.4^2 = 52%$ of items. Raw agreement must be compared with this chance level. *Cohen's kappa* does exactly that:
    #v(2pt)
    #align(center)[$kappa = (p_o - p_e) / (1 - p_e), quad p_e = sum_k p_A (k) dot p_B (k)$]
    #v(1pt)
    $p_o$ = observed agreement; $p_e$ = agreement expected by chance from each annotator's own label frequencies. $kappa = 1$: perfect; $0$: chance level; $< 0$: worse than chance (labels swapped?).
  ]

  #section-title([8 · Worked example: kappa by hand], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
```text
Email:  1  2  3  4  5  6  7  8  9  10
Ann A:  S  N  S  S  N  S  N  N  S  S
Ann B:  S  N  S  N  N  S  N  S  S  S
Agree:  ✓  ✓  ✓  ✗  ✓  ✓  ✓  ✗  ✓  ✓
```
    #grid(columns: (auto, 1fr), column-gutter: 8pt, align: horizon,
      table(columns: (auto, auto, auto, auto),
        [A ↓ B →], [S], [N], [Σ],
        [S], [*5*], [1], [6],
        [N], [1], [*3*], [4],
        [Σ], [6], [4], [10],
      ),
      [
        + $p_o = (5 + 3) \/ 10 = 0.80$
        + $p_A (S) = p_B (S) = 0.6$, $quad p_A (N) = p_B (N) = 0.4$
        + $p_e = 0.6 dot 0.6 + 0.4 dot 0.4 = 0.52$
        + $kappa = (0.80 - 0.52) \/ (1 - 0.52) = 0.28 \/ 0.48 approx bold(0.58)$
      ],
    )
    #v(2pt)
    "80% agreement" sounds fine, but $kappa approx 0.58$ is only *moderate*: refine the guideline before labelling thousands of emails.
  ]

  #section-title([9 · Reading kappa], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #table(columns: (auto, auto, 1fr),
      [$kappa$], [Level], [Action],
      [< 0], [worse than chance], [check for swapped labels or a broken export],
      [0.0–0.40], [slight / fair], [rewrite the guideline; retrain annotators],
      [0.41–0.60], [moderate], [add edge cases and examples],
      [0.61–0.80], [substantial], [minor clarifications],
      [0.81–1.0], [almost perfect], [ready for production],
    )
    #tiny-note[Landis–Koch scale. Typical targets: text classification $kappa > 0.8$; sentiment $> 0.7$; subjective tasks (emotion) $approx 0.6$; NER span F1 $> 0.85$; boxes mean IoU $> 0.7$; masks $> 0.8$; transcription WER $< 5%$.]
  ]

  #section-title([10 · Resolving disagreements], accent: palette.purple)
  #card(accent: palette.purple)[
```python
from collections import Counter
def majority(labels):     # None on a tie
    ranked = Counter(labels).most_common()
    if len(ranked) > 1 and \
       ranked[0][1] == ranked[1][1]:
        return None       # -> expert review
    return ranked[0][0]
majority(["POS", "POS", "NEG"])   # 'POS'
```
    #tiny-note[Use an odd number of annotators (3) to reduce ties. Weighted voting: weight each annotator by accuracy on gold items. Send ties and low-confidence items to an expert (*adjudication*).]
  ]
],
[
  #section-title([11 · Which agreement metric?], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, auto),
      [Situation], [Metric],
      [2 annotators, categories], [Cohen's $kappa$],
      [ordered categories (1–5 stars)], [weighted $kappa$],
      [3+ annotators per item], [Fleiss' $kappa$],
      [missing labels, any scale], [Krippendorff's $alpha$],
      [boxes / masks], [IoU (Dice)],
      [entity spans (NER)], [span F1 (exact / overlap)],
      [transcripts], [word error rate (WER)],
    )
    #tiny-note[Only the kappas and $alpha$ correct for chance. IoU, F1 and WER are raw overlap scores.]
  ]

  #section-title([12 · Agreement in code], accent: palette.blue)
  #card(accent: palette.blue)[
```python
from sklearn.metrics import cohen_kappa_score
a = list("SNSSNSNNSS")
b = list("SNSNNSNSSS")
cohen_kappa_score(a, b)          # 0.583
cohen_kappa_score(s1, s2,        # 1-5 stars
                  weights="quadratic")

# Fleiss: rows = items, cols = annotators
from statsmodels.stats.inter_rater import (
    aggregate_raters, fleiss_kappa)
table, cats = aggregate_raters(ratings)
fleiss_kappa(table)

import jiwer           # pip install jiwer
jiwer.wer("the cat sat on the mat",
          "the cat sit on a mat")  # 0.33
```
```python
def iou(a, b):          # [x1, y1, x2, y2]
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    area = lambda r: (r[2]-r[0]) * (r[3]-r[1])
    return inter / (area(a) + area(b) - inter)

iou([0, 0, 4, 4], [1, 1, 5, 5])  # 9/23 = 0.39

def mask_iou(m1, m2):    # boolean numpy masks
    inter = (m1 & m2).sum()
    union = (m1 | m2).sum()
    return inter / union if union else 1.0
```
    #tiny-note[Box example: overlap $3 times 3 = 9$, union $16 + 16 - 9 = 23$. IoU ≥ 0.5 usually counts as "same object"; Dice $= 2|A inter B| \/ (|A| + |B|)$.]
  ]

  #section-title([13 · From a Label Studio export to kappa], accent: palette.teal)
  #card(accent: palette.teal)[
```python
import json, pandas as pd
tasks = json.load(open("export.json"))
rows = [{"task": t["id"],
         "who": a["completed_by"],  # user id
         "label": r["value"]["choices"][0]}
        for t in tasks
        for a in t["annotations"]
        for r in a["result"]]
wide = pd.DataFrame(rows).pivot(
    index="task", columns="who",
    values="label").dropna()
u1, u2 = wide.columns[:2]
cohen_kappa_score(wide[u1], wide[u2])
```
    #tiny-note[`.dropna()` keeps only tasks that both annotators labelled. Span F1 for NER works the same way on `(start, end, label)` tuples: with 2 of 3 spans matching exactly, $P = R = F_1 = 0.67$.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 3
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([14 · Writing a guideline that works], accent: palette.teal)
  #card(accent: palette.teal)[
    + *Definition* of every label in one sentence, plus 2–3 clear examples each.
    + *Edge cases* with the decision: sarcasm ("so bad it's good"), mixed reviews, off-topic text, non-English text.
    + *Decision tree* for hard calls ("Is an opinion expressed? → Is it about the movie? → …").
    + An explicit *"Unsure / Skip"* option, so guesses do not become labels.
    + For spans and boxes: *boundary rules* (include "Dr."? tight box around visible pixels only? occluded parts?).
    + *Version* the guideline; note which version produced each label.
  ]

  #section-title([15 · Quality control: six pillars], accent: palette.green)
  #card(accent: palette.green, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Pillar], [In practice],
      [Guidelines], [definitions, examples, edge cases (§14)],
      [Training], [calibration rounds until $kappa >= 0.8$ on a pilot set],
      [Gold items], [≈10% of items have known answers, mixed in unseen],
      [Redundancy], [2–3 annotators per item (all items, or a sample)],
      [Monitoring], [track $kappa$ and gold accuracy per annotator over time],
      [Adjudication], [majority vote; expert resolves ties and disputes],
    )
  ]

  #section-title([16 · Worked example: budget a project], accent: palette.amber)
  #card(accent: palette.amber, fill: soft(palette.amber, amount: 95%))[
    10,000 movie reviews, sentiment, ₹2 per label, 3 annotators per item, 10% gold items added, speed 300 items/hour per annotator.
    #v(2pt)
    #table(columns: (auto, 1fr),
      [Quantity], [Calculation],
      [Items incl. gold], [$10000 times 1.1 = 11000$],
      [Labels needed], [$11000 times 3 = 33000$],
      [Cost], [$33000 times ₹ 2 = ₹ 66000$],
      [Annotator-hours], [$33000 \/ 300 = 110$ h (≈ 3 weeks for one full-time person, or 2 days for a team of 7)],
    )
    #tiny-note[Cost ≈ items × (1 + gold fraction) × redundancy × price. Redundancy is the biggest lever: label all items twice, plus a third annotator only where the first two disagree.]
  ]
],
[
  #section-title([17 · Decision guide], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, 1fr),
      [Need], [Choice],
      [learning, prototypes, any modality], [Label Studio (open source)],
      [video, tracking, interpolation], [CVAT],
      [text-only projects], [Doccano (open) or Prodigy (paid)],
      [cheap, simple crowd tasks], [Amazon MTurk (quality varies)],
      [research-grade crowd workers], [Prolific],
      [managed enterprise labelling], [Labelbox, Scale AI],
      [medical / legal labels], [domain experts, not the crowd],
      [boxes enough for the question?], [yes → skip segmentation],
    )
  ]

  #section-title([18 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[Reporting % agreement: 80% can be $kappa approx 0.58$.] \
    #pitfall[Labelling 10,000 items before a pilot. Fix the guideline first; re-labelling costs as much again.] \
    #pitfall[A single annotator and no gold items: you cannot measure quality at all.] \
    #pitfall[Mixing box formats (COCO `w,h` read as VOC `x2,y2`; Label Studio percentages read as pixels).] \
    #pitfall[Forcing a label on ambiguous items instead of offering "Unsure".] \
    #pitfall[Annotators see model predictions and simply accept them (anchoring bias). Pre-labels need audits.] \
    #check[Pilot → $kappa$ → guideline v2 → production with gold + redundancy → adjudication log.]
  ]

  #section-title([19 · Self-check], accent: palette.purple)
  #card(accent: palette.purple)[
    + #qa([Two annotators agree on 90% of items, but both label 95% of items "Not spam". Is that good?], [$p_e = 0.95^2 + 0.05^2 = 0.905$, so $kappa approx -0.05$: no better than chance.])
    + #qa([Three annotators rate every item. Which agreement metric?], [Fleiss' $kappa$ (or Krippendorff's $alpha$).])
    + #qa([IoU of boxes `[0,0,2,2]` and `[1,0,3,2]`?], [Overlap 2, union $4 + 4 - 2 = 6$ → 0.33.])
    + #qa([Your pilot gives $kappa = 0.45$. Next step?], [Study the disagreements, add edge cases to the guideline, re-pilot.])
    + #qa([Why mix in gold items the annotators cannot recognise?], [To measure each annotator's accuracy continuously.])
  ]
],
)
