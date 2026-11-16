#import "common.typ": *
#show: setup.with(week: 5, topic: "Data Augmentation")

// Local override: keep each section title on the same page as its card.
#let _section-title = section-title
#let section-title(title, accent: palette.navy) = block(sticky: true, _section-title(title, accent: accent))
// Local helper: self-check question with a short answer hint.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(5, [Data Augmentation], subtitle: [Label-preserving transformations for images, text and audio, with Albumentations 2.x, and how to measure that they help.], part: "data")
#banner[Augment only the training split, only with transformations that keep the label true, and keep only those that improve validation accuracy.]

#v(3pt)
// ---------------------------------------------------------------- page 1
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · The mental model], accent: palette.teal)
  #card(accent: palette.teal)[
    A model is not born knowing that a cat facing left is still a cat. Augmentation shows it *random, label-preserving variations* of the training data (flip, crop, colour shift, noise, synonyms, pitch), so it learns those *invariances* instead of memorising pixels or exact words. The result: less overfitting and better robustness, without collecting new data.
    #v(2pt)
    *Test of a safe transform*: would a human still give the same label? Flip a cat: still a cat. Rotate a "6" by 180°: now a "9". Generate 100 augmented samples and label them yourself; if you disagree with more than about 5%, the augmentation is too strong.
    #v(2pt)
    #tiny-note[Usually *on the fly*: a fresh random version of each example every epoch. Offline copies on disk are fine for small data, but see §2.]
  ]

  #section-title([2 · Split first, then augment the training set only], accent: palette.red)
  #card(accent: palette.red)[
```python
from sklearn.model_selection import (
    train_test_split)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y,
    random_state=0)
X_aug, y_aug = augment(X_tr, y_tr)  # train!
model.fit(np.concatenate([X_tr, X_aug]),
          np.concatenate([y_tr, y_aug]))
model.score(X_te, y_te)   # clean, untouched
```
    Validation and test data get only the *deterministic* preprocessing (resize, normalise), never random transforms. If augmented copies were made before splitting, split by *original item* (`GroupShuffleSplit` with the source id as group).
  ]

  #section-title([3 · Worked example: how big is the leak?], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
    1,000 photos, 5 augmented copies each → 6,000 images. *Wrong*: shuffle all 6,000 and split 80/20.
    #v(2pt)
    #table(columns: (1fr, auto),
      [Quantity], [Value],
      [Test images], [$0.2 times 6000 = 1200$],
      [Siblings of one test image], [5 (same original photo)],
      [P(a given sibling is in train)], [$0.8$],
      [P(*no* sibling in train)], [$0.2^5 = 0.00032$],
      [Test images with a near-copy in train], [$1 - 0.00032 approx 99.97%$],
    )
    #v(2pt)
    Almost every test image is "seen" in training: test accuracy measures memory, not generalisation, and is badly over-optimistic. *Right*: split the 1,000 originals first (800/200), augment only the 800.
  ]
],
[
  #section-title([4 · Albumentations 2.x: an image pipeline], accent: palette.blue)
  #card(accent: palette.blue)[
```python
# pip install albumentations   (2.x)
import albumentations as A

train_tf = A.Compose([
    A.RandomResizedCrop(size=(224, 224),
                        scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.Affine(scale=(0.9, 1.1),
             translate_percent=(-0.05, 0.05),
             rotate=(-15, 15), p=0.5),
    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2, p=0.5),
    A.GaussNoise(std_range=(0.1, 0.2), p=0.2),
    A.CoarseDropout(num_holes_range=(1, 8),
        hole_height_range=(0.05, 0.15),
        hole_width_range=(0.05, 0.15),
        fill=0, p=0.3),
    A.Normalize(),    # ImageNet mean/std
], seed=42)

val_tf = A.Compose([A.Resize(224, 224),
                    A.Normalize()])

out = train_tf(image=img)["image"]  # HxWxC
```
    #tiny-note[`img` is a NumPy `uint8` array, H×W×3 (RGB). Every transform fires with probability `p`, so each call gives a different image. For PyTorch, end with `ToTensorV2()` from `albumentations.pytorch`.]
  ]

  #section-title([5 · The transform menu], accent: palette.purple)
  #card(accent: palette.purple, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Family], [Albumentations 2.x transforms],
      [Geometric], [`HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Rotate(limit=15)`, `Affine`, `RandomResizedCrop`, `Perspective`, `ElasticTransform`],
      [Colour], [`RandomBrightnessContrast`, `HueSaturationValue`, `ColorJitter`, `ToGray`, `CLAHE`],
      [Noise / blur], [`GaussNoise(std_range=…)`, `GaussianBlur`, `MotionBlur`],
      [Occlusion], [`CoarseDropout` (Cutout)],
      [Weather], [`RandomRain`, `RandomFog`, `RandomShadow`],
    )
    #v(2pt)
    #table(columns: (auto, 1fr, 1fr),
      [Transform], [1.x (old tutorials)], [2.x (use)],
      [`ShiftScaleRotate`], [removed], [`Affine`],
      [`GaussNoise`], [`var_limit`], [`std_range` (fraction)],
      [`CoarseDropout`], [`max_holes` `max_height` `max_width` `fill_value`], [`num_holes_range` `hole_height_range` `hole_width_range` `fill`],
      [`RandomResizedCrop`], [`(224, 224)`], [`size=(224, 224)`],
    )
    #tiny-note[2.x hole sizes are fractions of the image side, not pixels.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 2
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([6 · Boxes, masks and keypoints move too], accent: palette.teal)
  #card(accent: palette.teal)[
```python
det_tf = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Affine(rotate=(-10, 10), p=0.5),
    A.RandomBrightnessContrast(p=0.3),
], bbox_params=A.BboxParams(
    format="pascal_voc",   # x1, y1, x2, y2
    label_fields=["class_labels"]))
r = det_tf(image=img,
           bboxes=[[30, 40, 170, 160]],
           class_labels=["cat"])
r["image"], r["bboxes"], r["class_labels"]

seg_tf = A.Compose([A.HorizontalFlip(p=0.5),
    A.RandomCrop(height=256, width=256)])
r = seg_tf(image=img, mask=mask)  # same op!

kp_tf = A.Compose([A.HorizontalFlip(p=0.5)],
    keypoint_params=A.KeypointParams(
        format="xy", label_fields=["names"],
        remove_invisible=False))
```
    #pitfall[After a horizontal flip, `left_eye` sits on the right: coordinates move, names do not. Swap left/right labels yourself.] \
    #check[Pass image *and* targets in one call, so the same random parameters apply to all of them. Augmenting the image alone silently breaks every label.]
  ]

  #section-title([7 · Is this transform safe here?], accent: palette.red)
  #card(accent: palette.red, inset: 5pt)[
    #table(columns: (auto, 1fr, 1fr),
      [Domain], [Usually safe], [Dangerous],
      [Natural photos], [h-flip, crop, colour, mild rotation], [vertical flip, 180°],
      [Digits / text images], [rotation < 15°, brightness], [flips (6 ↔ 9, b ↔ d)],
      [Documents / OCR], [slight perspective, shadow, mild noise], [rotation > 5°, blur, stretch],
      [Medical scans], [mild rotation, brightness], [flips (organ side matters)],
      [Satellite], [any rotation or flip, colour], [—],
    )
    #tiny-note[Ask what defines the label in *this* task (dog/cat: h-flip, colour, grayscale fine; vertical flip, 180° not).]
  ]

  #section-title([8 · On-the-fly augmentation in a PyTorch Dataset], accent: palette.blue)
  #card(accent: palette.blue)[
```python
from PIL import Image
from torch.utils.data import Dataset

class Images(Dataset):
    def __init__(self, paths, y, tf):
        self.paths, self.y = paths, y
        self.tf = tf
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):  # every load:
        img = Image.open(self.paths[i])
        img = np.array(img.convert("RGB"))
        x = self.tf(image=img)["image"]  # new
        return x, self.y[i]    # random view

train_ds = Images(tr_paths, tr_y, train_tf)
val_ds = Images(va_paths, va_y, val_tf)
```
  ]
],
[
  #section-title([9 · Mixup and CutMix: mix two examples], accent: palette.purple)
  #card(accent: palette.purple)[
```python
rng = np.random.default_rng(0)
lam = rng.beta(0.4, 0.4)       # mix weight
x = lam * x1 + (1 - lam) * x2  # images
y = lam * y1 + (1 - lam) * y2  # one-hot
```
    *Mixup* blends whole images and their labels with $lambda tilde.op "Beta"(alpha, alpha)$ (typical $alpha$ = 0.2–0.4). *CutMix* pastes a rectangle of image 2 into image 1 and mixes labels by *area*. Both train on soft labels, so the loss must accept probability vectors.
    #v(2pt)
    *Worked:* $lambda = 0.7$, cat $= (1, 0)$, dog $= (0, 1)$ → label $(0.7, 0.3)$. CutMix: a 16×16 dog patch in a 32×32 cat image covers $256 \/ 1024 = 25%$ → label $(0.75, 0.25)$.
  ]

  #section-title([10 · Text augmentation], accent: palette.blue)
  #card(accent: palette.blue)[
    #table(columns: (auto, 1fr),
      [Method (EDA = easy data aug.)], [Example],
      [synonym replacement], ["great movie" → "excellent movie"],
      [random insertion], ["I love this" → "I really love this"],
      [random swap], ["she likes pizza" → "she pizza likes"],
      [random deletion], ["this is very good" → "this very good"],
      [back-translation], [en → de → en: "I love automated learning"],
      [LLM paraphrase], [3 rewrites "keeping meaning and sentiment"],
    )
```python
import random
def random_swap(words, n=1):
    w = words[:]
    for _ in range(n):
        i, j = random.sample(range(len(w)), 2)
        w[i], w[j] = w[j], w[i]
    return w
def random_delete(words, p=0.1):
    kept = [w for w in words
            if random.random() > p]
    return kept or [random.choice(words)]

# back-translation (pip install transformers)
from transformers import pipeline
en_de = pipeline("translation",
    model="Helsinki-NLP/opus-mt-en-de")
de_en = pipeline("translation",
    model="Helsinki-NLP/opus-mt-de-en")
de = en_de(text)[0]["translation_text"]
back = de_en(de)[0]["translation_text"]
```
    #pitfall[Negation and sentiment flips: deleting "not" from "not bad"; "amazing" → "mediocre". Re-check labels on a sample.] \
    #pitfall[Replacing entities in NER data ("Apple" → "Banana"): protect entity tokens.] \
    #tiny-note[`nlpaug` offers synonym and contextual (BERT) augmenters; `aug.augment(text)` returns a *list* of strings. For LLM paraphrases use the Week 6 Gemini client (`google-genai`, model `gemini-flash-latest`).]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 3
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([11 · Audio augmentation], accent: palette.teal)
  #card(accent: palette.teal)[
```python
# pip install audiomentations
from audiomentations import (Compose,
    AddGaussianNoise, TimeStretch,
    PitchShift, Shift)
augment = Compose([
    AddGaussianNoise(min_amplitude=0.001,
        max_amplitude=0.015, p=0.5),
    TimeStretch(min_rate=0.8, max_rate=1.25,
                p=0.5),
    PitchShift(min_semitones=-4,
               max_semitones=4, p=0.5),
    Shift(p=0.5),
])
y_aug = augment(samples=wave,     # float32
                sample_rate=16000)
```
    *SpecAugment* works on the spectrogram (frequency × time): zero out a random band of frequencies and a random span of time, so the model cannot rely on one band or one moment.
```python
def spec_augment(S, rng, F=15, T=30):
    S = S.copy()             # (freq, time)
    f = rng.integers(0, F + 1)
    f0 = rng.integers(0, S.shape[0] - f + 1)
    t = rng.integers(0, T + 1)
    t0 = rng.integers(0, S.shape[1] - t + 1)
    S[f0:f0 + f, :] = 0           # freq mask
    S[:, t0:t0 + t] = 0           # time mask
    return S
```
    #table(columns: (auto, 1fr, 1fr),
      [Task], [Safe], [Dangerous],
      [speech-to-text], [noise, reverb, speed], [large pitch shifts],
      [speaker ID], [noise, reverb], [pitch shift (new voice)],
      [music genre], [noise, time stretch], [pitch shift (new key)],
      [emotion], [noise, reverb], [speed (changes emotion)],
    )
  ]

  #section-title([12 · Measure, don't assume], accent: palette.green)
  #card(accent: palette.green)[
    + Baseline with no augmentation (e.g. 75% val. accuracy).
    + Add *one* transform (h-flip: 78%). Keep it only if validation improves.
    + Add the next (rotation: 81%), and so on. Tune `p` (start 0.5) and magnitude (start mild).
    #v(1pt)
    Underfitting (train accuracy low) → weaken augmentation; overfitting (big train–val gap) → strengthen it. *RandAugment* (torchvision) picks random ops for you: `RandAugment(num_ops=2, magnitude=9)`.
  ]
],
[
  #section-title([13 · Decision guide], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, 1fr),
      [Situation], [Do],
      [< 1,000 labelled examples], [heavy augmentation],
      [1k–100k examples], [moderate → light augmentation],
      [millions of examples], [little or none needed],
      [classification of photos], [crop + flip + colour (+ Mixup/CutMix)],
      [detection / segmentation], [same, through `bbox_params` / `mask=`],
      [text classification], [back-translation, LLM paraphrase, EDA],
      [speech / audio], [noise, stretch, SpecAugment],
      [want a free accuracy bump at inference], [test-time augmentation (TTA)],
    )
    #tiny-note[*TTA*: predict on the original and a few augmented views (e.g. flipped) of the *same* test image and average the probabilities. Typically +1–2% accuracy for N× the inference cost. It is not the same as augmenting the test set.]
  ]

  #section-title([14 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[Augmenting *before* the train/test split: near-duplicates leak into test (§3).] \
    #pitfall[Random transforms in the validation pipeline: the score changes every run and no longer reflects real data.] \
    #pitfall[Flipping digits, text, X-rays or keypoints without thinking about the label.] \
    #pitfall[Transforming the image but not its boxes or mask.] \
    #pitfall[Copying Albumentations 1.x code (`ShiftScaleRotate`, `var_limit`, `max_holes`) into a 2.x install.] \
    #pitfall[Adding ten transforms at once: you cannot tell which one helped or hurt.] \
    #check[Split → augment train only → compare against a no-augmentation baseline on the same validation set.]
  ]

  #section-title([15 · Self-check], accent: palette.purple)
  #card(accent: palette.purple)[
    + #qa([Is a vertical flip safe for a cat/dog classifier? For satellite images?], [No (cats are not upside down); yes (no "up" from orbit).])
    + #qa([Mixup with $lambda = 0.25$ of a cat $(1, 0)$ and a dog $(0, 1)$: label?], [$(0.25, 0.75)$.])
    + #qa([200 originals, 4 copies each, split *after* augmenting (80/20). P(test image has no sibling in train)?], [$0.2^4 = 0.0016$: almost all leak.])
    + #qa([Validation accuracy drops after adding strong rotation. Next step?], [Reduce its magnitude or `p`, or remove it.])
    + #qa([Why does a speaker-ID model dislike pitch shifting?], [Pitch is part of the identity being predicted.])
  ]
],
)
