#!/usr/bin/env python3
"""Insert or refresh the "Where we are" thread-map slide in every core lecture.

The slide sits right after the title slide, between the markers
    <!-- BEGIN thread-map -->  ...  <!-- END thread-map -->
and is regenerated from COURSE below, so the sequence lives in one place.
The script also keeps the "## Week N" line of each title slide in sync.

Usage:  python3 scripts/thread_map.py            # update all lectures
        python3 scripts/thread_map.py --check    # exit 1 if anything is stale
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SLIDES = ROOT / "slides"

PART_NAMES = {"data": "Data", "models": "Models", "eng": "Engineering"}

# (slide file stem, part, chip label, today's question, what the running project gains)
COURSE = [
    ("week01-data-collection", "data", "Collect",
     "Where does the data come from, and how do we get it?",
     "Raw movie records pulled from an API and scraped pages"),
    ("week02-data-validation", "data", "Validate",
     "Can we trust this data?",
     "A cleaned table and a schema that rejects bad rows"),
    ("week03-data-labeling", "data", "Label",
     "What is the right answer for each example?",
     "A labelled set and an agreement score (Cohen's κ)"),
    ("week04-optimizing-labeling", "data", "Label smarter",
     "Can we get labels for a fraction of the cost?",
     "Many more labels via active learning, weak supervision and LLMs"),
    ("week05-data-augmentation", "data", "Augment",
     "Can we get more training data for free?",
     "An augmented training split (never the test split)"),
    ("week06-llm-apis", "models", "LLM APIs",
     "Can a foundation model just do the task?",
     "An LLM baseline with structured (JSON) outputs"),
    ("week07-model-development", "models", "Evaluate",
     "Is the model actually good, or did we get lucky?",
     "A trustworthy cross-validated score with its spread"),
    ("week08-tuning-tracking", "models", "Tune & track",
     "Is this the best we can do, and can we prove it?",
     "A tuned model and a logged history of every run"),
    ("week09-git", "eng", "Git & tests",
     "Can a team change the code without breaking it?",
     "A GitHub repo with history, tests and CI"),
    ("week09-reproducibility", "eng", "Reproduce",
     "Can anyone re-run it, on any machine?",
     "Pinned environment, fixed seeds and a Docker image"),
    ("week10-data-drift", "eng", "Drift",
     "Is the model still good next month?",
     "A drift report with alert thresholds"),
    ("week11-profiling-quantization", "eng", "Profile & shrink",
     "Is it fast enough and small enough?",
     "A profiled, INT8-quantised model"),
    ("week12-agents", "eng", "Agents",
     "Can it take actions, not just answer?",
     "An agent that calls our own tools"),
    ("week13-course-summary", "eng", "Wrap-up",
     "What did we build, and what comes next?",
     "The whole pipeline, end to end"),
]

BEGIN, END = "<!-- BEGIN thread-map -->", "<!-- END thread-map -->"


def block(i: int) -> str:
    stem, part, label, question, gain = COURSE[i]
    n = i + 1
    parts = []
    for p in PART_NAMES:
        count = sum(1 for c in COURSE if c[1] == p)
        parts.append(f'<span class="tm-part {p}" style="flex:{count}">{PART_NAMES[p]}</span>')
    chips = []
    for j, (_, p, lab, _, _) in enumerate(COURSE):
        state = "done" if j < i else "now" if j == i else "next"
        chips.append(f'<li class="{state} {p}"><b>{j + 1}</b><span>{lab}</span></li>')
    if i + 1 < len(COURSE):
        nxt = COURSE[i + 1]
        next_text = f"Week {n + 1} · {nxt[2]}: {nxt[3]}"
    else:
        next_text = "Your own projects. Keep the pipeline habits."
    lines = [
        BEGIN,
        "",
        "---",
        "",
        "<!-- _class: thread-slide -->",
        "",
        f"# Where we are · Week {n} of {len(COURSE)}",
        "",
        '<div class="thread-map">',
        f'<div class="tm-parts">{"".join(parts)}</div>',
        '<ol class="tm-track">',
        *chips,
        "</ol>",
        "</div>",
        "",
        '<div class="tm-cards">',
        f'<div class="tm-card q"><small>Today\'s question</small><p>{question}</p></div>',
        f'<div class="tm-card gain"><small>What our project gains today</small><p>{gain}</p></div>',
        f'<div class="tm-card next"><small>Next</small><p>{next_text}</p></div>',
        "</div>",
        "",
        END,
    ]
    return "\n".join(lines)


def update(text: str, i: int) -> str:
    n = i + 1
    # 1. keep the title slide's "## Week N" line in sync
    text = re.sub(r"^## Week \d+\s*[·:]\s*CS 203[ :—-]+",
                  f"## Week {n} · CS 203: ", text, count=1, flags=re.M)
    # 2. replace an existing block, or insert one after the title slide
    new = block(i)
    if BEGIN in text:
        return re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: new, text, count=1, flags=re.S)
    m = re.match(r"---\n.*?\n---\n", text, flags=re.S)  # front matter
    start = m.end() if m else 0
    sep = text.find("\n---\n", start)  # end of the title slide
    if sep == -1:
        return text.rstrip("\n") + "\n\n" + new + "\n"
    return text[:sep] + "\n\n" + new + "\n" + text[sep:]


def main() -> int:
    check = "--check" in sys.argv
    stale = []
    for i, (stem, *_rest) in enumerate(COURSE):
        path = SLIDES / f"{stem}-lecture.md"
        if not path.exists():
            print(f"missing: {path.relative_to(ROOT)}")
            stale.append(path)
            continue
        old = path.read_text(encoding="utf-8")
        new = update(old, i)
        if new != old:
            stale.append(path)
            if not check:
                path.write_text(new, encoding="utf-8")
                print(f"updated {path.relative_to(ROOT)}")
    if check and stale:
        print(f"{len(stale)} lecture(s) out of date; run scripts/thread_map.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
