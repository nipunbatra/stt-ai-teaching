# CS 203: Software Tools and Techniques for AI

**Instructor:** Prof. Nipun Batra, IIT Gandhinagar
**2026 course archive:** [nipunbatra.github.io/stt-ai-26](https://nipunbatra.github.io/stt-ai-26/)
**Slides & Labs:** [nipunbatra.github.io/stt-ai-teaching](https://nipunbatra.github.io/stt-ai-teaching/)

---

## Course Overview

This course teaches the **complete software engineering stack for AI/ML development**—from collecting and labeling data to deploying and monitoring models in production. While most ML courses focus on algorithms, this course focuses on the **engineering practices** that make ML systems work in the real world.

### What Makes This Course Different?

- **End-to-end coverage**: Data → Model → Deployment → Monitoring
- **Hands-on labs**: 3-hour practical sessions each week
- **Industry-relevant tools**: Docker, FastAPI, MLflow, Gradio, GitHub Actions
- **Real project theme**: Build a Netflix movie prediction system across all weeks

---

## What You'll Learn

By the end of this course, you will be able to:

| Module | Skills |
|--------|--------|
| **Data Engineering** | Collect data via APIs/scraping, validate with schemas, set up annotation pipelines, measure labeling quality |
| **Labeling at Scale** | Use active learning, weak supervision, and LLMs to reduce labeling costs by 50-80% |
| **Model Development** | Train models with scikit-learn/PyTorch, use AutoML, fine-tune LLMs with LoRA |
| **LLM Integration** | Call LLM APIs, engineer prompts, build multimodal applications |
| **MLOps** | Containerize with Docker, version data with DVC, track experiments with MLflow |
| **Deployment** | Build APIs with FastAPI, create demos with Streamlit/Gradio, set up CI/CD |
| **Production** | Optimize models for edge devices, profile performance, monitor for drift |

---

## Quick Links

| Resource | Link |
|----------|------|
| **All Slides (HTML/PDF)** | [nipunbatra.github.io/stt-ai-teaching](https://nipunbatra.github.io/stt-ai-teaching/) |
| **2026 course syllabus** | [nipunbatra.github.io/stt-ai-26](https://nipunbatra.github.io/stt-ai-26/) |
| **Report Issues** | [GitHub Issues](https://github.com/nipunbatra/stt-ai-teaching/issues) |
| **Diagram Generators** | [diagram-generators/](diagram-generators/) |

---

## Weekly Topics & Tools

The [course index](https://nipunbatra.github.io/stt-ai-teaching/) pairs the 14 lectures with labs, [weekly notes](cheatsheets/pdf/), [two-page cheat sheets](cheatsheets/) and short videos. Weeks 1–5 cover data, weeks 6–8 cover models and weeks 9–14 cover engineering. The [Streamlit tutorial](lecture-demos/week09/ai-apps-tutorial/) accompanies the web apps material.

Git and testing now come before reproducibility. Later files retain their earlier names so existing links continue to work.

| Week | Topic | Key Tools | Slides |
|:----:|-------|-----------|:------:|
| 1 | Data Collection | curl, requests, BeautifulSoup | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week01-data-collection-lecture.pdf) |
| 2 | Data Validation | jq, Pydantic, pandas | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week02-data-validation-lecture.pdf) |
| 3 | Data Labeling | Label Studio, Cohen's Kappa | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week03-data-labeling-lecture.pdf) |
| 4 | Optimizing Labeling | modAL, Snorkel, cleanlab | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week04-optimizing-labeling-lecture.pdf) |
| 5 | Data Augmentation | Albumentations, nlpaug | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week05-data-augmentation-lecture.pdf) |
| 6 | LLM APIs | Gemini API, prompt engineering | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week06-llm-apis-lecture.pdf) |
| 7 | Model Evaluation | scikit-learn, cross-validation | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week07-model-development-lecture.pdf) |
| 8 | Tuning & Tracking | Optuna, TrackIO | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week08-tuning-tracking-lecture.pdf) |
| 9 | Git, GitHub & Testing | Git, pytest, GitHub Actions | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week09-git-lecture.pdf) |
| 10 | Reproducibility | Docker, seeds, tracking | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week09-reproducibility-lecture.pdf) |
| 11 | Data Drift | KS test, PSI, chi-squared | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week10-data-drift-lecture.pdf) |
| 12 | Profiling & Quantization | cProfile, INT8, ONNX | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week11-profiling-quantization-lecture.pdf) |
| 13 | Building AI Agents | Gemma 4, tool calling, agent loop | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week12-agents-lecture.pdf) |
| 14 | Course Summary | — | [PDF](https://nipunbatra.github.io/stt-ai-teaching/pdf/week13-course-summary-lecture.pdf) |

---

## Building the Slides Locally

The slides are written in Markdown using [Marp](https://marp.app/).

### Prerequisites

```bash
# Install Node.js and Chrome, then install the project dependencies
npm ci
```

### Build Commands

```bash
# Build all slides (PDF and HTML)
make all

# Build specific week
make pdf/week01-data-collection-lecture.pdf

# Rebuild the site and check the resource links after building the slides
quarto render
python3 scripts/check_course_links.py

# List available slides
make list
```

After editing the Typst notes, run `bash cheatsheets/build.sh` with Typst, IBM Plex Sans, IBM Plex Mono and Poppler installed. Commit the updated PDFs in `cheatsheets/pdf/` alongside their sources. The separate `ST*.pdf` files are the short references.

### Output Directories

- `pdf/` — PDF versions (for downloading/printing)
- `html/` — HTML versions (for presenting in browser)

---

## Repository Structure

```
stt-ai-teaching/
├── slides/              # Source Marp Markdown files (week01-*.md to week13-*.md)
│   ├── images/          # Images referenced by slides
│   └── archive/         # Deprecated slides (kept for reference)
├── labs/                # Jupyter notebook labs
├── lecture-demos/       # Code demos and Colab notebooks per week
├── pdf/                 # Generated PDF slides (gitignored, selectively tracked)
├── html/                # Generated HTML slides (gitignored, selectively tracked)
├── backup/              # Old curriculum slides (pre-restructure)
├── diagram-generators/  # Python scripts to generate diagrams
├── index.qmd            # Quarto source for slides homepage
├── nb-course.scss       # Quarto theme styling
├── Makefile             # Build automation
└── README.md            # This file
```

---

## Contributing

Found an issue? Please help us improve!

1. Go to [Issues](https://github.com/nipunbatra/stt-ai-teaching/issues)
2. Click "New Issue"
3. Select "Bug Report for Course Content"
4. Describe the issue (typo, code error, outdated content)

---

## License

Course materials by Prof. Nipun Batra, IIT Gandhinagar.
