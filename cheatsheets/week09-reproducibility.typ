#import "common.typ": *
#show: setup.with(week: 10, topic: "Reproducibility")

// Local helpers.
#let keep(body) = block(breakable: false, width: 100%, body)
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(10, [Reproducibility: Seeds, Environments, Docker], subtitle: [Make "it works on my machine" work on every machine: same code, packages, system, randomness and record.], part: "eng")
#banner[A result is reproducible only if someone else can rebuild your code, packages, system and randomness from what you committed, and get the same number.]

#v(3pt)
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · The mental model: five layers], accent: palette.red)
  #card(accent: palette.red, inset: 5pt)[
    #table(columns: (auto, 1fr, auto),
      [Layer], [Symptom when missing], [Fix],
      [Code], ["which version gave 94%?"], [git (Week 9)],
      [Packages], ["works with sklearn 1.5, not 1.7"], [`uv.lock` / `==` pins],
      [System], [OS, Python, C libraries differ], [Docker image],
      [Randomness], [92% today, 85% tomorrow], [seeds],
      [Memory], ["which run was the good one?"], [tracking (Wk 8)],
    )
    Each layer fixes only its own problem: a seed does not fix a different sklearn version; Docker does not fix an unseeded split. Course projects: git + lockfile + seeds + tracking. Add Docker when sharing across operating systems or deploying.
  ]

  #section-title([2 · Seeds: lock the randomness], accent: palette.red)
  #card(accent: palette.red)[
    Random choices in ML: train/test split, CV shuffling, bootstrap samples and feature subsets (random forests), weight initialisation, data order, dropout, augmentation.
```python
# sklearn: random_state on EVERY random call
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42)
cv = KFold(5, shuffle=True, random_state=42)
rf = RandomForestClassifier(random_state=42)

# numpy: prefer a local generator
rng = np.random.default_rng(42)
noise = rng.normal(size=100)
```
```python
import os, random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)        # Python
    np.random.seed(seed)     # legacy numpy
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)  # CPU + all GPUs
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

# GPU determinism: set before CUDA starts
os.environ["CUBLAS_WORKSPACE_CONFIG"] = (
    ":4096:8")
set_seed(42)      # once, at the top
```
    `use_deterministic_algorithms(True)` raises an error when an operation has no deterministic version, instead of silently varying. Deterministic GPU code can be slower. PyTorch `DataLoader` with workers: also pass `generator=torch.Generator().manual_seed(42)`.
  ]
],
[
  #section-title([Worked example · how big is the noise?], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    Breast-cancer data, `RandomForestClassifier(n_estimators=100)`, 20% test split (114 rows). scikit-learn 1.9:
    #table(columns: (1fr, auto),
      [Setting], [Test accuracy],
      [No seeds, 20 runs], [88.6% … 98.2%, *95.4 ± 2.4*],
      [`random_state=42` in split + model], [96.5%, every run],
      [Only the model seed varies (20 runs)], [std *0.4* pts],
      [Only the split seed varies (20 runs)], [std *2.0* pts],
      [Seeds 0–4, report mean ± std], [*94.4 ± 1.8*],
    )
    Lessons: (1) an unseeded run can be off by 7 points, so "my change gave +3%" may be pure luck; (2) here the *split* matters 5× more than the model's own randomness; (3) a seed makes a run *repeatable*, not *representative*: report mean ± std over several seeds (or CV) and never pick the best seed. Numbers can shift with library version; that is the next layer.
```python
accs = []
for seed in [0, 1, 2, 3, 4]:
    set_seed(seed)
    accs.append(train_and_eval(seed))
print(np.mean(accs), np.std(accs))
```
  ]

  #section-title([3 · Pin the packages: uv (recommended)], accent: palette.blue)
  #card(accent: palette.blue, inset: 5pt)[
    #cmd-table(cols: (1.3fr, 1fr),
      [Command], [What it does],
      [`uv init my-project`], [new project with `pyproject.toml`],
      [`uv python pin 3.13`], [writes `.python-version`],
      [`uv add pandas "scikit-learn==1.7.2"`], [add deps, update `uv.lock`, install into `.venv`],
      [`uv remove pandas`], [drop a dependency],
      [`uv run python train.py`], [run inside the project env (syncs first)],
      [`uv sync --locked`], [install exactly `uv.lock`; error if it is stale],
      [`uv lock --upgrade`], [deliberately move to newer versions],
      [`uv export --no-hashes --no-emit-project -o requirements.txt`], [lockfile → `requirements.txt` for pip / Docker users],
    )
    `pyproject.toml` = what you *asked for* (`pandas>=2`); `uv.lock` = exactly what was *resolved*, every transitive package, for every OS. *Commit* `pyproject.toml`, `uv.lock`, `.python-version`; *never commit* `.venv/`. A teammate runs `git clone` → `uv sync` → `uv run python train.py`.
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([4 · Pinning with pip + venv (the classic way)], accent: palette.blue)
  #card(accent: palette.blue)[
```bash
python -m venv .venv
source .venv/bin/activate
#  (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
pip freeze > requirements.txt  # exact pins
```
    #table(columns: (auto, 1fr),
      [`scikit-learn`], [✗ any version: breaks next year],
      [`scikit-learn>=1.5`], [✗ still drifts],
      [`scikit-learn==1.7.2`], [✓ exact pin],
    )
    `pip freeze` captures everything installed in the env, including leftovers you no longer use, and only for *your* platform. A lockfile (`uv.lock`) is cleaner. Neither pins Python itself or system libraries: that is Docker's job.
  ]

  #section-title([5 · Docker concepts], accent: palette.purple)
  #card(accent: palette.purple, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Image], [read-only template: OS + Python + packages + code. Built from a Dockerfile. Like a *class*.],
      [Container], [a running (or stopped) instance of an image. Like an *object*; many per image; disposable.],
      [Dockerfile], [the recipe: one instruction per layer.],
      [Registry], [Docker Hub / GHCR: download base images (`python:3.13-slim`).],
      [Volume (`-v`)], [a host folder mounted inside; files there outlive the container.],
      [Port (`-p`)], [`-p HOST:CONTAINER` forwards a host port into the container.],
    )
    *Docker vs VM*: a VM runs a whole guest OS (GBs, minutes to boot); a container shares the host's kernel (MBs, seconds). On Mac/Windows, Docker Desktop runs a small Linux VM, so containers are always Linux.
  ]
],
[
  #section-title([6 · A cache-friendly Dockerfile], accent: palette.purple)
  #card(accent: palette.purple)[
```dockerfile
FROM python:3.13-slim
WORKDIR /app
# 1. dependencies first: changes rarely
COPY requirements.txt .
RUN pip install --no-cache-dir \
        -r requirements.txt
# 2. code last: changes often
COPY . .
ENV GRADIO_SERVER_NAME=0.0.0.0
EXPOSE 7860
CMD ["python", "app.py"]
```
    *`.dockerignore`* (same folder): keeps junk and secrets out of the image and the build fast.
```text
.git
.venv/
__pycache__/
*.pyc
.env
outputs/
data/raw/
.ipynb_checkpoints/
```
    *With uv* replace the dependency step:
```dockerfile
COPY --from=ghcr.io/astral-sh/uv:0.12.3 \
     /uv /bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY . .
RUN uv sync --locked
CMD ["uv", "run", "python", "app.py"]
```
    Match the base image's Python to `.python-version`. Inside a container a web app must listen on `0.0.0.0`, not `127.0.0.1`, or `-p` cannot reach it.
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #keep[
  #section-title([Worked example · layer caching], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 95%))[
    You edit one line of `app.py` and rebuild. Docker reuses every cached layer *up to* the first instruction whose inputs changed, then re-runs everything after it.
    - *Bad order*: `COPY . .` → `RUN pip install`. The code copy changed, so the install re-runs on every edit.
    - *Good order* (§6): `COPY requirements.txt` → `RUN pip install` → `COPY . .`. Only the last, cheap layer re-runs.
    #table(columns: (1fr, auto, auto),
      [After editing `app.py`], [Bad order], [Good order],
      [`pip install` re-runs?], [yes], [no (cached)],
      [Rebuild time (typical)], [≈ 2 min], [≈ 5 s],
    )
    Rule: order instructions from *least* to *most* frequently changed.
  ]]

  #keep[
  #section-title([7 · Docker commands], accent: palette.purple)
  #card(accent: palette.purple, inset: 5pt)[
    #cmd-table(cols: (1.6fr, 1fr),
      [Command], [Meaning],
      [`docker build -t spam-app .`], [build image from `./Dockerfile`],
      [`docker images`], [list local images],
      [`docker run --rm spam-app`], [run; remove container on exit],
      [`docker run -p 7861:7860 spam-app`], [open `localhost:7861`],
      [`docker run -v "$PWD/out:/app/out" app`], [`out/` survives on the host],
      [`docker run -e MODEL_TYPE=svm app`], [set an env variable],
      [`docker run -it spam-app bash`], [shell in a new container],
      [`docker run -d app`; `docker logs <id>`], [background; see output],
      [`docker ps` / `docker ps -a`], [running / all containers],
      [`docker exec -it <id> bash`], [shell in a *running* one],
      [`docker stop <id>`; `docker rm <id>`], [stop / delete container],
      [`docker system prune`], [clean up stopped / unused],
    )
  ]]
],
[
  #section-title([8 · Decision guide: how much do I need?], accent: palette.green)
  #card(accent: palette.green, inset: 5pt)[
    #table(columns: (1fr, 1.1fr),
      [Situation], [Minimum kit],
      [Homework notebook], [seeds + pinned `requirements.txt`],
      [Team project, same course setup], [git + `uv.lock` + seeds + tracking],
      [Teammates on Windows / Mac / Linux, or system libraries (CUDA, `libgomp`)], [add a Docker image],
      [Deploying a demo (Spaces, cloud)], [Docker image, app on `0.0.0.0`],
      [GPU training], [seeds + deterministic flags, and report mean ± std over seeds],
      [Results for a report or paper], [all of the above + git hash in every run],
    )
  ]

  #keep[
  #section-title([9 · Record the run (link to Week 8)], accent: palette.teal)
  #card(accent: palette.teal)[
```python
import subprocess, sklearn, trackio

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"],
    text=True).strip()
cfg = {"seed": 42, "git_commit": commit,
       "sklearn": sklearn.__version__}
trackio.init(project="cs203-repro",
             config=cfg)
trackio.log({"test_acc": acc})
trackio.finish()
```
    With the commit, the lockfile and the seed in the record, anyone can rebuild the exact run.
  ]]

  #section-title([10 · Before you submit: checklist], accent: palette.navy)
  #card(accent: palette.navy)[
    #check[Clean clone → `uv sync` (or `pip install -r`) → script runs.] \
    #check[`random_state` / `set_seed` everywhere; same number twice.] \
    #check[Headline numbers are mean ± std over seeds or folds.] \
    #check[No absolute paths (`/Users/me/...`); paths relative to the repo.] \
    #check[Secrets in `.env`, which is in `.gitignore` and `.dockerignore`.] \
    #check[`docker build` from scratch works; `README` lists the commands.]
  ]
],
)

#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([11 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[Seeding the model but not `train_test_split`.] #check[`random_state` on every call.] \
    #pitfall[Reporting your luckiest seed.] #check[Mean ± std over 5 seeds.] \
    #pitfall[Unpinned `requirements.txt`.] #check[`==` pins or `uv.lock`.] \
    #pitfall[Committing `.venv/`.] #check[Commit the lockfile; recreate the env.] \
    #pitfall[`COPY . .` before installing packages.] #check[Requirements first, code last.] \
    #pitfall[No `.dockerignore`: `.git`, data and `.env` baked into the image.] #check[Ignore them.] \
    #pitfall[App listens on `127.0.0.1` in the container.] #check[Bind to `0.0.0.0`.] \
    #pitfall[Results written inside the container, then `docker rm`.] #check[Mount a volume with `-v`.] \
    #pitfall[`FROM python:latest`.] #check[A fixed tag like `python:3.13-slim`.]
  ]
],
[
  #section-title([12 · Self-check], accent: palette.navy)
  #card(accent: palette.navy)[
    #set enum(spacing: 5pt)
    + #qa([You seed the random forest but get a different accuracy each run. Why?], [the split (or CV shuffle) is still unseeded.])
    + #qa([What is in `uv.lock` that is not in `pyproject.toml`?], [exact versions of every package, including dependencies of dependencies.])
    + #qa([Image vs container, in one line each?], [image = built template; container = a running instance of it.])
    + #qa([`docker run -p 8080:7860 app`: which URL do you open?], [`http://localhost:8080`.])
    + #qa([Why copy `requirements.txt` before the code in a Dockerfile?], [code edits then reuse the cached install layer.])
  ]
],
)
