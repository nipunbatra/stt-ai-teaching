#import "common.typ": *
#show: setup.with(week: 2, topic: "Data Validation")

// Local override: keep each section title on the same page as its card.
#let _section-title = section-title
#let section-title(title, accent: palette.navy) = block(sticky: true, _section-title(title, accent: accent))
// Local helper: self-check question with a short answer hint.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(2, [Data Validation & Quality], subtitle: [Inspect with Unix tools, jq and csvkit; profile with pandas; enforce a schema with Pydantic v2.], part: "data")
#banner[Never trust incoming data: look at it, write down what "valid" means as a schema, and check it at the boundary before it reaches your model.]

#v(3pt)
// ---------------------------------------------------------------- page 1
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · The mental model], accent: palette.teal)
  #card(accent: palette.teal)[
    #align(center)[*raw* → *inspect* → *validate* (schema) → *clean* → *validated data*]
    #v(1pt)
    Rows that fail are *logged and quarantined* with the reason, never silently dropped or "fixed". Validation *asks* whether data is valid (no side effects); cleaning *changes* data and needs decisions you should write down.
    #v(3pt)
    #table(columns: (auto, 1fr),
      [Dimension], [Question · example failure],
      [Completeness], [all present? · missing rating],
      [Accuracy], [true? · a 1999 film stored as 2099],
      [Consistency], [sources agree? · "USA" vs "United States"],
      [Validity], [obeys rules? · rating 15 on a 0–10 scale],
      [Uniqueness], [duplicates? · same movie three times],
      [Timeliness], [current? · 2019 prices used in 2026],
    )
  ]

  #section-title([2 · Know the enemy: problem → detector], accent: palette.red)
  #card(accent: palette.red, inset: 5pt)[
    #table(columns: (auto, 1fr),
      [Problem], [Looks like → detect with],
      [Missing], [`""`, `null`, absent key, sentinels `"N/A"`, `-1`, `9999` → `isna().sum()`, `csvstat`],
      [Wrong type], [`"2010"`, `"148 min"`, `"$1,200"` → `dtypes`, schema],
      [Formats], [`16 Jul 2010` vs `2010-07-16`; `yes`/`Y`/`1` → `value_counts()`],
      [Duplicates], [exact; same key, different values; fuzzy (`Spiderman`/`Spider-Man`) → `duplicated()`],
      [Outliers], [negative budget, year 2099 → `describe()`, range checks],
      [Encoding], [`AmÃ©lie` for `Amélie` → `file`, `iconv`],
      [Schema], [`genres` is a string, not a list; `Title` vs `title` → Pydantic],
    )
  ]

  #section-title([3 · Seven validation principles], accent: palette.green)
  #card(accent: palette.green)[
    + *Validate at the boundary*: check data the moment it enters (API response, uploaded file), so bad values cannot spread.
    + *Fail fast* on structural errors; *quarantine* individual bad rows, but stop if too many fail.
    + *Be explicit about missing*: keep `None`/`NaN`; never invent a default silently.
    + *Check types and values*: `-500` is an `int` but not a year.
    + *Log every failure* with row id, field and reason.
    + *Separate validation from cleaning*: report first, fix in a later, documented step.
    + *Test the validators* at the edges of every range.
  ]
],
[
  #section-title([4 · First look with Unix tools], accent: palette.blue)
  #card(accent: palette.blue, inset: 5pt)[
    #cmd-table(cols: (1.25fr, 1fr),
      [Command], [Tells you],
      [`file --mime-encoding f.csv`], [text encoding (`utf-8`, `iso-8859-1`)],
      [`wc -l f.csv`], [line count (rows + 1 header)],
      [`head -5` · `tail -n +2`], [first rows · all but the header],
      [`cut -d, -f1,4 f.csv`], [columns 1 and 4],
      [`sort -t, -k2 -n`], [sort numerically on field 2],
      [`sort f.csv | uniq -c`], [count each distinct line],
      [`sort f.csv | uniq -d`], [show duplicated lines],
      [`grep -c "N/A" f.csv`], [count lines containing N/A],
    )
```bash
# duplicate titles, most frequent first
cut -d, -f1 movies.csv | sort | uniq -c \
  | sort -rn | head
```
    #pitfall[`uniq` only merges *adjacent* lines: always `sort` first.] \
    #pitfall[`cut`/`sort -t,` split on *every* comma, including commas inside quoted fields such as `"Action, Sci-Fi"`. Use csvkit or pandas for real CSV.] \
    #pitfall[`sort -n` treats `N/A` as 0: text in a numeric column sorts silently to one end.]
  ]

  #section-title([5 · jq: validate JSON records], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #cmd-table(cols: (1.5fr, 1fr),
      [Filter (input: a JSON array)], [Purpose],
      [`length`], [number of records],
      [`.[0] | keys`], [field names of one record],
      [`.[] | select(.Year == "N/A") | .Title`], [find sentinel values],
      [`.[] | .Budget // "missing"`], [default when null/absent],
      [`map(has("BoxOffice")) | all`], [is the key always present?],
      [`[.[].Rated] | unique`], [distinct values (spot typos)],
      [`group_by(.Rated) | map({r: .[0].Rated, n: length})`], [counts per value],
      [`[.[].imdbRating | tonumber?] | add / length`], [mean, skipping non-numbers],
      [`-r '.[] | [.Title, .Year] | @csv'`], [export rows as CSV],
    )
    #tiny-note[`tonumber?` (with `?`) drops values that fail to parse instead of crashing the whole filter.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 2
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([6 · csvkit: SQL-ish tools for CSV], accent: palette.teal)
  #card(accent: palette.teal, inset: 5pt)[
    #cmd-table(cols: (1.3fr, 1fr),
      [Command], [Purpose],
      [`csvlook f.csv`], [pretty table in the terminal],
      [`csvcut -n f.csv`], [list column names with numbers],
      [`csvcut -c title,year f.csv`], [select columns by name],
      [`csvstat f.csv`], [per-column type, nulls, min/max, top values],
      [`csvstat --count f.csv`], [row count (header excluded)],
      [`csvgrep -c rating -m "N/A"`], [rows whose column matches],
      [`csvgrep -c title -r "^The"`], [regex match],
      [`csvsort -c rating -r`], [sort, descending],
      [`csvjson --indent 2 f.csv`], [convert to JSON],
      [`csvclean -a f.csv > ok.csv 2> err.csv`], [report malformed rows (csvkit ≥ 2.0)],
    )
```bash
pip install csvkit
csvsql --query "SELECT title, COUNT(*) AS n
  FROM movies GROUP BY title HAVING n > 1" \
  movies.csv | csvlook   # duplicate titles
```
    #tiny-note[Quoted commas are handled correctly. The table name in `csvsql` is the file name without `.csv`.]
  ]

  #section-title([7 · Profile with pandas], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import pandas as pd
df = pd.read_csv("movies.csv",
        na_values=["N/A", "Not Rated"],
        encoding="utf-8")
df.shape; df.dtypes; df.head()
df.isna().sum()            # nulls per column
df.duplicated().sum()      # exact dup rows
df.duplicated(["title", "year"]).sum()
df["rated"].value_counts(dropna=False)
df.describe()              # outliers?

# "148 min" -> 148 ; "$1,200" -> 1200
df["runtime"] = pd.to_numeric(
    df["runtime"].str.extract(r"(\d+)")[0],
    errors="coerce")
df["boxoffice"] = pd.to_numeric(
    df["boxoffice"].str.replace(
        r"[$,]", "", regex=True),
    errors="coerce")
```
    #tiny-note[`errors="coerce"` turns unparseable values into `NaN`. Count the NaNs *before and after* every conversion so that losses are visible, not silent.]
```python
# cheap assertions after cleaning
assert df["rating"].dropna() \
         .between(0, 10).all()
assert not df.duplicated().any()
```
    #table(columns: (auto, 1fr),
      [Missing-value option], [When it is reasonable],
      [drop the row], [few, random gaps; lots of data],
      [impute median / mode], [compute on *train* split only],
      [add `is_missing` flag], [missingness carries signal],
      [leave `NaN`], [the model accepts NaN],
    )
  ]
],
[
  #section-title([8 · Pydantic v2: a schema as a Python class], accent: palette.purple)
  #card(accent: palette.purple)[
```python
from pydantic import (BaseModel, Field,
    ValidationError, field_validator)

class Movie(BaseModel):
    title: str = Field(min_length=1)
    year: int = Field(ge=1888, le=2030)
    rating: float | None = Field(
        default=None, ge=0, le=10)
    runtime_min: int | None = None
    genres: list[str] = []

    @field_validator("rating", mode="before")
    @classmethod
    def na_to_none(cls, v):
        return None if v in ("N/A", "") else v

    @field_validator("runtime_min",
                     mode="before")
    @classmethod
    def parse_runtime(cls, v):  # "148 min"
        if v in ("N/A", "", None):
            return None
        return int(str(v).split()[0])

    @field_validator("genres", mode="before")
    @classmethod
    def split(cls, v):          # "A, B"
        if isinstance(v, str):
            return [g.strip()
                    for g in v.split(",")]
        return v

m = Movie.model_validate({
    "title": "Inception",
    "year": "2010", "rating": "8.8",
    "runtime_min": "148 min",
    "genres": "Action, Sci-Fi"})
m.year + 1        # 2011: really an int now
m.model_dump()    # back to a plain dict
```
```python
try:
    Movie.model_validate({"title": "",
                          "year": 1850})
except ValidationError as e:
    for err in e.errors():
        print(err["loc"], err["msg"])
# ('title',) String should have at least 1 ...
# ('year',) Input should be greater than ...
```
  ]

  #section-title([9 · Pydantic v2 API at a glance], accent: palette.purple)
  #card(accent: palette.purple, inset: 5pt)[
    #cmd-table(cols: (1.45fr, 1fr),
      [Pydantic v2 (use)], [v1 (do not use)],
      [`M.model_validate(d)`], [`M.parse_obj(d)`],
      [`M.model_validate_json(s)`], [`M.parse_raw(s)`],
      [`m.model_dump()` · `_json()`], [`m.dict()` · `m.json()`],
      [`@field_validator` + `@classmethod`], [`@validator`],
      [`@model_validator(mode="after")`], [`@root_validator`],
      [`model_config = ConfigDict(...)`], [`class Config:`],
      [`M.model_json_schema()`], [`M.schema()`],
    )
    #v(2pt)
    Constraints: `Field(ge=, le=, gt=, lt=, min_length=, max_length=, pattern=)`. Default (lax) mode *coerces* `"2010"` → `2010`; `ConfigDict(strict=True)` rejects it.
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 3
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([10 · Worked example: score a 6-row file], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
```text
title,year,rating,boxoffice
Inception,2010,8.8,$292576195
Avatar,2009,7.9,$2923706026
The Room,2003,3.9,N/A
Inception,2010,8.8,$292576195
Tenet,N/A,7.3,$363656624
Unknown,2099,15.0,$0
```
    #table(columns: (1fr, 1.1fr),
      [Check], [Result],
      [Completeness of `year`], [5/6 present = 83%],
      [Completeness of `boxoffice`], [5/6 = 83% (`N/A` = missing)],
      [Uniqueness (exact rows)], [1 duplicate → 5/6 = 83%],
      [`rating` ∈ [0, 10]], [5/6 = 83% (15.0 fails)],
      [`year` ∈ [1888, 2030]], [4/5 non-null = 80% (2099)],
      [Rows fully valid (after de-dup)], [3/5 = *60%*],
    )
    #v(2pt)
    The trap: `df.dropna()` keeps 4 rows, including the duplicate and the impossible `Unknown, 2099, 15.0` row, because those cells are *non-null but invalid*. Null checks are not validation. Also, `$0` box office is probably a sentinel for "unknown": ask the data owner.
  ]

  #section-title([11 · Validate a batch, quarantine failures], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import json, logging
good, bad = [], []
for i, raw in enumerate(rows):
    try:
        m = Movie.model_validate(raw)
        good.append(m.model_dump())
    except ValidationError as e:
        bad.append({"row": i, "raw": raw,
                    "errors": e.errors()})
logging.info("valid %d / %d",
             len(good), len(rows))
json.dump(bad, open("quarantine.json", "w"),
          default=str)
assert len(good) / len(rows) > 0.95, \
    "too many invalid rows: check the source"
```
  ]

  #section-title([12 · JSON Schema: the cross-language contract], accent: palette.teal)
  #card(accent: palette.teal)[
```python
from jsonschema import validate
schema = {"type": "object",
  "required": ["title", "year"],
  "properties": {
    "title": {"type": "string",
              "minLength": 1},
    "year": {"type": "integer",
             "minimum": 1888}}}
validate(instance=movie, schema=schema)
# raises jsonschema.ValidationError
```
    #tiny-note[No type coercion: `"2010"` fails `"integer"`. Use JSON Schema when non-Python services share the contract; `Movie.model_json_schema()` exports one from Pydantic.]
  ]
],
[
  #section-title([13 · Decision guide], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, 1fr),
      [Situation], [Reach for],
      [first look at an unknown file], [`file`, `wc -l`, `head`, `csvlook`],
      [quick column statistics], [`csvstat` or `df.describe()`],
      [one-off question on JSON], [`jq`],
      [SQL-style question on a CSV], [`csvsql --query`],
      [checks inside a Python pipeline], [Pydantic model at the boundary],
      [schema shared with other languages], [JSON Schema],
      [a few bad rows in a big batch], [quarantine + log, keep going],
      [bad rows above a threshold], [fail fast: stop the pipeline],
      [missing value], [keep `None`/`NaN`; impute *later*, explicitly],
      [garbled accents], [re-read with the right `encoding=`],
    )
  ]

  #section-title([14 · Encoding and CSV edge cases], accent: palette.amber)
  #card(accent: palette.amber)[
```bash
file --mime-encoding f.csv  # iso-8859-1?
iconv -f latin1 -t utf-8 f.csv > f8.csv
```
    `pd.read_csv(f, encoding="latin-1")` for old files; `"utf-8-sig"` strips an Excel BOM. Mojibake such as `AmÃ©lie` means UTF-8 bytes were decoded as Latin-1. Windows line endings (`\r\n`) leave a stray `\r` on the last column; quoted fields may contain commas *and* newlines, so always use a real CSV parser.
  ]

  #section-title([15 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[`rating = d.get("rating", 0)`: is 0 a real rating or "missing"? Keep `None` explicit.] \
    #pitfall[`if value:` treats `0`, `""` and `None` alike. Test `is None`.] \
    #pitfall[`try: ... except: pass` while parsing: silent data loss.] \
    #pitfall[Checking types only: `year = -500` is a valid `int`. Check ranges too.] \
    #pitfall[Comparing raw strings: `"Active "`, `"active"`. Normalise with `.strip().lower()` first.] \
    #pitfall[Pydantic v1 code (`@validator`, `.dict()`) copied from old tutorials.] \
    #check[Unit-test validators at the boundaries: 1887, 1888, 2030, 2031, `"2010"`, `None`.]
  ]

  #section-title([16 · Self-check], accent: palette.purple)
  #card(accent: palette.purple)[
    + #qa([Why must `sort` come before `uniq -c`?], [`uniq` only collapses adjacent identical lines.])
    + #qa([`Movie(year="2010")` succeeds. Bug or feature?], [Feature: lax mode coerces; use `strict=True` to forbid.])
    + #qa([Name two kinds of duplicate that `df.duplicated()` misses.], [Same key with different values; fuzzy variants.])
    + #qa([In §10, why is the valid-row rate 60% and not 83%?], [Row-level validity needs *every* field valid at once.])
    + #qa([Validation vs cleaning: which one may modify data?], [Only cleaning; validation just reports.])
  ]
],
)
