#import "common.typ": *
#show: setup.with(week: 1, topic: "Data Collection")

// Local override: keep each section title on the same page as its card.
#let _section-title = section-title
#let section-title(title, accent: palette.navy) = block(sticky: true, _section-title(title, accent: accent))

// Local helper: self-check question with a short answer hint.
#let qa(q, a) = [#q #h(2pt) #text(size: 8.4pt, fill: palette.muted)[→ #a]]

#sheet-title(1, [Data Collection: APIs, HTTP and Scraping], subtitle: [Get data out of other people's servers with curl, Python `requests` and BeautifulSoup, politely and reproducibly.], part: "data")
#banner[Look for a dataset first, then an official API, and scrape only as a last resort. Whatever you use, save the raw responses and stay within the rate limits.]

#v(3pt)
// ---------------------------------------------------------------- page 1
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([1 · Where does the data come from?], accent: palette.teal)
  #card(accent: palette.teal)[
    Ask these questions *in order* and stop at the first "yes":
    + *Ready-made dataset?* Kaggle, UCI, Hugging Face, government portals → download it.
    + *Official API?* (OMDb, TMDb, GitHub, …) → structured JSON, documented, legal.
    + *Public web page?* Check `robots.txt` and the Terms of Service → scrape politely.
    + *None of these?* Collect manually, partner with the data owner, or reframe the problem.
    #tiny-note[Real projects mix them: e.g. metadata from an API plus reviews scraped from a page.]
  ]

  #section-title([2 · HTTP in one card], accent: palette.blue)
  #card(accent: palette.blue)[
    A *request* = method + URL + headers + optional body. A *response* = status code + headers + body (JSON, HTML, CSV, …). HTTP is *stateless*: every request carries everything the server needs, including your key.
    #v(3pt)
    #table(columns: (auto, auto, auto, 1fr), align: center,
      [scheme], [host], [path], [query string],
      [`https://`], [`www.omdbapi.com`], [`/`], [`?t=Inception&y=2010`],
    )
    #v(2pt)
    #cmd-table(cols: (auto, 1fr),
      [Method], [Use],
      [`GET`], [read data; parameters in the URL query string],
      [`POST`], [send/create data; payload in the body],
      [`PUT`/`PATCH`/`DELETE`], [replace / modify / remove],
    )
    #v(2pt)
    #cmd-table(cols: (auto, 1fr),
      [Header], [Purpose],
      [`Content-Type`], [format of the body you send],
      [`Accept`], [format you want back],
      [`Authorization`], [`Bearer <token>` (OAuth-style)],
      [`User-Agent`], [who is calling; be honest],
    )
    #tiny-note[Keys travel in the URL (`?apikey=KEY`, OMDb) or a header (`X-API-Key`, `Authorization`). URLs end up in logs, so prefer a header when offered.]
  ]

  #section-title([3 · Status codes: 4xx = your fault, 5xx = theirs], accent: palette.red)
  #card(accent: palette.red, inset: 5pt)[
    #cmd-table(cols: (auto, 1fr),
      [Code], [Meaning → what your script should do],
      [`200` / `201`], [OK / Created → parse the body],
      [`301` / `302`], [redirect → follow it (curl: `-L`)],
      [`400`], [malformed request → fix your code],
      [`401` / `403`], [bad key / forbidden → fix credentials],
      [`404`], [wrong URL or ID → log it and skip],
      [`429`], [rate-limited → wait `Retry-After`, retry],
      [`5xx`], [server trouble → retry with backoff],
    )
  ]
],
[
  #section-title([4 · curl: test an endpoint from the terminal], accent: palette.teal)
  #card(accent: palette.teal, inset: 5pt)[
    #cmd-table(cols: (auto, 1fr),
      [Flag], [Meaning],
      [`-X POST`], [HTTP method (GET is the default)],
      [`-H "K: V"`], [add a request header],
      [`-d '...'`], [request body (JSON or `key=value` form)],
      [`-G`], [send the `-d` pairs as a URL query (GET)],
      [`-F "f=@x.txt"`], [multipart file upload; `@` reads a file],
      [`-o out.json`], [write the body to a file],
      [`-s` · `-v` · `-I`], [silent · verbose (`>` sent, `<` received) · headers only],
      [`-L` · `-f`], [follow redirects · exit ≠ 0 on HTTP errors],
      [`--max-time 10`], [timeout in seconds],
    )
```bash
API=https://nipun-api-testing.hf.space
# Quote URLs containing ? or & (else the
# shell interprets them)
curl -s "$API/greet?name=Alice"

# -G turns the -d pairs into ?t=...&apikey=...
curl -s -G "https://www.omdbapi.com/" \
  -d "t=Inception" \
  -d "apikey=$OMDB_API_KEY" | jq .

# POST a JSON body
curl -X POST "$API/items" \
  -H "Content-Type: application/json" \
  -d '{"name": "Laptop", "price": 999.99}'
```
    #tiny-note[Workflow: DevTools → Network → right-click a request → *Copy as cURL* → replay and tweak it in the terminal → port it to Python `requests` once it works.]
  ]

  #section-title([5 · jq: slice JSON on the command line], accent: palette.amber)
  #card(accent: palette.amber, inset: 5pt)[
    #cmd-table(cols: (1.5fr, 1fr),
      [Filter (input: `{"items": [...]}`)], [Result],
      [`jq .`], [pretty-print],
      [`jq '.items[0]'`], [first array element],
      [`jq '.items[].name'`], [a field from every element],
      [`jq -r '.items[].name'`], [raw strings (no quotes)],
      [`jq '.items | length'`], [count elements],
      [`jq '.items[] | {n: .name}'`], [reshape each element],
      [`jq '.items[] | select(.price > 1)'`], [keep matching elements],
    )
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 2
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([6 · requests: the robust fetch], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import os, time, requests
from dotenv import load_dotenv
# pip install requests python-dotenv

load_dotenv()   # reads .env (git-ignored)
API_KEY = os.environ["OMDB_API_KEY"]
URL = "https://www.omdbapi.com/"

def fetch(params, retries=5):
    for attempt in range(retries):
        r = requests.get(URL, params=params,
                         timeout=10)
        if r.status_code == 429 or \
           r.status_code >= 500:
            ra = r.headers.get("Retry-After")
            if not (ra or "").isdigit():
                ra = 2 ** attempt  # 1, 2, 4
            time.sleep(int(ra))
            continue
        r.raise_for_status()  # other 4xx
        return r.json()
    raise RuntimeError(f"failed: {params}")

movie = fetch({"apikey": API_KEY,
               "t": "Inception"})
if movie.get("Response") == "True":
    print(movie["Title"], movie["Year"])
else:
    print("API error:", movie.get("Error"))
```
    #cmd-table(cols: (1fr, 1fr),
      [Call / attribute], [What it does],
      [`get(url, params=d)`], [URL-encodes the query],
      [`post(url, json=d)`], [JSON body + header],
      [`post(url, data=d)`], [HTML-form body],
      [`post(url, files=f)`], [file upload],
      [`timeout=10`], [*always* (default: ∞)],
      [`r.status_code` · `r.ok`], [code · code < 400],
      [`r.json()` · `r.text`], [parsed JSON · string],
      [`r.raise_for_status()`], [4xx/5xx → `HTTPError`],
      [`requests.Session()`], [reuses connections],
    )
    #tiny-note[OMDb answers HTTP 200 even when a movie is not found. Check `"Response" == "True"` too: HTTP success ≠ API success.]
  ]

  #section-title([7 · Secrets: keys never go in code], accent: palette.red)
  #card(accent: palette.red)[
```bash
echo 'OMDB_API_KEY=abc123' >> .env
echo '.env' >> .gitignore  # before commit 1
export OMDB_API_KEY=abc123  # or: shell only
```
    #tiny-note[`os.environ["KEY"]` fails loudly (`KeyError`) when the key is missing; `os.environ.get("KEY")` silently gives `None` and fails later, confusingly.]
    #check[Code reads `os.environ[...]`; `.env` is git-ignored; a `.env.example` with dummy values is committed for teammates.] \
    #pitfall[`API_KEY = "abc123"` in a pushed notebook. Bots scan GitHub within minutes: revoke the key at once.]
  ]
],
[
  #section-title([8 · Scraping with BeautifulSoup], accent: palette.teal)
  #card(accent: palette.teal)[
```python
import requests
from bs4 import BeautifulSoup
# pip install beautifulsoup4

UA = {"User-Agent": "CS203-bot/1.0"}
url = ("https://nipunbatra.github.io/"
       "stt-ai-teaching/html/"
       "sample-movie-website.html")
r = requests.get(url, headers=UA, timeout=10)
r.raise_for_status()
soup = BeautifulSoup(r.text, "html.parser")

def text(card, css):     # None-safe getter
    el = card.select_one(css)
    return el.get_text(strip=True) if el \
           else None

movies = [{"title": text(c, ".title"),
           "year": text(c, ".year"),
           "rating": text(c, ".rating")}
          for c in soup.select(".movie-card")]
```
    #cmd-table(cols: (1fr, 1fr),
      [CSS selector], [Matches],
      [`div` · `.movie` · `#main`], [tag · class · id],
      [`div.movie`], [`div` with class `movie`],
      [`.movie .title`], [`.title` anywhere inside],
      [`.movie > h2`], [direct child `h2` only],
      [`a[href^="/movies/"]`], [attribute starts with…],
    )
    #v(2pt)
    #cmd-table(cols: (1.1fr, 1fr),
      [BeautifulSoup call], [Returns],
      [`select_one(css)`], [first match or `None`],
      [`select(css)`], [list of all matches],
      [`find("h2", class_="t")`], [first match by tag + attrs],
      [`el.get_text(strip=True)`], [text, whitespace trimmed],
      [`el.get("href")`], [attribute, or `None`],
    )
    #tiny-note[BeautifulSoup sees only the HTML the server sent. If the data appears after JavaScript runs, find the JSON API behind the page (DevTools → Network → Fetch/XHR) or drive a browser with Playwright.]
  ]

  #section-title([9 · Scraping etiquette and the law], accent: palette.purple)
  #card(accent: palette.purple)[
```python
from urllib.robotparser import \
    RobotFileParser
rp = RobotFileParser(
    "https://example.com/robots.txt")
rp.read()
rp.can_fetch("CS203-bot/1.0",
             "https://example.com/movies/1")
```
    #check[Read `robots.txt` *and* the ToS (it may forbid storing or sharing the data).] \
    #check[About 1 request/s; honour `Retry-After`; cache pages.] \
    #check[Honest `User-Agent`; collect only what you need (personal data brings privacy duties).] \
    #pitfall[Logging in, solving CAPTCHAs or rotating IPs to get past a block. If blocked, stop and ask the owner.]
  ]
],
)

#pagebreak(weak: true)
// ---------------------------------------------------------------- page 3
#grid(columns: (1fr, 1fr), gutter: 6mm,
[
  #section-title([10 · Worked example: plan the crawl], accent: palette.green)
  #card(accent: palette.green, fill: soft(palette.green, amount: 96%))[
    *Goal:* metadata for $N = 2500$ movies from OMDb's free tier (1,000 requests/day), sleeping 1 s between calls.
    #v(2pt)
    #table(columns: (auto, 1fr),
      [Quantity], [Calculation],
      [Days needed], [$ceil(2500 \/ 1000) = 3$ days (1000 + 1000 + 500)],
      [Sleep per full day], [$1000 times 1 "s" approx 16.7$ min],
      [Backoff after a 429], [$1+2+4+8+16 = 31$ s of waiting over 5 retries],
      [Raw storage], [$approx 1 "KB" times 2500 approx 2.5$ MB: keep all of it],
    )
    #v(2pt)
    So the script must *resume*: skip any ID whose raw JSON is already on disk (a checkpoint). A crash on day 2 then costs nothing.
  ]

  #section-title([11 · The collection pipeline], accent: palette.blue)
  #card(accent: palette.blue)[
```python
import json, time, pathlib
import pandas as pd

RAW = pathlib.Path("raw")
RAW.mkdir(exist_ok=True)

for imdb_id in ids:      # "tt1375666", ...
    f = RAW / f"{imdb_id}.json"
    if f.exists():       # checkpoint
        continue
    data = fetch({"apikey": API_KEY,
                  "i": imdb_id})
    f.write_text(json.dumps(data))
    time.sleep(1)        # be polite

rows = [json.loads(p.read_text())
        for p in RAW.glob("*.json")]
ok = [r for r in rows
      if r.get("Response") == "True"]
cols = ["Title", "Year", "Genre",
        "Director", "imdbRating", "imdbVotes"]
df = pd.DataFrame(ok)[cols]
df.to_csv("movies_raw.csv", index=False)
```
    #tiny-note[Stages: *raw JSON on disk → extracted table → cleaned table* (Week 2). Each stage reruns without touching the API.]
  ]

  #section-title([12 · JSON gotchas from real APIs], accent: palette.red)
  #card(accent: palette.red)[
```python
d = {"Year": "2010", "BoxOffice": None}
int(d["Year"])     # numbers come as strings
d["Director"]      # KeyError: key missing
d.get("Director", "Unknown")  # safe default
bool(d["BoxOffice"])  # False: None, "", 0
```
    #tiny-note[A *missing* key, `null` and `""` (or `"N/A"`) are different things; decide what each means. Week 2 validates them. Other formats: CSV (`pd.read_csv`), XML (`xml.etree`), HTML (BeautifulSoup), Protobuf (binary, gRPC).]
  ]
],
[
  #section-title([13 · Decision guide], accent: palette.navy)
  #card(accent: palette.navy, inset: 5pt)[
    #table(columns: (1fr, 1.1fr),
      [If you need to…], [use],
      [poke at one endpoint, debug headers], [`curl -v`, DevTools Network tab],
      [loop over 1,000 IDs, handle errors, save], [Python `requests`],
      [find the API behind a web page], [DevTools → Network → Fetch/XHR],
      [fields from static HTML], [BeautifulSoup + CSS selectors],
      [data rendered by JavaScript], [the JSON API behind it, else Playwright],
      [send a JSON payload], [`json=` (curl: `-H` + `-d`)],
      [submit an HTML-style form], [`data=` (curl: `-d k=v`)],
      [upload a file], [`files=` (curl: `-F f=@x`)],
      [many calls to one host], [`requests.Session()`],
    )
  ]

  #section-title([14 · Common pitfalls], accent: palette.red)
  #card(accent: palette.red)[
    #pitfall[No `timeout=`: one dead server hangs the whole loop forever.] \
    #pitfall[Building URLs by string concatenation: `"?t=" + title` breaks on spaces and `&`. Use `params=`.] \
    #pitfall[Saving only the extracted fields. When you later need `"Runtime"` you must re-crawl. Save raw JSON/HTML.] \
    #pitfall[A tight loop with no `sleep`: you collect 429s or an IP ban.] \
    #pitfall[`except: pass` around requests: failures vanish silently. Log the URL and the error.] \
    #pitfall[Selectors used without `None` checks: one odd page crashes the run.] \
    #pitfall[Retrying a 401/403/404 forever. These will not fix themselves.] \
    #check[Every fetch has: status check, API-level check, `timeout`, backoff, raw cache, log line.]
  ]

  #section-title([15 · Self-check], accent: palette.purple)
  #card(accent: palette.purple)[
    + #qa([A request returns `403`. Should your loop retry it?], [No: a permission problem; retry only 429 and 5xx.])
    + #qa([`json=` vs `data=` in `requests.post`?], [JSON body vs HTML-form body; different `Content-Type`.])
    + #qa([OMDb returns 200 with `{"Response": "False"}`. Success?], [HTTP yes, API no. Check both levels.])
    + #qa([Backoff waits 1 s and doubles each time. Total wait after 3 failed attempts?], [$1+2+4 = 7$ s.])
    + #qa([Your key is in a pushed notebook. First action?], [Revoke/rotate the key; then remove it from code.])
    + #qa([The page's movie list is empty in `r.text` but visible in the browser. Why?], [It is filled in by JavaScript; find the JSON call in DevTools.])
  ]
],
)
