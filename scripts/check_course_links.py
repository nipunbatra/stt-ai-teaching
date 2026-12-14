"""Run after Marp and Quarto to check the course index and lecture media."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Resources(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.paths = set()
        self.feed(page.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "a" and self.page.name == "index.html":
            attr = "href"
        elif tag in {"img", "source", "audio", "video", "image"}:
            attr = "src" if tag != "image" else "href"
        else:
            return
        url = urlsplit(dict(attrs).get(attr) or "")
        if url.path and not url.scheme and not url.netloc:
            self.paths.add(self.page.parent / unquote(url.path))


if __name__ == "__main__":
    paths = Resources(Path("index.html")).paths
    decks = {p for p in paths if p.parent == Path("html") and p.suffix == ".html"}
    if not decks:
        raise SystemExit("No lecture decks found in index.html")
    for deck in decks:
        if deck.is_file():
            paths.update(Resources(deck).paths)
    missing = sorted(str(p) for p in paths if not p.is_file() or not p.stat().st_size)
    if missing:
        raise SystemExit("Missing or empty course files\n" + "\n".join(missing))
    print(f"Verified {len(paths)} local files across the index and {len(decks)} decks.")
