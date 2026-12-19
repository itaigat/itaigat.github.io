#!/usr/bin/env python3
"""Generate index.html from index_template.html and publications.json using Python stdlib."""

from html import escape
from itertools import groupby
import json
from pathlib import Path
from urllib.parse import urlparse

PLACEHOLDER = "<!-- PUBLICATIONS -->"


def _validate_https_url(url: str) -> str:
    if any(ch.isspace() for ch in url):
        raise ValueError(f"Whitespace in link rejected: {url!r}")
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError(f"Unsafe or non-HTTPS link rejected: {url!r}")
    return url


def _format_authors(authors: str) -> str:
    return escape(authors, quote=True).replace("Itai Gat", "<u>Itai Gat</u>")


def _validate_paper(paper: dict) -> None:
    for field in ("title", "authors", "year", "links"):
        if field not in paper:
            raise ValueError(f"Missing required field {field!r} in paper: {paper!r}")
    if "bib" in paper:
        bib = paper["bib"]
        if bib.count("{") != bib.count("}"):
            raise ValueError(f"Unbalanced braces in BibTeX for {paper['title']!r}")


def _render_paper(paper: dict) -> str:
    _validate_paper(paper)
    title = escape(paper["title"], quote=True)
    authors = _format_authors(paper["authors"])
    venue = paper.get("venue")
    venue_html = f" <em>{escape(venue, quote=True)}</em>" if venue else ""

    link_items = [
        f'<a href="{escape(_validate_https_url(url), quote=True)}" '
        f'target="_blank" rel="noopener noreferrer">{escape(label, quote=True)}</a>'
        for label, url in paper["links"].items()
    ]

    bib = paper.get("bib")
    if bib:
        bib_html = (
            '<details class="bibtex">'
            "<summary>BibTeX</summary>"
            f"<pre>{escape(bib.strip(), quote=True)}</pre>"
            "</details>"
        )
        prefix = ", ".join(link_items) + (", " if link_items else "")
        links_html = f"[ {prefix}{bib_html}"
    else:
        links_html = f'[ {", ".join(link_items)} ]' if link_items else ""

    lines = [
        '      <li class="paper">',
        f'        <p class="paper-citation"><b>{title}</b>. {authors}.{venue_html}</p>',
    ]
    if links_html:
        lines.append(f'        <div class="paper-links">{links_html}</div>')
    lines.append("      </li>")
    return "\n".join(lines)


def _render_publications(papers: list[dict]) -> str:
    blocks = []
    index = 1
    for year, group in groupby(papers, key=lambda p: p["year"]):
        year_papers = list(group)
        blocks.append(f"    <h3>{escape(str(year), quote=True)}</h3>")
        blocks.append(f'    <ol class="papers" start="{index}">')
        for paper in year_papers:
            blocks.append(_render_paper(paper))
        blocks.append("    </ol>")
        index += len(year_papers)
    return "\n".join(blocks)


def build_site() -> None:
    base_dir = Path(__file__).resolve().parent
    template = (base_dir / "index_template.html").read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise ValueError(f"Placeholder {PLACEHOLDER!r} not found in index_template.html")

    papers = json.loads((base_dir / "publications.json").read_text(encoding="utf-8"))
    rendered = template.replace(PLACEHOLDER, _render_publications(papers), 1)
    (base_dir / "index.html").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    build_site()
