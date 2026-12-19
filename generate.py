#!/usr/bin/env python3
"""Generate index.html from index_template.html, css/main.css, and publications.json using Python stdlib."""

import base64
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
from urllib.parse import urlparse

PUBS_PLACEHOLDER = "<!-- PUBLICATIONS -->"
STYLE_PLACEHOLDER = "<!-- INLINE_STYLE -->"
CSP_HASH_PLACEHOLDER = "<!-- CSP_STYLE_HASH -->"
EAGER_YEAR_GROUPS = 2  # Render top 2 years eagerly; defer layout/paint for older years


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


def _minify_css(css: str) -> str:
    """Minify CSS while preserving quoted string literals (e.g. content: \" ]\")."""
    strings: list[str] = []

    def _stash(match: re.Match) -> str:
        strings.append(match.group(0))
        return f"__CSS_STR_{len(strings) - 1}__"

    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    css = re.sub(r"""(['"])(?:\\.|(?!\1).)*\1""", _stash, css)
    css = re.sub(r"\s+", " ", css)
    css = re.sub(r"\s*([{}:;,>])\s*", r"\1", css)
    css = css.replace(";}", "}").strip()
    # Restore space after 'and' in @media queries if needed (e.g. @media screen and (...))
    css = re.sub(r"\band\(", "and (", css)
    for i, s in enumerate(strings):
        css = css.replace(f"__CSS_STR_{i}__", s)
    return css


def _inline_css(base_dir: Path) -> tuple[str, str]:
    raw_css = (base_dir / "css" / "main.css").read_text(encoding="utf-8")
    # Adjust relative font paths from css/main.css to root index.html
    root_css = raw_css.replace("url('../fonts/", "url('fonts/")
    minified = _minify_css(root_css)
    digest = hashlib.sha256(minified.encode("utf-8")).digest()
    csp_hash = "sha256-" + base64.b64encode(digest).decode("ascii")
    return minified, csp_hash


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

    parts = [
        '<li class="paper">',
        f'<p class="paper-citation"><b>{title}</b>. {authors}.{venue_html}</p>',
    ]
    if links_html:
        parts.append(f'<div class="paper-links">{links_html}</div>')
    parts.append("</li>")
    return "".join(parts)


def _render_publications(papers: list[dict]) -> str:
    blocks = []
    index = 1
    for group_idx, (year, group) in enumerate(groupby(papers, key=lambda p: p["year"])):
        year_papers = list(group)
        cls = "year-group" if group_idx < EAGER_YEAR_GROUPS else "year-group year-group--deferred"
        items = "\n".join(_render_paper(p) for p in year_papers)
        blocks.append(
            f'<div class="{cls}">'
            f"<h3>{escape(str(year), quote=True)}</h3>"
            f'<ol class="papers" start="{index}">\n{items}\n</ol>'
            "</div>"
        )
        index += len(year_papers)
    return "\n".join(blocks)


def build_site() -> None:
    base_dir = Path(__file__).resolve().parent
    template = (base_dir / "index_template.html").read_text(encoding="utf-8")
    for marker in (PUBS_PLACEHOLDER, STYLE_PLACEHOLDER, CSP_HASH_PLACEHOLDER):
        if marker not in template:
            raise ValueError(f"Placeholder {marker!r} not found in index_template.html")

    css_min, csp_hash = _inline_css(base_dir)
    papers = json.loads((base_dir / "publications.json").read_text(encoding="utf-8"))

    rendered = (
        template
        .replace(CSP_HASH_PLACEHOLDER, csp_hash, 1)
        .replace(STYLE_PLACEHOLDER, f"<style>{css_min}</style>", 1)
        .replace(PUBS_PLACEHOLDER, _render_publications(papers), 1)
    )
    (base_dir / "index.html").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    build_site()
