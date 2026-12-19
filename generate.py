#!/usr/bin/env python3
"""Generate index.html from index_template.html, css/main.css, and publications.json using Python stdlib."""

from __future__ import annotations

import base64
import hashlib
from html import escape
from itertools import groupby
import json
from pathlib import Path
import re
from urllib.parse import urlparse

PUBS_PLACEHOLDER = "<!-- PUBLICATIONS -->"
YEAR_NAV_PLACEHOLDER = "<!-- YEAR_NAV -->"
STYLE_PLACEHOLDER = "<!-- INLINE_STYLE -->"
SCRIPT_PLACEHOLDER = "<!-- INLINE_SCRIPT -->"
FAVICON_PLACEHOLDER = "<!-- INLINE_FAVICON -->"
PORTRAIT_PLACEHOLDER = "<!-- INLINE_PORTRAIT -->"
CSP_STYLE_PLACEHOLDER = "<!-- CSP_STYLE_HASH -->"
CSP_SCRIPT_PLACEHOLDER = "<!-- CSP_SCRIPT_HASH -->"
EAGER_YEAR_GROUPS = 2  # Render top 2 years eagerly; defer layout/paint for older years

INLINE_JS = (
    "const tBtn=document.getElementById('tBtn');"
    "if(tBtn){tBtn.addEventListener('click',()=>{"
    "const dark=document.documentElement.getAttribute('data-theme')==='dark';"
    "document.documentElement.setAttribute('data-theme',dark?'':'dark');"
    "tBtn.setAttribute('aria-pressed',String(!dark));"
    "tBtn.textContent=dark?'\\u263e Dark':'\\u2600 Light';"
    "});}"
    "document.addEventListener('click',(e)=>{"
    "const btn=e.target.closest('.copy-bib');if(!btn)return;"
    "const pre=btn.closest('details')?.querySelector('pre');if(!pre)return;"
    "navigator.clipboard?.writeText(pre.textContent.trim()).then(()=>{"
    "const prev=btn.textContent;btn.textContent='Copied \\u2713';"
    "setTimeout(()=>{btn.textContent=prev;},1400);"
    "});"
    "});"
)


def _sha256_csp(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).digest()
    return "sha256-" + base64.b64encode(digest).decode("ascii")


def _validate_https_url(url: str) -> str:
    if any(ch.isspace() for ch in url):
        raise ValueError(f"Whitespace in link rejected: {url!r}")
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError(f"Unsafe or non-HTTPS link rejected: {url!r}")
    return url


def _format_authors(authors: str) -> str:
    return escape(authors, quote=True).replace("Itai Gat", "<u>Itai Gat</u>")


def _split_title_badge(raw_title: str) -> tuple[str, str | None]:
    match = re.search(r"\s*\((Oral|Spotlight)\)\s*$", raw_title)
    if match:
        return raw_title[: match.start()], match.group(1)
    return raw_title, None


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
    css = re.sub(r"\band\(", "and (", css)
    for i, s in enumerate(strings):
        css = css.replace(f"__CSS_STR_{i}__", s)
    return css


def _data_uri(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _inline_css(base_dir: Path) -> tuple[str, str]:
    raw_css = (base_dir / "css" / "main.css").read_text(encoding="utf-8")
    font_uri = _data_uri(base_dir / "fonts" / "cutive-mono.woff2", "font/woff2")
    inlined_css = raw_css.replace("url('../fonts/cutive-mono.woff2')", f"url('{font_uri}')")
    minified = _minify_css(inlined_css)
    return minified, _sha256_csp(minified)


def _inline_favicon(base_dir: Path) -> str:
    svg = (base_dir / "favicon.svg").read_text(encoding="utf-8").strip()
    return "data:image/svg+xml," + svg.replace("#", "%23").replace('"', "'")


def _render_paper(paper: dict) -> str:
    _validate_paper(paper)
    clean_title, badge = _split_title_badge(paper["title"])
    title = escape(clean_title, quote=True)
    badge_html = f' <span class="badge">{escape(badge, quote=True)}</span>' if badge else ""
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
            '<div class="bib-box">'
            '<button type="button" class="copy-bib">Copy</button>'
            f"<pre>{escape(bib.strip(), quote=True)}</pre>"
            "</div>"
            "</details>"
        )
        prefix = ", ".join(link_items) + (", " if link_items else "")
        links_html = f"[ {prefix}{bib_html}"
    else:
        links_html = f'[ {", ".join(link_items)} ]' if link_items else ""

    parts = [
        '<li class="paper">',
        f'<p class="paper-citation"><b>{title}</b>{badge_html}. {authors}.{venue_html}</p>',
    ]
    if links_html:
        parts.append(f'<div class="paper-links">{links_html}</div>')
    parts.append("</li>")
    return "".join(parts)


def _render_publications(papers: list[dict]) -> tuple[str, str]:
    blocks = []
    years = []
    index = 1
    for group_idx, (year, group) in enumerate(groupby(papers, key=lambda p: p["year"])):
        year_str = escape(str(year), quote=True)
        years.append(f'<a href="#y{year_str}">{year_str}</a>')
        year_papers = list(group)
        cls = "year-group" if group_idx < EAGER_YEAR_GROUPS else "year-group year-group--deferred"
        items = "\n".join(_render_paper(p) for p in year_papers)
        blocks.append(
            f'<div class="{cls}" id="y{year_str}">'
            f"<h3>{year_str}</h3>"
            f'<ol class="papers" start="{index}">\n{items}\n</ol>'
            "</div>"
        )
        index += len(year_papers)
    return "".join(years), "\n".join(blocks)


def build_site() -> None:
    base_dir = Path(__file__).resolve().parent
    template = (base_dir / "index_template.html").read_text(encoding="utf-8")
    for marker in (
        PUBS_PLACEHOLDER,
        YEAR_NAV_PLACEHOLDER,
        STYLE_PLACEHOLDER,
        SCRIPT_PLACEHOLDER,
        FAVICON_PLACEHOLDER,
        PORTRAIT_PLACEHOLDER,
        CSP_STYLE_PLACEHOLDER,
        CSP_SCRIPT_PLACEHOLDER,
    ):
        if marker not in template:
            raise ValueError(f"Placeholder {marker!r} not found in index_template.html")

    css_min, style_hash = _inline_css(base_dir)
    script_hash = _sha256_csp(INLINE_JS)
    favicon_uri = _inline_favicon(base_dir)
    portrait_uri = _data_uri(base_dir / "images" / "prof_pic.webp", "image/webp")
    papers = json.loads((base_dir / "publications.json").read_text(encoding="utf-8"))
    year_nav, pubs_html = _render_publications(papers)

    rendered = (
        template
        .replace(CSP_STYLE_PLACEHOLDER, style_hash, 1)
        .replace(CSP_SCRIPT_PLACEHOLDER, script_hash, 1)
        .replace(FAVICON_PLACEHOLDER, favicon_uri, 1)
        .replace(PORTRAIT_PLACEHOLDER, portrait_uri, 1)
        .replace(STYLE_PLACEHOLDER, f"<style>{css_min}</style>", 1)
        .replace(YEAR_NAV_PLACEHOLDER, year_nav, 1)
        .replace(PUBS_PLACEHOLDER, pubs_html, 1)
        .replace(SCRIPT_PLACEHOLDER, f"<script>{INLINE_JS}</script>", 1)
    )
    (base_dir / "index.html").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    build_site()
