"""Markup, which the normaliser never reads out: SSML, HTML and XML tags, comments and declarations, and Markdown code
(fenced blocks and inline spans) and heading markers. It is kept byte for byte and the text between is normalised
piece by piece (docs/normaliser.md §2, "Markup").

A tag is markup when it is a closing tag (`</p>`), a self-closing one (`<break time="500ms"/>`), an opening tag with
attributes written `name="value"` (`<say-as interpret-as="characters">`), or an opening tag without attributes whose
name is a known SSML or HTML element (`<speak>`, `<b>`). So maths keeps its signs ("x < 10 and y > 2", "a<b and c>d")
and a placeholder in angle brackets ("<your name>") is text. Every pattern is bounded or stops at the next "<", so
finding markup is linear in the text's length.
"""

from __future__ import annotations

import html
import re

__all__ = ["decode_entities", "split"]

_NAME = r"[A-Za-z][\w.-]{0,40}(?::[A-Za-z][\w.-]{0,40})?"
_VALUE = r"(?:\"[^\"<>]{0,500}\"|'[^'<>]{0,500}'|[^\s\"'<>=`]{1,200})"
_TAG = re.compile(rf"<(?P<close>/)?(?P<name>{_NAME})(?P<attrs>(?:\s+{_NAME}\s*=\s*{_VALUE}){{0,30}})\s*(?P<self>/)?>")
_OTHER = re.compile(
    r"<!--[^<]*?-->|<![A-Za-z][^<>]{0,500}>|<\?[A-Za-z][^<>]{0,500}\?>|<[A-Za-z][\w-]{0,30}=[^\s<>=]{1,100}>"
)
"""Comments, declarations, processing instructions and engine-style tags ("<pitch=-.3>", "<speed=1.2>")."""
_INTERPRETED = re.compile(r"<(say-as|sub|phoneme)\b[^<>]{0,500}>[^<]{0,500}</\1\s*>")
"""SSML elements whose content the speech engine reads its own way (`interpret-as`, an alias, a pronunciation): the
whole element is kept, its content too (2026-11-20)."""
_FENCE = re.compile(r"^(?:```|~~~)[^\n]*\n.*?^(?:```|~~~)[ \t]*$", re.MULTILINE | re.DOTALL)
_INLINE_CODE = re.compile(r"(?<!`)`[^`\n]{1,200}`(?!`)")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}(?=[ \t])", re.MULTILINE)
_START = re.compile("[<`~#\ufdd0\ufdd1]")
_PRIVATE = re.compile("[\ufdd0\ufdd1]+")
"""The two noncharacters `frozen` marks a rule's pending words with: kept as written if the text holds them."""

# fmt: off
KNOWN = frozenset({
    # SSML 1.1 and common vendor elements
    "speak", "break", "prosody", "emphasis", "say-as", "sub", "phoneme", "voice", "audio", "p", "s", "mark", "lang",
    "lexicon", "lookup", "token", "w", "desc", "meta", "metadata", "par", "seq", "media", "paragraph", "sentence",
    # HTML
    "a", "abbr", "address", "article", "aside", "b", "bdi", "bdo", "blockquote", "body", "br", "button", "caption",
    "center", "cite", "code", "dd", "del", "details", "dfn", "div", "dl", "dt", "em", "figcaption", "figure", "font",
    "footer", "h1", "h2", "h3", "h4", "h5", "h6", "head", "header", "hr", "html", "i", "img", "ins", "kbd", "label",
    "li", "main", "nav", "ol", "pre", "q", "samp", "section", "small", "span", "strong", "summary", "sup", "table",
    "tbody", "td", "tfoot", "th", "thead", "time", "title", "tr", "u", "ul", "var",
})
# fmt: on


def _is_tag(match: re.Match[str]) -> bool:
    if match["close"] or match["self"] or match["attrs"] or ":" in match["name"]:
        return not (match["close"] and match["attrs"])  # "</p class=x>" is not a tag
    return match["name"].lower() in KNOWN


def spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every piece of markup in `text`, in order, never overlapping."""
    if not _START.search(text):
        return []
    found: list[tuple[int, int]] = []
    found += [m.span() for m in _FENCE.finditer(text)]
    if "<" in text:
        found += [m.span() for m in _INTERPRETED.finditer(text)]
        found += [m.span() for m in _TAG.finditer(text) if _is_tag(m)]
        found += [m.span() for m in _OTHER.finditer(text)]
    if "`" in text:
        found += [m.span() for m in _INLINE_CODE.finditer(text)]
    if "#" in text:
        found += [m.span() for m in _HEADING.finditer(text)]
    found += [m.span() for m in _PRIVATE.finditer(text)]
    found.sort(key=lambda span: (span[0], -span[1]))  # the longest of spans at one start: a whole element first
    out: list[tuple[int, int]] = []
    for start, end in found:
        if out and start < out[-1][1]:
            continue  # inside a fenced block or a tag already taken
        out.append((start, end))
    return out


def split(text: str) -> list[tuple[str, bool]]:
    """`text` as (piece, is_markup) in order; the pieces join back to `text`. One (text, False) when there is none."""
    found = spans(text)
    if not found:
        return [(text, False)]
    out: list[tuple[str, bool]] = []
    cursor = 0
    for start, end in found:
        if start > cursor:
            out.append((text[cursor:start], False))
        out.append((text[start:end], True))
        cursor = end
    if cursor < len(text):
        out.append((text[cursor:], False))
    return out


_ENTITY = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]{1,31}|#\d{1,7}|#[xX][0-9a-fA-F]{1,6});")


def decode_entities(text: str) -> str:
    """The HTML entities and numeric character references a scraped or SSML text carries ("Fish &amp; Chips" -> "Fish
    & Chips", "&pound;5" -> "£5"), so that they are read as what they stand for, not as "and amp". An unknown name
    ("&foo;") is left as written."""
    if "&" not in text:
        return text
    return _ENTITY.sub(lambda m: html.unescape(m[0]), text)
