"""Sequences read symbol by symbol: email addresses, web addresses, file names and paths, @handles and hashtags.

US convention (docs/normaliser.md §2): "." is "dot", "/" "slash", "-" "dash", "_" "underscore", "@" "at"; the
scheme ("https://") is not read; pieces that are not words ("www", "io", "js") are spelled out; digits are read one by
one in addresses and file names and as numbers in handles and hashtags.
"""

from __future__ import annotations

import re

from spero_tts.text.normalise.frozen import rx
from spero_tts.text.normalise.lexicon import lexicon
from spero_tts.text.normalise.numbers import cardinal, digits, year
from spero_tts.text.normalise.wordlist import is_word

__all__ = ["emails", "files", "handles_and_hashtags", "spell", "urls"]

_TLDS = (
    "com|org|net|edu|gov|mil|int|io|co|ai|app|dev|us|uk|ca|au|de|fr|es|it|nl|jp|in|info|biz|me|tv|ly|gg|xyz|tech|"
    "test|example|invalid|localhost|site|online|store|cloud|page|so|sh|fm|to|news|blog|shop"
)
_MORE_TLDS = (
    # the country codes, but those that are also common file extensions (md, pl, rs, py, ps, cc, ml, mk)
    "ac|ad|ae|af|ag|al|am|ao|aq|ar|as|at|aw|ax|az|ba|bb|bd|be|bf|bg|bh|bi|bj|bm|bn|bo|br|bs|bt|bw|by|bz|cd|cf|cg|ch|"
    "ci|ck|cl|cm|cn|cr|cu|cv|cw|cx|cy|cz|dj|dk|dm|do|dz|ec|ee|eg|er|et|eu|fi|fj|fk|fo|ga|gd|ge|gf|gh|gi|gl|gm|gn|gp|"
    "gq|gr|gs|gt|gu|gw|gy|hk|hm|hn|hr|ht|hu|id|ie|il|im|iq|ir|is|je|jm|jo|ke|kg|kh|ki|km|kn|kp|kr|kw|ky|kz|la|lb|lc|"
    "li|lk|lr|ls|lt|lu|lv|ma|mc|mg|mh|mm|mn|mo|mp|mq|mr|ms|mt|mu|mv|mw|mx|my|mz|na|nc|ne|nf|ng|ni|no|np|nr|nu|nz|om|"
    "pa|pe|pf|pg|ph|pk|pm|pn|pr|pt|pw|qa|re|ro|ru|rw|sa|sb|sc|sd|se|sg|si|sk|sl|sm|sn|sr|ss|st|sv|sx|sy|sz|tc|td|tf|"
    "tg|th|tj|tk|tl|tm|tn|tr|tt|tw|tz|ua|ug|uy|uz|va|vc|ve|vg|vi|vn|vu|wf|ws|ye|yt|za|zm|zw|"
    # common generic names
    "academy|agency|art|bank|bar|best|bike|bio|cafe|care|center|city|clinic|club|company|dental|design|digital|email|energy|events|"
    "finance|fun|games|global|guru|health|host|house|inc|ink|law|life|link|live|ltd|media|mobi|money|music|name|"
    "network|one|pro|pub|school|science|social|solutions|space|studio|systems|team|today|tools|top|travel|vip|"
    "website|wiki|work|works|world|zone|abc"
)
"""Further endings a bare address may have (2026-11-20: "example.sm" was left unread). Lower case only: a bare
"done.It" or "end.So" is a missing space, not an address."""
_VOWELS = set("aeiouyAEIOUY")
_SYMBOLS = {
    ".": "dot",
    "/": "slash",
    "\\": "backslash",
    "-": "dash",
    "_": "underscore",
    "+": "plus",
    "?": "question mark",
    "=": "equals",
    "&": "and",
    "#": "hash",
    "~": "tilde",
    "%": "percent",
    ":": "colon",
    "@": "at",
}
_RUNS = rx(r"[A-Za-z]+|\d+|.", re.DOTALL)
_TRAILING = ".,;:!?)]}'\"\u201d\u2019"


def _domain_word(piece: str) -> str | None:
    for entry in lexicon().domain_words:
        if entry.written == piece.lower():
            return entry.say
    return None


def spell(piece: str) -> str:
    """Letters one by one, in capitals: "tbt" -> "T B T"."""
    return " ".join(piece.upper())


def _letters(run: str, *, path: bool = False) -> str:
    """A run of letters inside an address: a word stays as written, a non-word is spelled ("xkcd" -> "X K C D"); in a
    path segment of hyphenated words an English word in lower case is never a domain's piece ("/contact-us" is
    "contact dash us", 2026-11-20)."""
    if path and run.islower() and is_word(run):
        return run
    known = _domain_word(run)
    if known is not None:
        return known
    entry = lexicon().acronym(run)
    if entry is not None and entry.say == "word":
        return run
    if len(run) == 1:
        return run.upper()
    if not (set(run) & _VOWELS) or (run.isupper() and len(run) <= 4):
        return spell(run)
    return run


def read_piece(piece: str, *, number_digits: bool = True, path: bool = False) -> str:
    """A host label, path segment or local part, read run by run: letters, digits and symbols."""
    known = _domain_word(piece)
    if known is not None:
        return known
    words = []
    hyphenated = path and "-" in piece  # "/contact-us": words joined by hyphens, read as words (2026-11-20)
    for run in _RUNS.findall(piece):
        if run.isalpha():
            words.append(_letters(run, path=hyphenated))
        elif run.isdecimal():
            words.append(digits(run) if number_digits else _handle_number(run))
        elif run in _SYMBOLS:
            words.append(_SYMBOLS[run])
        elif run.strip():
            words.append(run)
    return " ".join(words)


def _split_tail(span: str) -> tuple[str, str]:
    """Sentence punctuation after an address belongs to the sentence: "example.com." -> ("example.com", ".")."""
    core = span.rstrip(_TRAILING)
    # keep a closing bracket that has its opening one inside the address
    tail = span[len(core) :]
    while tail and tail[0] in ")]}" and core.count("(") > core.count(")"):
        core, tail = core + tail[0], tail[1:]
    return core, tail


# --- email addresses -------------------------------------------------------------------------------------------------

_EMAIL = rx(r"(?<![\w.+&-])([A-Za-z0-9][A-Za-z0-9._%+&-]{0,63})@((?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24})(?![\w@])")
"""Lengths bounded as in RFC 5321 (a local part of at most 64 characters), so a long run of address characters with no
"@" is not rescanned from every start (2026-11-20: 8,000 characters of "1%" took 90 ms here)."""


_SAID_ENDINGS = frozenset({
    "com", "org", "net", "edu", "gov", "mil", "info", "biz", "app", "dev", "shop", "blog",
    "health", "dental", "clinic", "care",
})  # fmt: skip


def _read_host(host: str) -> str:
    labels = host.split(".")
    words = [read_piece(label) for label in labels]
    if labels[-1].lower() in _SAID_ENDINGS:
        words[-1] = labels[-1].lower()  # "EXAMPLE.COM" ends in "dot com", not "dot C O M"
    return " dot ".join(words)


_AT_DOMAIN = rx(r"(?<![\w.@])@((?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24})(?![\w@])")


def emails(text: str) -> str:
    """ "jane.doe@example.com" -> "jane dot doe at example dot com"; a bare "@example.com" is "at example dot com"."""
    if "@" not in text:
        return text
    text = _EMAIL.sub(lambda m: f"{read_piece(m[1])} at {_read_host(m[2])}", text)
    return _AT_DOMAIN.sub(lambda m: f"at {_read_host(m[1])}", text)


# --- web addresses ---------------------------------------------------------------------------------------------------

_URL = rx(
    r"(?<![\w@./-])"
    r"(?P<scheme>(?:https?|ftp)://)?"
    r"(?P<host>(?:[A-Za-z0-9][A-Za-z0-9-]*\.)+(?:" + _TLDS + "|" + _MORE_TLDS + r")|localhost)"
    r"(?P<port>:\d{2,5})?"
    r"(?P<path>/[^\s]*)?"
    r"(?![\w-])",
    re.IGNORECASE,
)


def _read_path(path: str) -> str:
    words = []
    for part in re.split(r"(/)", path):
        if part == "/":
            words.append("slash")
        elif part:
            words.append(read_piece(part, path=True))
    return " ".join(words)


_BARE_TLDS = frozenset({
    "com", "org", "net", "edu", "gov", "mil", "int", "io", "co", "ai", "app", "dev", "uk", "ca", "au", "de", "fr", "es",
    "nl", "jp", "info", "biz", "tv", "ly", "gg", "xyz", "tech", "fm", "ch", "se", "dk", "nz", "za", "sg", "hk", "tw",
    "kr", "cn", "ru", "br", "mx", "cz", "ie", "eu", "test", "example", "invalid",
})  # fmt: skip
_BARE_TLDS |= frozenset(t for t in _MORE_TLDS.split("|") if len(t) == 2 and not is_word(t) and t not in {"st", "id"})
"""Endings a bare "name.tld" (no scheme, no "www.") may have: none is an English word (2026-11-20, precision before
recall: "I paid.my bad", "done.no rush", "work.so sorry", "Nice work.one more" are missing spaces, not addresses).
With a scheme or "www." every ending in `_TLDS` and `_MORE_TLDS` counts."""


_STRUCTURED_BARE_TLDS = frozenset({"health", "dental", "clinic", "care"})
"""Word-like TLDs allowed in bare addresses when a path, port, or subdomain confirms it is a URL
("smile.dental/book", "portal.myclinic.health"), never a missing space ("took.care")."""


def _url(match: re.Match[str]) -> str:
    scheme, host, port, path = match["scheme"], match["host"], match["port"] or "", match["path"] or ""
    bare = not scheme and not host.lower().startswith("www.") and host.lower() != "localhost"
    if bare and len(host.split(".")[-2]) < 2:
        return match[0]  # a bare "name.tld" needs a name of two or more characters ("example.com", not "e.g")
    tld_lower = host.rsplit(".", 1)[-1].lower()
    structured = bool(path) or bool(port) or host.count(".") >= 2
    if bare and tld_lower not in _BARE_TLDS and not (structured and tld_lower in _STRUCTURED_BARE_TLDS):
        return match[0]
    tld = host.rsplit(".", 1)[-1]
    if bare and tld[0].isupper() and tld[1:].islower():
        return match[0]  # "done.It", "end.So": a missing space, not an address ("EXAMPLE.COM" is still one)
    core, tail = _split_tail(host + port + path)
    host_part = core[: len(host)]
    rest = core[len(host) :]
    port_part = ""
    if rest.startswith(":"):
        port_digits = re.match(r":(\d+)", rest)
        assert port_digits is not None
        port_part = " colon " + digits(port_digits[1])
        rest = rest[port_digits.end() :]
    reading = _read_host(host_part) + port_part
    if rest:
        reading += " " + _read_path(rest)
    return reading + tail


_TLD_SET = frozenset(_TLDS.split("|"))
_MORE_TLD_SET = frozenset(_MORE_TLDS.split("|")) - _TLD_SET
_FILE_SCHEME = rx(r"\bfile://(?=/)")


def urls(text: str) -> str:
    """ "https://www.example.com/help" -> "W W W dot example dot com slash help" (the scheme is not read; "file://"
    before a path is dropped and the path is read by `files`)."""
    if "." not in text and "localhost" not in text:
        return text
    text = _FILE_SCHEME.sub("", text)
    text = _MARKDOWN_LINK.sub(lambda m: m[1], text)
    text = _ANGLED_URL.sub(lambda m: m[1], text)
    return _URL.sub(_url, text)


_MARKDOWN_LINK = rx(r"\[([^\]\n]{1,200})\]\((?:https?://|www\.|mailto:)[^\s()]{1,500}\)", holds=False)
"""A Markdown link, "[our hours](https://example.com/hours)": the link's text is read and its address is not, as a
person reading it aloud does (the fourth review, 2026-11-20)."""
_ANGLED_URL = rx(r"<((?:https?|ftp)://[^\s<>]{1,500}|www\.[^\s<>]{1,500})>", holds=False)
"""A web address in angle brackets, "<https://example.com/help>": the brackets are not read (2026-11-20: "more
than")."""


# --- file names and paths --------------------------------------------------------------------------------------------

_EXTENSIONS = (
    "txt|md|py|js|ts|tsx|jsx|json|yaml|yml|toml|ini|cfg|csv|tsv|pdf|html|htm|css|png|jpg|jpeg|gif|svg|webp|mp3|mp4|"
    "wav|flac|mov|zip|gz|tar|exe|sh|bat|ps1|docx|xlsx|xls|pptx|sql|db|rb|rs|java|kt|swift|cpp|ipynb|log|xml|pem"
)
_FILE = rx(r"(?<![\w./@-])((?:[A-Za-z0-9_-]{2,}\.)+(?:" + _EXTENSIONS + r"))(?![\w-])")
"""A file name: a stem of two or more characters, so "D.C." and "M.D." are not files."""
_DOTFILE = rx(
    r"(?<![\w./])(\.(?:env|gitignore|gitattributes|gitmodules|gitconfig|npmrc|yarnrc|nvmrc|bashrc|zshrc|bash_profile|"
    r"profile|vimrc|htaccess|editorconfig|prettierrc|eslintrc|babelrc|dockerignore|ssh|config|cache|venv|github|vscode|"
    r"idea|DS_Store|well-known|[a-z]+rc)(?:\.[A-Za-z][\w-]*)*)(?![\w-])"
)
"""A dotfile by its name ("." before a word is otherwise a missing space or a stop: 2026-11-20)."""
_UNIX_PATH = rx(r"(?<![\w/.])((?:~|\.{1,2})/(?:[\w.-]+/)*[\w.-]*|/(?:[\w.-]+/)+[\w.-]*)")
"""A path from "~/", "./", "../" or with two segments or more ("/usr/bin"); "/two" alone is not one (2026-11-20)."""
_WINDOWS_PATH = rx(r"(?<![\w])([A-Z]):\\((?:[\w.-]+\\)*(?:[\w-]+(?:\.[\w-]+)*)?)")
"""(A full stop at the path's end is the sentence's, "C:\\Users\\Ann\\Desktop.": not "Desktop dot"; the third
review, 2026-11-20.)"""


def _read_file(name: str) -> str:
    pieces = name.split(".")
    words = []
    for i, piece in enumerate(pieces):
        if i:
            words.append("dot")
        if piece:
            words.append(read_piece(piece))
    return " ".join(words)


_NUMBER_SEGMENT = re.compile(
    r"(?i)\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|half|quarter|third"
)


def _unix_path(match: re.Match[str]) -> str:
    segments = [p for p in match[1].split("/") if p not in {"", "~", ".", ".."}]
    if segments and all(_NUMBER_SEGMENT.fullmatch(p) for p in segments):
        return match[0]  # "/1/2", "/one/two": numbers and slashes, not a path (2026-11-20)
    path, tail = _split_tail(match[1])
    words = []
    for part in re.split(r"(/)", path):
        if part == "/":
            words.append("slash")
        elif part == "~":
            words.append("tilde")
        elif part in {".", ".."}:
            words.append("dot" if part == "." else "dot dot")
        elif part:
            words.append(_read_file(part))
    return " ".join(words) + tail


_DUNDER = rx(r"(?<![\w.])__(?P<name>[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)__(?P<ext>(?:\.[A-Za-z0-9]+)*)(?![\w])")
"""A Python dunder, "__init__.py", "the __main__ guard", "__name__": "dunder init dot P Y", as programmers say it (the
sixth round: the emphasis strip had eaten the underscores; left as written, a voice says them one by one)."""


def _dunder(match: re.Match[str]) -> str:
    said = "dunder " + match["name"].replace("_", " ")
    if match["ext"]:
        said += " " + _read_file(match["ext"])
    return said


def files(text: str) -> str:
    """File names, dotfiles and paths: "config.yaml" -> "config dot YAML", ".env.local" -> "dot env dot local",
    "~/Downloads" -> "tilde slash Downloads", "C:\\Users" -> "C colon backslash Users"."""
    text = _DUNDER.sub(_dunder, text)
    text = _WINDOWS_PATH.sub(
        lambda m: (
            f"{m[1]} colon backslash " + " backslash ".join(_read_file(part) for part in m[2].split("\\") if part)
        ),
        text,
    )
    text = _UNIX_PATH.sub(_unix_path, text)
    text = _FILE.sub(lambda m: _read_file(m[1]), text)
    return _DOTFILE.sub(lambda m: _read_file(m[1]), text)


# --- handles and hashtags --------------------------------------------------------------------------------------------

_HASHTAG = rx(r"(?<![\w&#])#([A-Za-z0-9_]*[A-Za-z][A-Za-z0-9_]*)")
_HANDLE = rx(r"(?<![\w@.])@([A-Za-z0-9_]{1,30})(?![\w@]|\.[A-Za-z])")
_CAMEL = rx(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+|_")


def _handle_number(run: str) -> str:
    if len(run) == 4 and 1100 <= int(run) <= 2099:
        return year(int(run))
    if len(run) <= 3 and not (len(run) > 1 and run[0] == "0"):
        return cardinal(int(run))
    return digits(run)


def _read_tag(tag: str) -> str:
    words = []
    for run in _CAMEL.findall(tag):
        if run == "_":
            words.append("underscore")
        elif run.isdecimal():
            words.append(_handle_number(run))
        elif run.isupper() and len(run) > 1:
            entry = lexicon().acronym(run)
            words.append(run if entry is not None and entry.say == "word" else spell(run))
        elif not (set(run) & _VOWELS) and len(run) > 1:
            words.append(spell(run))
        else:
            words.append(run)
    return " ".join(words)


_SUBREDDIT = rx(r"(?<![\w/.])(?P<k>[ru])/(?P<name>[A-Za-z0-9_]{2,21})\b(?!/)")
"""A Reddit community or user, "r/AskScience": "R slash Ask Science"."""


def handles_and_hashtags(text: str) -> str:
    """ "#ThrowbackThursday" -> "hashtag Throwback Thursday", "@jane_doe" -> "at jane underscore doe". A "#" before a
    code in capitals and digits ("#A7X") is a number sign, not a hashtag, and is left to the code rules."""

    def hashtag(match: re.Match[str]) -> str:
        tag = match[1]
        if not any(c.islower() for c in tag) and any(c.isdecimal() for c in tag):
            return match[0]
        return "hashtag " + _read_tag(tag)

    text = _HASHTAG.sub(hashtag, text)
    text = _SUBREDDIT.sub(lambda m: f"{m['k'].upper()} slash {_read_tag(m['name'])}", text)
    return _HANDLE.sub(lambda m: "at " + _read_tag(m[1]), text)
