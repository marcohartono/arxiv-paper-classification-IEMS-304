"""
cleaning_utils.py -- shared cleaning rules for Problem 1(b) (API data) and 1(c) (external file).
Both datasets go through the SAME text cleaning so the models see comparable inputs.
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the "final project" folder
TARGET = ["cs.CL", "cs.CV", "cs.RO", "cs.CR"]
MIN_WORDS = 30          # abstracts with fewer words (after cleaning) are too short to be informative
MAX_PER_CATEGORY = 2000
SEED = 304

# ---------------------------------------------------------------- IDs
ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def standardize_id(x):
    """'http://arxiv.org/abs/2503.01089v3', 'arXiv:2503.01089', ' 2503.01089' -> '2503.01089'."""
    m = ID_RE.search(str(x))
    return m.group(1) if m else ""


def id_version(x):
    m = ID_RE.search(str(x))
    return int(m.group(2)[1:]) if m and m.group(2) else 0


# ---------------------------------------------------------------- text repair
MOJIBAKE = {"â€™": "'", "â€˜": "'", "â€œ": '"', "â€\x9d": '"', "â€?": '"', "â€“": "-",
            "â€”": "-", "â€¦": "...", "Ã©": "é", "Ã¨": "è", "Ã¼": "ü", "Ã¶": "ö",
            "Ã¤": "ä", "Ã§": "ç", "Ã±": "ñ", "Ã¡": "á", "Ã³": "ó", "Â ": " "}
MOJIBAKE_RE = re.compile("|".join(map(re.escape, sorted(MOJIBAKE, key=len, reverse=True))))
HTML_TAG_RE = re.compile(r"</?(?:p|br|i|b|em|strong|sub|sup|div|span)\b[^>]*>", re.I)
HTML_ENT_RE = re.compile(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);")


def fix_mojibake(s):
    """UTF-8 text that was decoded as Windows-1252 ('donâ€™t' -> "don't")."""
    return MOJIBAKE_RE.sub(lambda m: MOJIBAKE[m.group(0)], s)


def strip_html(s):
    """Decode HTML entities (&#39; &gt;) and drop simple formatting tags (<p>, <br>)."""
    return HTML_TAG_RE.sub(" ", html.unescape(s))


def normalize_ws(s):
    """Collapse line breaks, tabs and repeated spaces; trim the ends."""
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- LaTeX and URLs
# Decision: inline math ($O(n^2)$, $\alpha$) carries symbols, not subject words, so it is
# removed; formatting commands keep their word (\emph{robust} -> robust); other commands drop.
# Escaped symbols (\% \& \_ \#) become the plain character, an escaped dollar (\$, always a
# literal price sign) becomes a space, and spacing commands (\, \; \: \! "\ " \\) become a space.
# Done first so an escaped \$ is never read as a math delimiter.
ESC_RE = re.compile(r"\\([%&_#])")
SPACE_CMD_RE = re.compile(r"\\\$|\\[,;:! ]|\\\\")
MATH_RE = re.compile(r"\$\$.+?\$\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)   # display math, \( \), \[ \]
# Inline $...$ is handled by strip_inline_math(): a '$' can also be a price (US$500M, $0.41), and
# pairing two prices as math would delete the prose between them. A candidate span that contains
# ordinary prose (3+ plain words in a row) is therefore not math; its opening '$' is kept as a price.
PROSE_RE = re.compile(r"(?:\b[A-Za-z]{2,}\b[,.;:]?\s+){2}\b[A-Za-z]{2,}\b")
CMD_ARG_RE = re.compile(r"\\(?:emph|textbf|textit|textsc|texttt|text|mathrm|mathbf|underline)\{([^{}]*)\}")
CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")
LATEX_RE = re.compile(r"\$[^$]+\$|\\[a-zA-Z]+")
# Decision: URLs (project pages, GitHub links) are boilerplate, not subject words -> removed.
URL_RE = re.compile(r"(?:https?://|www\.)\S+")


def strip_inline_math(s):
    out, i = [], 0
    while True:
        j = s.find("$", i)
        k = s.find("$", j + 1) if j >= 0 else -1
        if k < 0:                                     # no (further) pair: keep the rest
            out.append(s[i:])
            return "".join(out)
        body = CMD_RE.sub(" ", s[j + 1:k])            # ignore \commands when judging prose
        if PROSE_RE.search(body):                     # '$' at j is a price: keep it, move on
            out.append(s[i:j + 1])
            i = j + 1
        else:                                         # math: drop $...$
            out.append(s[i:j] + " ")
            i = k + 1


def strip_latex(s):
    s = SPACE_CMD_RE.sub(" ", ESC_RE.sub(r"\1", s))
    s = strip_inline_math(MATH_RE.sub(" ", s))
    s = CMD_ARG_RE.sub(r"\1", s)
    s = CMD_RE.sub(" ", s)
    return s.replace("{", " ").replace("}", " ")


def strip_urls(s):
    return URL_RE.sub(" ", s)


def clean_text(s):
    """Full text cleaning used for titles and abstracts in both datasets."""
    s = fix_mojibake(str(s))
    s = strip_html(s)
    s = strip_urls(s)
    s = strip_latex(s)
    return normalize_ws(s)


def word_count(s):
    return len(str(s).split())


def norm_title(s):
    """Comparison key for repeated titles: lowercase letters/digits only."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


# ---------------------------------------------------------------- withdrawn / language
# Paper-level withdrawal notices only ("This paper has been withdrawn", "Withdrawn by the author",
# "arXiv admin note: This submission has been withdrawn"), not "v1's claim is withdrawn".
WITHDRAWN_RE = re.compile(r"(?i)\b(?:this|the) (?:paper|submission|preprint|manuscript|article|work) "
                          r"(?:has been|is|was|is being) withdrawn|\bwithdrawn by (?:the )?(?:authors?|arxiv)"
                          r"|^\s*withdrawn\b")
EN_STOP = set("the of and to in a is that for we with on this are by as an be from our it which "
              "can these or at not their its has have such using".split())


def english_stopword_share(s):
    words = re.findall(r"[a-z]+", str(s).lower())
    return sum(w in EN_STOP for w in words) / max(len(words), 1)


def non_ascii_letter_share(s):
    letters = [c for c in str(s) if c.isalpha()]
    return sum(ord(c) > 127 for c in letters) / max(len(letters), 1)


def looks_non_english(s):
    """English abstracts typically have 25-40% common English function words.
    Flag text with < 12% of them, or with > 20% non-ASCII letters (other scripts)."""
    return english_stopword_share(s) < 0.12 or non_ascii_letter_share(s) > 0.20


# ---------------------------------------------------------------- reporting helper
def to_markdown(entries):
    """Turn Report entries into Markdown: '=== X ===' -> '# X', '--- X ---' -> '## X',
    multi-line entries (printed tables) -> fenced code blocks, indented lines -> bullets
    (two spaces of indent per nesting level), other lines -> paragraphs."""
    out = []                                  # (kind, markdown)
    for text in entries:
        text = text.strip("\n").rstrip()          # leading/trailing blank lines are spacing only
        if not text.strip():
            continue
        if "\n" in text:
            out.append(("block", "```\n" + text + "\n```"))
        elif m := re.fullmatch(r"=== (.+) ===", text.strip()):
            out.append(("head", "# " + m.group(1)))
        elif m := re.fullmatch(r"--- (.+) ---", text.strip()):
            out.append(("head", "## " + m.group(1)))
        elif text.startswith(" "):
            indent = len(text) - len(text.lstrip(" "))
            out.append(("bullet", "  " * max(0, indent // 2 - 1) + "- " + text.strip()))
        else:
            out.append(("para", text))
    md = []
    for i, (kind, s) in enumerate(out):
        if i:
            md.append("\n" if kind == "bullet" and out[i - 1][0] == "bullet" else "\n\n")
        md.append(s)
    return "".join(md) + "\n"


class Report:
    """Collects lines for a Markdown summary file (numbers for the write-up). Each call is one
    entry; it is also printed to the console as plain text."""
    def __init__(self, path):
        self.path, self.entries = Path(path).with_suffix(".md"), []

    def __call__(self, *parts):
        text = " ".join(str(p) for p in parts)
        print(text)
        self.entries.append(text)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(to_markdown(self.entries), encoding="utf-8")
        print(f"\n[summary saved to {self.path.relative_to(ROOT)}]")
