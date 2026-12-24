"""The script: cleaning it, cutting it into lines, and checking what was really said against it."""

import re
import unicodedata
from dataclasses import dataclass, field

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
MONEY = {"₹": "rupee", "$": "dollar", "€": "euro", "£": "pound"}
SIGNS = {"&": "and", "+": "plus", "=": "equals", "@": "at"}
PER_SECOND = 3.0  # words a person says in a second, used only for time estimates


def number(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return number(n // size) + " " + name + ("" if n % size == 0 else " " + number(n % size))
    return ""


def lakhs(n: int) -> str:
    """1,00,000 -> one lakh, 2,50,00,000 -> two crore fifty lakh."""
    out = []
    for size, name in ((10**7, "crore"), (10**5, "lakh")):
        if n >= size:
            out.append(number(n // size) + " " + name)
            n %= size
    return " ".join(out + ([number(n)] if n or not out else []))


def year(n: int) -> str:
    """2026 -> twenty twenty six, 1999 -> nineteen ninety nine."""
    if 2000 <= n < 2010 or n % 1000 == 0:
        return number(n)
    return number(n // 100) + " " + ("hundred" if n % 100 == 0 else ("oh " if n % 100 < 10 else "") + number(n % 100))


def say(token: str) -> str:
    """How one written token is spoken: "₹1,299" -> "one thousand two hundred ninety nine rupees"."""
    if token in SIGNS:
        return SIGNS[token]
    m = re.fullmatch(
        r"([^\w₹$€£]*)([₹$€£]?)(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d+))?(%|k|K|x|st|nd|rd|th|s)?([^\w%]*)", token
    )
    if not m:
        return token
    before, money, whole, part, unit, after = m.groups()
    n = int(whole.replace(",", ""))
    if unit in ("st", "nd", "rd", "th"):
        words = number(n)
        head, _, last = words.rpartition(" ")
        last = {
            "one": "first",
            "two": "second",
            "three": "third",
            "five": "fifth",
            "eight": "eighth",
            "nine": "ninth",
            "twelve": "twelfth",
        }.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
        return before + f"{head} {last}".strip() + after
    if unit == "K" and n in (2, 4, 5, 6, 8) and not money:  # 4K video, not four thousand
        return before + number(n) + " K" + after
    is_year = not money and not unit and not part and "," not in whole and 1900 <= n <= 2099
    words = year(n) if is_year else lakhs(n) if re.search(r",\d\d,", whole) else number(n)
    if part:
        words += " point " + " ".join(ONES[int(d)] for d in part)
    words += {"%": " percent", "k": " thousand", "K": " thousand", "x": " times"}.get(unit, "")
    if money:
        words += f" {MONEY[money]}" + ("" if n == 1 and not part else "s")
    return before + words + after


def clean(script: str) -> str:
    """Plain sentences only: no emojis, links, hashtags, stage directions or markdown."""
    text = unicodedata.normalize("NFKC", script)
    text = re.sub(r"https?://\S+|www\.\S+|#\w+", " ", text)
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    text = re.sub(r"[*_#`~|<>]+", " ", text).translate(
        str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": ",", "…": "."})
    )
    text = "".join(c for c in text if unicodedata.category(c) not in ("So", "Sk", "Cs", "Co", "Cn", "Cf") or c in "\n")
    text = re.sub(r"\s-\s", ", ", text)
    text = re.sub(r"[ \t]+([,.!?;:])", r"\1", text)
    lines = [re.sub(r"\s+", " ", row).strip(" ,") for row in text.splitlines()]
    return "\n".join(row if row[-1] in ".!?," else row + "." for row in lines if re.search(r"\w", row))


@dataclass
class Line:
    show: list  # tokens as written, for the captions
    text: str = ""  # the same line as it is spoken
    owner: list = field(default_factory=list)  # for each spoken word, which token it belongs to

    def __post_init__(self):
        spoken = []
        for i, token in enumerate(self.show):
            said = say(token)
            spoken.append(said)
            self.owner += [i] * len(letters(said))
        self.text = " ".join(spoken)

    @property
    def seconds(self) -> float:
        return max(0.8, len(self.owner) / PER_SECOND)


def cut(script: str, longest: float = 9.0) -> list:
    """Split a script into lines of whole sentences, each short enough for one shot."""
    lines = []
    for row in clean(script).splitlines():
        mine = []
        for sentence in re.findall(r"[^.!?]+(?:[.!?]+(?=\s|$)|[.!?](?=\S)[^.!?\s]*)*", row):
            if not re.search(r"\w", sentence):
                continue
            pieces = [sentence.split()]
            while (
                Line(pieces[-1]).seconds > longest and len(pieces[-1]) > 7
            ):  # long sentence: break at a comma near the middle
                t = pieces.pop()
                commas = [i + 1 for i, x in enumerate(t) if x[-1] in ",;:" and 3 <= i < len(t) - 3] or [len(t) // 2]
                at = min(commas, key=lambda i: abs(i - len(t) / 2))
                pieces += [t[:at], t[at:]]
            for tokens in pieces:  # a two-word sentence sounds better together with its neighbour
                if mine and min(len(mine[-1]), len(tokens)) < 4 and Line(mine[-1] + tokens).seconds <= longest * 0.75:
                    mine[-1] = mine[-1] + tokens
                else:
                    mine.append(tokens)
        if lines and len(mine) == 1 and len(mine[0]) < 3 and Line(lines[-1] + mine[0]).seconds <= longest * 0.75:
            lines[-1] = lines[-1] + mine.pop()
        lines += mine
    return [Line(t) for t in lines]


def letters(text: str) -> list:
    """Words reduced to what can be heard: lower case, numbers spelled out, no punctuation."""
    out = []
    for token in text.replace("-", " ").split():
        out += [w for w in (re.sub(r"[^\w]", "", p.lower()) for p in say(token).split()) if w]
    return out


@dataclass
class Check:
    wrong: list  # script words that were not heard properly
    extra: list  # words that were heard but are not in the script
    times: list  # (start, end) for every spoken word of the script
    heard: str
    tail: bool  # the last three words are fine (this is where clones usually break)

    @property
    def faults(self) -> int:
        return len(self.wrong) + len(self.extra) + (0 if self.tail else 1)


def compare(text: str, heard: list) -> Check:
    """Line up the script with what Whisper heard, letter by letter.

    heard is a list of (word, start, end). Working on letters forgives "any one" for "anyone" and small
    spelling differences in names, but still catches a swapped, slurred or missing word.
    """
    want = letters(text)
    got = [(w, s, e) for word, s, e in heard for w in letters(word)]
    a = [(c, i) for i, w in enumerate(want) for c in w]
    b = [(c, j) for j, (w, _, _) in enumerate(got) for c in w]
    cost = [list(range(len(b) + 1))]
    for i, (c, _) in enumerate(a, 1):
        row = [i]
        above = cost[-1]
        for j, (d, _) in enumerate(b, 1):
            row.append(min(above[j - 1] + (c != d) * 1.4, above[j] + 1, row[-1] + 1))
        cost.append(row)
    hit_a, hit_b, pairs = [0] * len(want), [0] * len(got), {}
    i, j = len(a), len(b)
    while i and j:
        c, d = a[i - 1], b[j - 1]
        if abs(cost[i][j] - cost[i - 1][j - 1] - (c[0] != d[0]) * 1.4) < 1e-9:
            if c[0] == d[0]:
                hit_a[c[1]] += 1
                hit_b[d[1]] += 1
                pairs.setdefault(c[1], []).append(d[1])
            i, j = i - 1, j - 1
        elif abs(cost[i][j] - cost[i - 1][j] - 1) < 1e-9:
            i -= 1
        else:
            j -= 1
    good = [n / len(w) >= (0.67 if len(w) > 3 else 0.6) for n, w in zip(hit_a, want)]
    extra = [w for (w, _, _), n in zip(got, hit_b) if n / len(w) < 0.5 and w != "and"]  # "two hundred and nine" is fine
    times = []
    for k in range(len(want)):
        js = pairs.get(k)
        times.append((got[min(js)][1], got[max(js)][2]) if js else None)
    last = got[-1][2] if got else 0.0
    for k, t in enumerate(times):  # a word that wasn't heard: put it between its neighbours
        if t is None:
            start = times[k - 1][1] if k and times[k - 1] else 0.0
            after = next((x[0] for x in times[k + 1 :] if x), last)
            times[k] = (start, max(start + 0.05, after))
    return Check(
        [w for w, ok in zip(want, good) if not ok], extra, times, " ".join(w for w, _, _ in heard), all(good[-3:])
    )
