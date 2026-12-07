# SPDX-License-Identifier: GPL-3.0-or-later
"""Note versions: questionnaire results and clinician conclusions removed, by rules and by a language model's list
of text pieces to remove."""
import json
import re

import instruments

MASK = "[score removed]"     # marks a removed questionnaire result
REMOVED = "[removed]"        # marks a removed clinician conclusion
REDACTED = "[REDACTED]"      # marks a removed identifier

### Regex version: numbers after a questionnaire name ###
REGEX_NAMES = r"(?:PHQ[\s-]?9|PHQ[\s-]?2|PHQ|GAD[\s-]?7|GAD[\s-]?2|GAD|ISI|AUDIT(?:[\s-]?C)?|PCL[\s-]?5|PCL|EPDS|Edinburgh|C-?SSRS|Columbia)"
_REGEX_SCORE = re.compile(
    REGEX_NAMES
    + r"(?P<gap>[^0-9\n]{0,25}?)"
    + r"(?P<num>\d{1,2}(?:\s*/\s*\d{1,2})?)"
    + r"(?P<sev>\s*[,(\-–:]?\s*(?:minimal|mild|moderate(?:ly severe)?|severe|subthreshold|none|low|high)\b)?",
    re.IGNORECASE,
)


def regex_version(text: str) -> str:
    """The number (and a severity word) within 25 characters after a questionnaire name, replaced by MASK."""
    return _REGEX_SCORE.sub(lambda m: m.group(0)[: m.start("num") - m.start()] + MASK, text)


### Rules version: every questionnaire's results ###
# PHQ-9 and GAD-7 item wording as screening blocks print it
ITEM_TEXT = [
    "little interest or pleasure", "feeling down, depressed", "trouble falling or staying asleep",
    "feeling tired or having little energy", "poor appetite or overeating", "feeling bad about yourself",
    "trouble concentrating on things", "moving or speaking so slowly", "better off dead",
    "feeling nervous, anxious", "stop or control worrying", "worrying too much about different things",
    "trouble relaxing", "so restless that it is hard to sit still", "easily annoyed or irritable",
    "feeling afraid as if something awful",
]

def _loose(phrases: list[str]) -> str:
    """Alternation of phrases that tolerates any punctuation or spacing between words ("feeling down, depressed")."""
    pats = [r"\W+".join(re.escape(w) for w in re.findall(r"[a-z0-9']+", p.lower())) for p in phrases]
    return "|".join(p for p in pats if p) or r"(?!x)x"


def _fragments(items: list[str], words: int = 5) -> list[str]:
    """Distinctive opening words of each item, as a screener block would print them."""
    out = []
    for it in items:
        w = re.sub(r"[^a-z ]", " ", it.lower()).split()
        out.append(" ".join(w[:words]))
    return out


_OTHER_NAMES = (r"EPDS|Edinburgh(?: postnatal depression scale)?|ISI|insomnia severity(?: index)?|ASI(?:-3)?|"
                r"anxiety sensitivity(?: index)?|ESS|Epworth(?: sleepiness scale)?|AUDIT[- ]?10|AUDIT(?:-?C)?(?![- ]?10\b)|DAST(?:-?10)?|"
                r"C-?SSRS|Columbia(?: suicide severity rating scale)?|ASQ|WSAS|WHODAS|SDS|Sheehan|MDQ|PSQI|PSS|BDI|"
                r"BAI|DASS(?:-?21)?|K-?10|QIDS|CAGE|CRAFFT|OCI(?:-R)?|Y-?BOCS|ASRS|MoCA|SLUMS|DES|"
                r"ACE[- ]?Adult|ACE score|BAM(?:14)?|ASSIST(?=\s+(?:Cannabis|Cocaine|Inhalants|Sedative|Hallucinogens|"
                r"Alcohol|Tobacco|Opioids|Amphetamine|Other))|WSASSA|PAIN14|FAGER(?:STROM)?|MADRS|"
                r"ASRM|CIDI(?:[- ]?Bipolar(?: Screening)?)?|ODLIFE|PAIN90|SIPD|"
                r"ACE[- ]?Teen|AQ[- ]?10|CRAFFT[- ]?2|EDE[- ]?Q|Morisky|(?-i:AIMS|MASC|PRAQ|PSI9|RSES|FOFM|CAARS|VAND|SRI)")
_PHQ_GAD_ANSWERS = ["not at all", "several days", "more than half the days", "more than half", "nearly every day",
                    "not difficult at all", "somewhat difficult", "very difficult", "extremely difficult"]
FAMILIES = {
    "phq9": dict(title="PHQ-9 (and PHQ-2)", base=r"PHQ", suffix="2|9|A",
                 aliases=[r"depression (?:symptoms? )?(?:severity )?score", r"depression screen(?:ing)?",
                          r"patient health questionnaire"], maxes=("27", "6"), max_any="27",
                 items=ITEM_TEXT[:9], answers=_PHQ_GAD_ANSWERS,
                 keys=["little interest", "feeling down", "trouble falling", "trouble sleeping", "sleeping too much",
                       "feeling tired", "little energy", "poor appetite", "overeating", "feeling bad",
                       "trouble concentrating", "moving or speaking", "fidgety", "better off dead",
                       "hurting yourself", "how difficult have these problems", "difficult have these problems"]),
    "gad7": dict(title="GAD-7 (and GAD-2)", base=r"GAD", suffix="2|7",
                 aliases=[r"anxiety (?:symptoms? )?(?:severity )?score", r"anxiety screen(?:ing)?",
                          r"generali[sz]ed anxiety disorder (?:scale|screener|questionnaire)"], maxes=("21", "6"), max_any="21",
                 items=ITEM_TEXT[9:], answers=_PHQ_GAD_ANSWERS,
                 keys=["feeling nervous", "not being able to stop", "stop or control worrying", "worrying too much",
                       "trouble relaxing", "so restless", "easily annoyed", "feeling afraid", "how difficult have these problems", "difficult have these problems"]),
    "pcl5": dict(title="PCL-5 (and PC-PTSD-5)", base=r"PCL|PC[\s-]?PTSD", suffix="5|C|M",
                 aliases=[r"PTSD (?:check ?list|screen(?:ing)?)", r"trauma screen(?:ing)?"],
                 maxes=("80", "5"), max_any="80", items=_fragments(instruments.ITEMS["pcl5"]),
                 answers=["not at all", "a little bit", "moderately", "quite a bit", "extremely"],
                 keys=[]),  # their opening words are too generic; full item text only
    "pansi_neg": dict(title="PANSI", base=r"PANSI", suffix="", aliases=[], maxes=("40", "30"), max_any=None,
                      items=_fragments(instruments.ITEMS["pansi_neg"]),
                      answers=["none of the time", "very rarely", "some of the time", "a good part of the time",
                               "most of the time"],
                      keys=[]),  # their opening words are too generic; full item text only
    # every other standardized measure seen in the notes
    "other": dict(title="other questionnaires", base=_OTHER_NAMES, suffix="", aliases=[], maxes=("40", "30", "28", "24"),
                  max_any=None, items=[], answers=[], keys=[]),
}
ANY_NAME = (r"\b(?:PHQ|GAD|PCL|PC[\s-]?PTSD|PANSI|" + _OTHER_NAMES + r"|depression (?:symptoms? )?(?:severity )?score|"
            r"depression screen|anxiety (?:symptoms? )?(?:severity )?score|anxiety screen|PTSD check ?list|"
            r"q\s*9\)?\s*[:\-]?\s*\(?si\b)")
_SEV = (r"(?:minimal|mild|moderate(?:ly severe)?|severe|subthreshold|positive|negative|elevated|high|low|"
        r"possible|probable|clinically significant|no depression|no anxiety)")
_RISK = r"(?:higher|lower|low|high|at|moderate|imminent) risk"
_TREND = r"(?:improv\w*|worsen\w*|decreas\w*|increas\w*|declin\w*|lower|higher|unchanged|stable|endorsed all)"
_NUM = (r"(?<![/\d\-A-Za-z])(?<!\d:)(?<!age )(?<!aged )\d{1,2}(?![/\d]|:\d)(?!\s*(?:years?|yrs?|y/?o|y\.o\.?|-?year-old|am\b|pm\b|a\.m\.|p\.m\.|months?|mos?|weeks?|wks?|days?|hours?|hrs?|"
        r"minutes?|mins?|mg|times|x)\b)")
_RANGE = r"\b\d{1,2}\s*(?:-|–|to)\s*\d{1,2}\b"
_GUIDE = re.compile(rf"{_RANGE}(?:[^\n|\d]{{0,30}}?{_RANGE})+[^\n|\d.;]{{0,25}}", re.IGNORECASE)
_SEGMENT = re.compile(r"(?<=[.;!?])\s+|\t+|\s{2,}|\s\|\s")
_SEP = re.compile(r"((?<=[.;!?])\s+|\t+|\s{2,}|\s\|\s)")
_RANGE_PAREN = re.compile(r"\(range\s*:\s*\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?\)"
                          r"|\(\s*[<>≤≥]\s*\d{1,2}\b[^)]{0,20}\)|/\s*\d{1,2}\s*points\b|\(Q\s*9\)\s*SI\b"
                          r"|Higher scores? indicates? (?:more|greater|worse) [a-z ]{0,30}|Interpreting GAD[- ]?7 scores?",
                          re.IGNORECASE)
def _protect(text: str) -> tuple[str, list[str]]:
    """Swap scoring guides for digit-free placeholders so no mask touches them; _restore puts them back."""
    guides: list[str] = []

    def keep(m: re.Match) -> str:
        guides.append(m.group(0))
        return "\ue000" + chr(0xE100 + len(guides) - 1) + "\ue001"
    text = _GUIDE.sub(keep, text)
    return _RANGE_PAREN.sub(keep, text), guides


def _restore(text: str, guides: list[str]) -> str:
    return re.sub("\ue000(.)\ue001", lambda m: guides[ord(m.group(1)) - 0xE100], text)


def _parts(line: str) -> list[str]:
    """A line split into segments with the separators kept (even indexes are segments)."""
    return _SEP.split(line)


_SCORE_ONLY = re.compile(r"^\W*(?:\d{1,2}|\[score removed\])\W*$")

class Family:
    """One questionnaire's patterns: its name, scores, severity words, items and answer options."""

    def __init__(self, key: str):
        f = FAMILIES[key]
        self.key, self.title = key, f["title"]
        # name + its own number ("PHQ-9"), never cut short: "PHQ 18" is a score, "PHQ-9" a name
        sfx = f["suffix"]
        n = (rf"(?:(?:{f['base']})(?:[\s-]?(?:{sfx}))?(?![\s-]?(?:{sfx})\b))" if sfx else rf"(?:{f['base']})")
        if f.get("aliases"):  # name-free headers: "Depression Symptoms Severity Score", "Anxiety Screening"
            n = rf"(?:{n}|" + "|".join(f["aliases"]) + ")"
        self.name = re.compile(rf"\b{n}\b", re.IGNORECASE)
        sev = rf"(?:{_SEV}|{_RISK})" if key == "other" else _SEV
        self.block_only = key in ("pcl5", "pansi_neg")  # their item wording overlaps PHQ-9's: only inside their block
        mx = "|".join(f["maxes"])
        # gaps stay on one line and never cross another questionnaire's name
        gap = rf"(?:(?!{ANY_NAME})[^0-9\n])"
        self.after = re.compile(rf"(\b{n}\b{gap}{{0,25}}?){_NUM}(?:\s*/\s*(?:{mx}))?", re.IGNORECASE)
        # a number before the name only with a connecting word, or as n/max: "18 on the PHQ-9", "14/27 PHQ-9"
        # (a bare number before a name is usually the previous measure's last cell in a flattened table)
        self.before = re.compile(rf"(?<![/\d\w-])(?:\d{{1,2}}(?=[ \t]*(?:points?[ \t]*)?(?:on|per|by)[ \t]+(?:the[ \t]+)?{n}\b)"
                                 rf"|\d{{1,2}}[ \t]*/[ \t]*(?:{mx})\b(?![/\d])(?=[ \t]*(?:on[ \t]+(?:the[ \t]+)?)?{n}\b))",
                                 re.IGNORECASE)
        mx_all = "|".join(dict.fromkeys(list(f["maxes"]) + ([f["max_any"]] if f["max_any"] else [])))
        self.outof = re.compile(rf"(?<![/\d:])\b\d{{1,2}}\s*/\s*(?:{mx_all})\b(?![/\d])")
        # a metrics row: "PHQ-9 Total 14 (moderate) 18 (moderately severe) 11" up to the next questionnaire
        # header, a risk or mental-status heading, or the end of a sentence; every number and severity word in it
        stop = (rf"{ANY_NAME}|\brisk\b|self-harm|mental status|assessment|\bplan\b|\.\s|diagnos|\bdx\b|\bBMI\b|"
                r"\bage\b|family|\bGAF\b|\baxis\b|\b[FZ]\d{2}\b|safety|crisis|hotline")
        self.row = re.compile(rf"(\b{n}\s*(?:total|score|scores)\b)((?:(?!{stop})[^\n|]){{0,200}})", re.IGNORECASE)
        self.row_num = re.compile(_NUM)
        self.row_sev = re.compile(rf"\b{sev}\b", re.IGNORECASE)
        # A row of results after the name, as flattened metrics tables print them: "PHQ-9 Total 14 (moderate)
        # 18 (moderately severe) 11". Every number in it is masked, except dates.
        tok = (rf"(?:\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{1,2}}(?:\s*/\s*(?:{mx}))?|\[score removed\]|{_SEV}|total|score|"
               r"scores|interpretation|severity|depression|anxiety|symptoms?|range|item|q\s*\d|si|"
               r"not at all|several days|more than half the days|nearly every day)")
        self.run = re.compile(rf"(\b{n}\b)((?:[\s:=,()\-|]*{tok}\b)+)", re.IGNORECASE)
        self.total_only = re.compile(r"^\W*total(?:\s+score)?\W*(?:\d{1,2}|\[score removed\])(?:\s*/\s*\d+)?\W*$",
                                     re.IGNORECASE)
        self.total = re.compile(r"(\btotal(?:\s+score)?\s*[:=\-]?\s*)\d{1,2}\b", re.IGNORECASE)
        self.sev_after = re.compile(rf"(\b{n}\b(?:(?!{ANY_NAME}|\brisk\b)[^\n|]){{0,60}}?)\b{sev}\b", re.IGNORECASE)
        self.trend = re.compile(rf"(\b{n}\b\s*(?:scores?|totals?|screens?|screening|results?)\b"
                                rf"(?:(?!{ANY_NAME}|\brisk\b)[^\n|.;]){{0,30}}?)\b{_TREND}\b", re.IGNORECASE)
        self.sev_before = re.compile(rf"\b{sev}\b(?=(?:(?!{ANY_NAME}|\brisk\b)[^\n.;|)\d]){{0,20}}\b{n}\b)",
                                     re.IGNORECASE)  # same clause
        self.items = re.compile(_loose(f["items"]), re.IGNORECASE)
        ans = "|".join(re.escape(a) for a in sorted(f["answers"], key=len, reverse=True)) or r"(?!x)x"
        self.answer_only = re.compile(rf"^\W*(?:{ans})\W*$", re.IGNORECASE)
        # Short item labels as Epic blocks print them ("(Q9) SI", "Little interest", "Feeling nervous"), and the
        # answer options; an answer is masked only in a segment that names the questionnaire or one of its items.
        keys = "|".join(re.escape(k) for k in f["keys"]) or r"(?!x)x"
        if key == "phq9":  # the item-9 summary row, with or without "PHQ" nearby: "(Q9) SI", "Q9 SI", "Q9 (SI)"
            keys += r"|\(?q\s*9\)?\s*[:\-]?\s*\(?si\b\)?"
        self.keys = re.compile(rf"\b(?:{keys})|\(q\s*9\)\s*si\b" if key == "phq9" else rf"\b(?:{keys})", re.IGNORECASE)
        self.opts = re.compile(rf"\b(?:{ans})\b", re.IGNORECASE)
        # an answer counts only within a short reach after the name or an item label, not across another name
        reach = rf"(?:(?!{ANY_NAME}|\brisk\b|\.\s)[^\n|]){{0,120}}?"
        self.opt_after = re.compile(rf"((?:\b{n}\b|\b(?:{keys})){reach})\b(?:{ans})\b",
                                    re.IGNORECASE)
        self.key_num = re.compile(rf"(\b(?:{keys})(?:(?!{ANY_NAME})[^0-9\n.;|]){{0,30}}?){_NUM}", re.IGNORECASE)
        # "(Q9) SI: 2" counts as an item only in a segment that names the questionnaire
        # an item quoted with its answer, as one span: "Little interest or pleasure in doing things: Several days"
        stems = _loose(f["items"])
        self.item_span = re.compile(rf"(?:{stems}|\b(?:{keys}))(?:(?!{ANY_NAME})[^0-9\n|.;]){{0,80}}?(?:\b(?:{ans})\b|\b{_NUM})",
                                    re.IGNORECASE)
        # a total after the name or a just-masked item: "… [score removed] Total score: 14"
        self.total_after = re.compile(rf"((?:\b{n}\b|\[score removed\])(?:(?!{ANY_NAME})[^\n|]){{0,60}}?"
                                      rf"\btotal(?:\s+score)?\s*[:=\-]?\s*){_NUM}",
                                      re.IGNORECASE)
        self.qnum = re.compile(rf"(\(q\s*(?:\d|\[score removed\])\)[^0-9\n.;|]{{0,30}}?){_NUM}", re.IGNORECASE)

    def scores(self, text: str) -> str:
        """The questionnaire's numbers, severity labels and trends near its name, and whole metrics rows; scoring guides,
        dates, times, durations and other questionnaires stay."""
        t, guides = _protect(text)
        t = self.row.sub(self._mask_row, t)
        t = self.run.sub(self._mask_run, t)
        t = self.after.sub(lambda m: m.group(1) + MASK, t)
        t = self.before.sub(MASK, t)
        for _ in range(3):  # several severity words can follow one name
            t = self.sev_after.sub(lambda m: m.group(1) + MASK, t)
        t = self.trend.sub(lambda m: m.group(1) + MASK, t)
        t = self.sev_before.sub(MASK, t)
        t = self.total_after.sub(lambda m: m.group(1) + MASK, t)  # "PHQ-9 completed at 10:30; total 14"
        lines = []
        for line in t.split("\n"):
            parts = _parts(line)
            for i in range(0, len(parts), 2):
                if self.name.search(parts[i]) or self.items.search(parts[i]):
                    parts[i] = self.outof.sub(MASK, parts[i])
            lines.append("".join(parts))
        return _restore("\n".join(lines), guides)

    def _mask_row(self, m: re.Match) -> str:
        return m.group(1) + self.row_sev.sub(MASK, self.row_num.sub(MASK, m.group(2)))

    @staticmethod
    def _mask_run(m: re.Match) -> str:
        return m.group(1) + re.sub(r"\b" + _NUM, MASK, m.group(2))  # numbers, not dates, times or item labels

    def blocks(self, text: str) -> str:
        """scores(), then each of the questionnaire's items quoted with its answer, answers after its name or item
        labels, and bare answer, score or total segments right after them. Only those spans go; the rest stays."""
        t, guides = _protect(self.scores(text))
        out_lines, after_item, in_block = [], False, False
        for line in t.split("\n"):
            parts = _parts(line)
            for i in range(0, len(parts), 2):
                seg = parts[i]
                named = bool(self.name.search(seg))
                if named:
                    in_block = True
                elif re.search(ANY_NAME, seg, re.IGNORECASE):
                    in_block = False  # another questionnaire's block starts
                if after_item and (_SCORE_ONLY.match(seg) or self.answer_only.match(seg) or self.total_only.match(seg)):
                    parts[i] = MASK
                    continue
                had_item = False
                if in_block or not self.block_only:
                    had_item = bool(self.item_span.search(seg))
                    seg = self.item_span.sub(MASK, seg)
                if named or self.keys.search(seg):  # "PHQ9 (Q9) SI: Not at all", "Little interest: 2"
                    for _ in range(6):  # several answers can follow one name or label
                        seg = self.opt_after.sub(lambda m: m.group(1) + MASK, seg)
                    seg = self.key_num.sub(lambda m: m.group(1) + MASK, seg)
                    if named:
                        seg = self.qnum.sub(lambda m: m.group(1) + MASK, seg)
                if had_item or named:
                    seg = self.total_after.sub(lambda m: m.group(1) + MASK, seg)
                parts[i] = seg
                asked = bool(self.keys.search(seg)) and not self.opts.search(seg)  # "…how difficult…?" then "Somewhat difficult"
                after_item = had_item or asked or (after_item and not seg.strip())
            out_lines.append("".join(parts))
        return _restore("\n".join(out_lines), guides)


_ANS4 = r"(?:Not at all|Several\s+days|More than half the days|Nearly every day)"
_DIFF = r"(?:Not difficult at all|Somewhat difficult|Very difficult|Extremely difficult)"
_M = r"(?:\[score removed\]\s*)"
PRE_RULES = [(re.compile(rf"(\bPHQ[- ]?9\s*\(?Q9\)?\s*SI\s*)((?:{_M}|(?:{_ANS4}|{_DIFF})\s*)+)", re.IGNORECASE),
              lambda m: m.group(1) + MASK + " ")]
TEMPLATE_RULES = [(re.compile(p, re.IGNORECASE), r) for p, r in [
    # name-free result headers, even when their value is already masked
    (r"\bDepression Symptoms Severity Score\s*:\s*\[score removed\]", MASK),
    (r"\b(?:\(Severity Score\)\s*)?Anxiety Screening\s*:\s*GAD[- ]?7\s*\[score removed\]", MASK),
    # "Score Interpretation (range: 0 - 21) 12 (Moderate anxiety)": the range is a guide and stays
    (r"(\bScore Interpretation\s*(?:\(range\s*:\s*\d{1,2}\s*-\s*\d{1,2}\))?\s*)\d{1,2}\s*\((?:Minimal|Mild|Moderate|Severe)"
     r" anxiety\)", r"\1" + MASK),
    # PHQ-9 item 9 row: every visit's answer cell; the label stays
    (rf"(\bPHQ[- ]?9\s*\(?Q9\)?\s*SI\s*){_ANS4}(?:\s+{_ANS4})*", r"\1" + MASK),
    (r"(\bPHQ[- ]?9\s+Severity Score\s*\(range\s*:\s*\[score removed\]\s*-\s*\[score removed\]\)\s*\[score removed\]\s*)"
     r"\((?:No|Minimal|Mild|Moderate|Moderately severe|Severe) depression\)", r"\1" + MASK),
    # other measures' table cells and interpretation tails
    (r"(\b(?:ACE[- ]?Adult|BAM(?:14)?(?:\s+(?:Use|Risk Factors|Protective Factors|Protect/Risk Ratio))?|ASSIST\s+"
     r"(?:Cannabis|Cocaine|Inhalants|Sedative or Sleep Pill|Hallucinogens|Other)|AUDIT[- ]?10|EPWORTH|WSAS(?:SA)?|PAIN14|"
     r"FAGER|ISI|EPDS)\s+(?:Total|Score|Subscale)\s*[:=]?\s*)\d{1,2}\b", r"\1" + MASK),
    (r"(\b(?:ISI|EPDS|EPWORTH|WSAS(?:SA)?)\s+Total\s+\[score removed\]\s*)\([^)]*\b(?:Clinical insomnia|Abnormal sleepiness|"
     r"Borderline sleepiness|significant functional impairment|subclinical impairment|indicates depressive symptoms)"
     r"\b[^)]*\)", r"\1" + MASK),
    # screening items answered yes/no
    (r"(\b(?:Have you wished that you were dead or wished you could go to sleep and not wake up\?|Have you actually had "
     r"any thoughts of killing yourself\?)\s*)(?:Yes|No)\b", r"\1" + MASK),
    (r"(\bAre you currently a smoker\?\s*)(?:Yes|No)\b", r"\1" + MASK),
    # statements of a result's change
    (r"\b(?:progress|improvement|change)\s+(?:was|has been)\s+evidenced\s+by\s+(?:improved\s+|decreased\s+)?"
     r"PHQ[- ]?9\s+and\s+GAD[- ]?7(?:\s+scores?)?\b", MASK),
    (r"(\bPHQ[- ]?9\s+scores?\s+(?:have\s+)?)(?:improved|worsened|decreased|increased|declined)\b", r"\1" + MASK),
    (rf"(\bPHQ[- ]?9\s*\({_M}+)(?:{_ANS4}|{_DIFF})(?:\s+(?:{_ANS4}|{_DIFF}))*", r"\1" + MASK),  # label already hit
    (rf"(\b(?:Trouble relaxing|Feeling nervous, anxious or on edge|Worrying too much about different things)\s+)"
     rf"{_ANS4}\b", r"\1" + MASK),
    (rf"(\bASRM\s+Total\s+)(?:{_M}|\d+)(?:\s*\((?:non-)?manic state\))?", r"\1" + MASK),
    (rf"(\bCIDI[- ]?Bipolar Screening Total\s+(?:{_M}(?:\([^)]*\)\s*)?)*)\d{{1,2}}(?:\s*\([^)]*\))?", r"\1" + MASK),
    (r"(\bBAM\s+Protect/Risk Ratio Subscale\s+)\[score removed\]\.\d{1,2}\b", r"\1" + MASK),
    (rf"(\bISI\s+Total\s+{_M}+)\(Clinical insomnia\s*\([^)]*\)\)", r"\1" + MASK),
    (r"(\b(?:PHQ[- ]?9 Severity Score|GAD[- ]?7 Score and Interpretation|AUDIT[- ]?10 Total|Total)\s*\(range\s*:\s*"
     r"\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\)\s*)\d+(?:\.\d+)?(?:\s*\([^)]*\))?", r"\1" + MASK),
    (r"(\bIn the past 30 days, would you say your physical health has been\?\s*)(?:Very Good|Good|Fair|Poor|Very Poor)\b",
     r"\1" + MASK),
    (r"(\b(?:Have you ever made a suicide attempt|Have you taken any steps to prepare to kill yourself)\b[^?]{0,200}\?"
     r"[^.]{0,300}?\)\s*)(?:Yes|No)\b", r"\1" + MASK),
    (r"(\bHow often do you have a drink containing alcohol\?\s*)(?:Never|Monthly or less|2 to 4 times a month|"
     r"2 to 3 times a week|4 or more times a week)\b", r"\1" + MASK),
    (r"(\bHow soon after you wake up do you smoke your first cigarette\?\s*)(?:Within 5 minutes|6 to 30 minutes|"
     r"31 to 60 minutes|After 60 minutes)\b", r"\1" + MASK),
    (rf"(\bFAGER\s+Total\s+(?:{_M}|\d+)\s*)\(no dependence or very\s+(?:\[score removed\]|low)\s+dependence\)",
     r"\1" + MASK),
    (rf"(\bISI\s+Total\s+(?:{_M}|\d+)\s*)\(No\s+(?:\[score removed\]|clinically significant)\s+insomnia\)",
     r"\1" + MASK),
    (r"(\bBAM\s+(?:Use|Protect/Risk Ratio|Protective Factors)\s+Subscale\s+(?:\[score removed\](?:\.\d+)?|\d+(?:\.\d+)?)\s*)"
     r"\((?:Patient is|indicate patient|further examination)[^)]*\)", r"\1" + MASK),
    (r"(\b(?:Apparent sadness|reported sadness|reduced sleep|reduced appetite|concentration difficulties|lassitude|"
     r"pessimistic thoughts|anhedonia|suicidal thoughts)\s+)\d+\.\d+\b", r"\1" + MASK),
    (rf"(\bAssist\s+(?:Cannabis|Cocaine|Inhalants|Sedative|Hallucinogens|Alcohol|Tobacco|Opioids|Amphetamine|Other)"
     rf"\s+Subscale\s+{_M}(?:\([^)]*\)\s*)?)\d{{1,2}}(?:\s*\([^)]*\))?", r"\1" + MASK),
    (r"\b(?:\(Severity Score\)\s*)?Anxiety Screening\s*:\s*(?:GAD[- ]?7\s*)?\d{1,2}\b", MASK),
    (r"(\b(?:ACE[- ]?Teen|AQ[- ]?10|CRAFFT[- ]?2)\s+Total\s+)\d{1,2}\b", r"\1" + MASK),
    (r"(\bEDE[- ]?Q\s+(?:(?:Restraint|Eating Concern|Shape Concern|Weight Concern)\s+Subscale|Global\s+Score)\s+)"
     r"\d{1,2}(?:\.\d+)?\b", r"\1" + MASK),
    (r"(\b(?:Facial Expression|Lips/PeriOral|Jaw|Tongue|Arms|Legs|Neck/Trunk|Incapacitation|Teeth Problems\?|"
     r"Wears Dentures\?)\s+)\d\b(?=(?:(?!\b(?:Assessment|Plan|Diagnosis)\b).){0,400}?|$)", r"\1" + MASK),
    (r"(\bMorisky\s+(?:Total|score(?:\s+of)?)\s*[:=]?\s*)\d{1,2}\b", r"\1" + MASK),
    (r"(\b(?:Apparent sadness|Reported sadness|Reduced sleep|Reduced appetite|Concentration difficulties|Lassitude|"
     r"Pessimistic thoughts|Anhedonia|Suicidal thoughts)\s*:\s*)[0-6]\b", r"\1" + MASK),
    (r"(\bfor a grand total of\s+)\d{1,2}\b", r"\1" + MASK),
    (rf"(\bMASC\s+(?:Physical|Harm Avoidance|Social Anxiety|Separation Anxiety|Anxiety Disorder Index)\s+T\s+Score\s+"
     rf"(?:{_M}|\d{{1,3}}\s*))\((?:Slightly|Very much)?\s*(?:above|below)\s+average\)", r"\1" + MASK),
    (rf"(\b(?:PSI9|RSES)\s+Total\s+(?:{_M}|\d{{1,3}}\s*))\((?:Very Much Above Average|Low|Normal|High)\)", r"\1" + MASK),
    (r"(\b(?:How many drinks containing alcohol do you have on a typical day when you\s+are drinking\?|How often do you "
     r"have six or more drinks on one occasion\?)\s*)(?:\d+\s+or\s+\d+(?:\s+daily)?|\d+\s+or\s+more|Never|Less than "
     r"monthly|Monthly|Weekly|Daily(?: or almost daily)?)\b", r"\1" + MASK),
    (r"(\bIn the past 30 days, how many (?:nights did you have trouble falling asleep or staying asleep|of days have you "
     r"felt depressed, anxious, angry or very upset throughout most of the day|days did you drink ANY alcohol)\?\s*)"
     r"\d+(?:\s*[-–]\s*\d+)?\b", r"\1" + MASK),
    (r"(\bAUDIT[- ]?C\s*\(brief\)\s+Score\s+Incomplete\s+)\d{1,2}\b", r"\1" + MASK),
    (rf"({_M})\s*\((?:non-manic state|manic state|Normal\s+range|No clinically significant insomnia|Minimal anxiety|"
     rf"Mild depression|Suggestive of PTSD|Further screening (?:not )?recommended|(?:(?:Slightly|Much|Very much)\s+)?(?:above|below)\s+"
     rf"average|Average|(?:subclinical|significant|severe)\s+"
     rf"functional\s+impairment)\)", r"\1" + MASK),
    (r"(\b(?:ASRM|ISI|GAD[- ]?7|PHQ[- ]?9)\s+Total\b(?:(?!\b(?:ASRM|ISI|GAD[- ]?7|PHQ[- ]?9|PCL[- ]?5|WSAS)\s+Total\b)"
     r"[^\n]){0,850}?\b)\d{1,2}\s*\((?:No clinically significant insomnia|non-manic state|(?:no|none|minimal|mild|moderate|"
     r"moderately\s+severe|severe)\s+(?:depression|anxiety))\)", r"\1" + MASK),
    (rf"(\bISI\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|WSAS)\b)[^\n]){{0,250}}?)\(No\s+(?:clinically significant|\[score removed\])"
     rf"\s+insomnia\)", r"\1" + MASK),
    (rf"(\bISI\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|WSAS)\b)[^\n]){{0,180}}?)\(\[score removed\]\s+insomnia\s*\(\[score removed\]"
     rf"\s+severity\)\)?", r"\1" + MASK),
    (rf"(\bBAM\s+(?:Use|Risk Factors|Protective Factors|Protect/Risk Ratio)\s+Subscale\b(?:(?!\b(?:PHQ|GAD|FAGER)\b)"
     rf"[^\n(]){{0,150}}?)\((?:Patient is|indicate patient|further examination)[^)]*\)", r"\1" + MASK),
    (r"(\b(?:PHQ|GAD)[- ]?[97]\s*:\s*\d{1,2}/\d{1,2}/\d{2,4}\s*,\s*Score of\s+)\d{1,2}\b", r"\1" + MASK),
    (r"(?<!PHQ9 )(?<!PHQ-9 )(?<!GAD-7 )(?<!Total )\bScore Interpretation\s+\[score removed\]", MASK),
    (r"\[score removed\]\.\d+\b", MASK),  # a decimal score whose whole part a family rule already masked
    (r"\(\s*(?:\[score removed\]\s*)+(?:depression|depressive symptoms|anxiety|insomnia|sleepiness|(?:functional\s+)?impairment|"
     r"symptoms|dependence|PTSD|risk)\s*\)", MASK),
    (r"(\bPHQ[- ]?9\s+)Score Interpretation\s+\[score removed\]\s+depression\b", r"\1" + MASK),
    (rf"({_M})\s*\((?:no|none|minimal|mild|moderate|moderately\s+severe|severe)(?:\s*[-–/]\s*(?:mild|moderate|severe))?"
     rf"\s+(?:depression|depressive symptoms|anxiety|anxiety symptoms)\)", r"\1" + MASK),
    (rf"({_M})\s*\((?:no|none|minimal|mild|moderate|moderately\s+severe|severe)\)", r"\1" + MASK),
    (r"(\bCAARS\s+(?:Inattention/Memory Problems|DSM-IV\s+(?:Total ADHD Symptoms|Inattentive Symptoms|Hyperactive-Impulsive)|"
     r"Hyperactivity/Restlessness|Impulsivity/Emotional Liability|Problems with Self-Concept|ADHD Index)\s+(?:T\s+Score)?\s*)"
     r"\d{1,3}(?:\.\d+)?\s*\((?:Average|Slightly|Much|Very much|Above|Below)[^)]*\)", r"\1" + MASK),
    (r"(\bVAND\s+(?:Total Symptom|Average Performance)\s+Score\s+)\d{1,3}(?:\.\d+)?\b", r"\1" + MASK),
    (r"(\bSRI\s+T\s+Score\s+)\d{1,3}(?:\.\d+)?\s*\([^)]*\)", r"\1" + MASK),
    (r"(\bEPWORTH\s+Total\b[^\n]{0,260}?)\b(?:Normal range|Abnormal sleepiness|Borderline sleepiness)\b", r"\1" + MASK),
    (r"(\bEPDS\s+Total\b[^\n]{0,250}?)\b(?:indicates\s+depressive\s+symptoms|not\s+clinically\s+significant\s+symptoms|"
     r"not\s+\[score removed\]\s+symptoms)\b", r"\1" + MASK),
    (r"(\bMASC\s+(?:Physical|Harm Avoidance|Social Anxiety|Separation Anxiety|Anxiety Disorder Index|Overall)\s+T\s+Score\b"
     r"[^\n]{0,170}?)\b\d{1,3}\s*\((?:Average|(?:Slightly|Very much|Much)?\s*(?:above|below)\s+average)\)", r"\1" + MASK),
    (r"(\bMASC\s+(?:Physical|Harm Avoidance|Social Anxiety|Separation Anxiety|Anxiety Disorder Index|Overall)\s+T\s+Score\b"
     r"[^\n]{0,170}?)\((?:Average|(?:Slightly|Very much|Much)?\s*(?:above|below)\s+average)\)", r"\1" + MASK),
    (r"(\bAUDIT[- ]?C\s*\(brief\)\s+Score\s+(?:Incomplete\s+|\[score removed\]\s+){1,4})\d{1,2}\b", r"\1" + MASK),
    (r"(\bISI\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|EPDS|EPWORTH|WSAS|BAM|Self-Harm)\b)[^\n]){0,250}?)\b(?:Clinical insomnia|"
     r"Subthreshold insomnia|No clinically significant insomnia)\b", r"\1" + MASK),
    (r"(\bEPWORTH\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|ISI|EPDS|WSAS|BAM|Self-Harm)\b)[^\n]){0,250}?)\b(?:Normal range|"
     r"Abnormal sleepiness|Borderline sleepiness)\b", r"\1" + MASK),
    (r"(\bEPDS\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|ISI|WSAS|Self-Harm)\b)[^\n]){0,300}?)\b(?:indicates depressive symptoms|"
     r"not clinically significant symptoms)\b", r"\1" + MASK),
    (r"(\bWSAS(?:SA)?\s+Total\b(?:(?!\b(?:PHQ|GAD|PCL|ISI|EPDS|BAM|Self-Harm)\b)[^\n]){0,260}?\[score removed\]\s*)"
     r"\((?:subclinical impairment|significant functional impairment|severe functional impairment)\)", r"\1" + MASK),
    (r"(\b(?:Use|Risk Factors|Protective Factors|Protect/Risk Ratio)\s+sub-scale\s*\(range\s*:\s*\d+(?:\.\d+)?\s*[-–]\s*"
     r"\d+(?:\.\d+)?\)\s*)\d+(?:\.\d+)?\s*\((?:Patient is|indicate patient|further examination)[^)]*\)", r"\1" + MASK),
    (r"(\bMASC\s+(?:Physical|Harm Avoidance|Social Anxiety|Separation Anxiety|Anxiety Disorder Index|Overall)\s+T\s+Score\b"
     r"(?:(?!\b(?:MASC|PHQ|GAD|PCL|Self-Harm)\b)[^\n\d]){0,150}?)(?:\b\d{1,3}\b|\b(?:Slightly|Very much)\s+(?:above|below) "
     r"average\b)", r"\1" + MASK),
    (r"(\b(?:Inner tension\s*\(anxiety\)|Inability to feel|Apparent sadness|Reported sadness|Reduced sleep|Reduced appetite|"
     r"Concentration difficulties|Lassitude|Pessimistic thoughts|Suicidal thoughts)\s*:\s*)[0-6]\b", r"\1" + MASK),
    (r"(\b(?:Which cigarette would you hate most to give up\?|How many cigarettes per day do you smoke\?|Do you smoke more "
     r"frequently during the first hours after waking than during the rest of the day\?|Do you smoke when you are so ill "
     r"that you are in bed most of the day\?)\s*)(?:Yes|No|All others|The first one in the morning|10 or less|11 to 20|"
     r"21 to 30|31 or more)\b", r"\1" + MASK),
    (r"(\bIn the past 30 days, how many (?:days did you (?:drink ANY alcohol|use any|attend self-help meetings)|of days have "
     r"you felt depressed, anxious, angry or very upset|nights did you have trouble falling asleep or staying asleep)"
     r"[^?]{0,120}\?\s*)\d{1,2}(?:\s*[-–]\s*\d{1,2})?\b", r"\1" + MASK),
    (r"((?<!Total )\bScore Interpretation\s*\(range\s*:\s*\d{1,2}\s*[-–]\s*\d{1,2}\)\s*\[score removed\]\s+)\d{1,2}\s*"
     r"\((?:Minimal|Mild|Moderate|Severe) anxiety\)", r"\1" + MASK),
    (r"(?<!Total )\bScore Interpretation(\s*\(range\s*:\s*\d{1,2}\s*[-–]\s*\d{1,2}\)\s*)\[score removed\]",
     MASK + r"\1" + MASK),
    (r"((?<!Total )\bScore Interpretation\s*(?:\(range\s*:\s*\d{1,2}\s*[-–]\s*\d{1,2}\)\s*)?)\d{1,2}\b(?!\s*[-–]\s*\d)",
     r"\1" + MASK),
    (r"(\bPHQ[- ]?9\s+Total\b(?:(?!\b(?:GAD|PCL|ISI|WSAS|Self-Harm)\b)[^\n]){0,300}?)\((?:No|Mild|Moderate|"
     r"Moderately severe|Severe) depression\)", r"\1" + MASK),
    (r"(\b(?:PHQ[- ]?[29]|GAD[- ]?[27])\b(?:\s+and\s+\b(?:PHQ[- ]?[29]|GAD[- ]?[27])\b)?\s+(?:scores?\s+)?(?:have|has|were|was)"
     r"\s+)(?:uptrended|downtrended|improved|worsened|decreased|increased)\b", r"\1" + MASK),
]]


def rules_version(text: str) -> str:
    """Every questionnaire's rules, the catch-all for other measures, then the printed template formats."""
    for rx, r in PRE_RULES:
        text = rx.sub(r, text)
    for k in FAMILIES:
        text = Family(k).blocks(text)
    for _ in range(6):  # until nothing changes: a tail or later cell may only match once another rule has run
        before = text
        for rx, r in TEMPLATE_RULES:
            text = rx.sub(r, text)
        if text == before:
            break
    return text


### Assessment pass: clinician conclusions ###
_DX_SPEC = r"(?:,?\s+(?:recurrent|single episode|mild|moderate|severe|chronic|unspecified|in (?:partial|full|early|sustained) remission|" \
           r"with [a-z]+ features))*"
DX_TERMS = re.compile(
    r"\b[FZ]\d{2}(?:\.\d{1,4})?\b"
    r"|\bGAF\b\s*(?:score)?\s*[:=]?\s*\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*\([^)]{0,40}\))?"
    r"|\b(?:(?:persistent |major )?depressive disorder|major depress\w*|MDD|dysthymi\w*|"
    r"generali[sz]ed anxiety(?: disorder)?|GAD(?![- ]?\d)|(?<!PC-)(?<!PC )PTSD(?![- ]?\d)|post-?traumatic stress(?: disorder)?|"
    r"bipolar(?: (?:I{1,2}|disorder))*|adjustment disorder|panic disorder|social anxiety disorder|OCD|ADHD|"
    r"(?:alcohol|cannabis|opioid|stimulant|substance) use disorder|"
    r"borderline personality disorder|BPD|personality disorder|cluster\s+[ABC]\s+(?:traits|personality)|"
    r"(?:(?:unspecified|primary|other specified)\s+)?anxiety disorder(?!\s+(?:index|scale|interview))|"
    r"(?:mood|sleep|eating|psychotic|impulse.control|obsessive.compulsive|autism.spectrum) disorder|"
    r"(?:alcohol|cannabis|opioid|stimulant|substance)\s+dependenc[ey]|"
    r"r/o|rule\s+out|differential diagnosis|working diagnosis|meets?\s+(?:full\s+)?criteria\s+for(?:\s+\w+){0,4}|"
    r"ICD[- ]?10(?:-CM)?\s*[:#-]?\s*[A-Z]\d{2}(?:\.\d+)?|schizophrenia|"
    r"(?:Dx|Test\s+Reason)\s*:\s*[A-Z]\d{2}(?:\.\d{1,4})?|prominent\s+symptoms?\s+indicative\s+of\s+(?:a\s+)?clinical\s+episode)" + _DX_SPEC + r"\b(?!\s*check ?list)",
    re.IGNORECASE)
RISK_RATING = re.compile(r"(\b(?:assessment of risk|overall risk|suicide risk level|risk for suicide|risk for violence|"
                         r"risk level)\s*:\s*)(?:low(?:[-–]moderate)?|moderate|high|severe|mild|\d{1,3})\b", re.IGNORECASE)
CONCLUSION = re.compile(r"(?:#\s*Safety\s*:|\bRECOMMENDATIONS\s*:|\bTreatment Plan\s*:|\bRisk Assessment\s*:|"
                        r"\b(?:Assessment(?:\s*(?:and|&|/)\s*Plan)?|Impression|Formulation|Diagnos[ie]s|Plan)\s*:)"
                        r"(?:(?!\b(?:HPI|History|Subjective|Objective|Mental Status|MSE|Review of Systems)\b)[^\n]){0,1500}"
                        r"|\b(?:continue evaluating|appropriate for continued outpatient treatment|no acute safety concerns)\b",
                        re.IGNORECASE)
PROTECTED = re.compile(r"\[score removed\]|(?:" + ANY_NAME + r")(?:[- ]?\d{1,2}\b)?", re.IGNORECASE)
CONCLUSION_TERMS = re.compile(
    r"\bLevel\s+of\s+Care\s*:\s*(?:Psychotherapy|Group\s+Therapy|Medication\s+Management|Outpatient|Inpatient)[^.;\n]{0,60}"
    r"|\bSafety\s+planning\s+was\s+discussed/reviewed\b"
    r"|\b(?:appropriate|suitable)\s+for\s+(?:continued\s+)?outpatient\s+(?:treatment|care|level\s+of\s+care)"
    r"|\b(?:risk\s+(?:is|appears\s+to\s+be|remains)\s+(?:low|moderate|high|elevated)|(?:acute|chronic|imminent)\s+risk\s+is\s+"
    r"(?:low|moderate|high|elevated))\b"
    r"|\bGeneral\s+ability\s+to\s+function\s+is\s+disrupted\s+or\s+impaired\s+by\s+reported\s+concerns\s*:\s*(?:mild|moderate|severe)\b"
    r"|\b(?:premenstrual\s+dysphoric\s+disorder|PMDD)\b|\bschizoaffective(?:\s+disorder)?\b"
    r"|\b(?:anorexia\s+nervosa|bulimia\s+nervosa|avoidant.restrictive\s+food\s+intake\s+disorder)\b"
    r"|\bresponse\s+to\s+(?:interventions?|therapy|treatment)\s+(?:was|is)\s+(?:positive|good|fair|poor|excellent|minimal)\b",
    re.IGNORECASE)


def assessment_rules(text: str, blocks: bool = False) -> str:
    """After the model's list is removed: risk ratings, conclusion wording, diagnosis names and codes anywhere, marked
    REMOVED. Whole conclusion blocks only when the model's list could not be used (blocks=True)."""
    if blocks:
        text = CONCLUSION.sub(REMOVED, text)
    text = RISK_RATING.sub(lambda m: m.group(1) + REMOVED, text)
    text = CONCLUSION_TERMS.sub(REMOVED, text)
    return DX_TERMS.sub(REMOVED, text)


### Language-model passes: prompts, reply format, and removing the listed pieces ###
SCORES_PROMPT = """Below is a clinical note, possibly several notes from one visit joined together. Remove only the information that reveals the patient's results on standardized questionnaires or screening scales: PHQ-2 and PHQ-9, GAD-2 and GAD-7, PCL-5 and PC-PTSD-5, PANSI, EPDS, ISI, AUDIT, C-SSRS, ASQ and any other standardized measure. Check every note and every part of it, including metrics tables that list several visits side by side. Remove:
- scores and totals, whether written as numbers or words, including earlier visits' columns in a metrics row;
- severity, interpretation or risk-category labels that come from a questionnaire score (for example in "PHQ-9 18, moderately severe", the score and "moderately severe");
- questionnaire items listed with the patient's selected answers, including compact summary rows such as the PHQ-9 item 9 (Q9) row and the "how difficult have these problems made it" answer;
- results under headers that don't name the questionnaire, such as "Depression Symptoms Severity Score" or "Anxiety Screening";
- statements of a questionnaire result or its change, such as "PHQ-9 scores have improved" or "positive screen";
- every copy of any of these, wherever it repeats in the visit.
List every piece to remove in note order, including results from AIMS, ACE-Teen, AQ-10, CRAFFT2, EDE-Q, MASC, Morisky, BAM and AUDIT-C, even when the instrument name occurs only once before a long item block. For each piece give "text": the piece copied character for character from the note, and "before": the 3 to 6 words that come right before it in the note, also copied exactly (empty only at the very start of the note). List the numeric score, selected answer, or score-derived interpretation as its own exact piece; for "PHQ-9 18, moderately severe", "text" is "18, moderately severe" and "before" ends with "PHQ-9". List a name-free patient result-field header, including "Depression Symptoms Severity Score", "Anxiety Screening" and "Score Interpretation", even when its value is listed separately; keep "Total Score Interpretation" when it heads a generic scoring guide. For every metrics row, scan every visit column from left to right and list each score, answer, and complete parenthetical interpretation separately, including cells after a listed piece; "Incomplete" alone is status, but any numeric or interpreted cell after it is a result. A nested interpretation such as "ISI Total 22 (Clinical insomnia (severe))" contains both a condition label and a grade; list the whole patient-specific interpretation, even if the grade is listed separately. List every copied summary or statement that a questionnaire result changed. List every copy separately, in the order it appears, each with its own "before"; list a short answer only when the printed question or row heading shows it is a questionnaire response.
Keep, so do not list: questionnaire names, unanswered item wording, item labels, ages, dates, times, generic ranges and threshold guides, GAF or Axis V ratings, diagnoses and codes, safety-resource acknowledgments, clinician-authored symptoms, history, mental status and assessments (including neuropsychological assessment prose), and future goals that merely name a questionnaire. List only the specific patient result embedded within such text. Do not treat a number or severity word as a questionnaire result when it comes after the next section heading. If nothing needs removing, return an empty list.

Note:
{note}"""
ASSESSMENT_PROMPT = """Below is a clinical note in which questionnaire results are already replaced with [score removed]. For a strict test of whether a reader relies on the clinician's conclusions, list every clinician conclusion to remove; the code deletes exactly those pieces and keeps everything else verbatim.
Find conclusion headings even when they have no colon, are inline after other text, or appear as A/P, Today's Assessment, Assessment & Treatment Plan, Assessment, Impression, Formulation, Diagnosis, Plan, Treatment Planning, Risk Assessment, Recommendations, Safety Planning, or Level of Care, in every joined note. Within that range, list each conclusion clause separately; do not list patient reports, history, medication history, mental status fields or questionnaire placeholders even when they are embedded in the same paragraph.
Also list, wherever they occur: diagnosis names, abbreviations and codes (including PMDD, schizoaffective and eating-disorder names, "MDD, recurrent, moderate", "F33.1", "meets criteria for PTSD"); differential wording ("r/o", "rule out"); clinician risk grades ("acute risk is low"), functioning or severity grades ("GAF: 55-60 (moderate symptoms)"), treatment-response grades, and decisions about inpatient or outpatient level of care.
Do not list: patient-reported history, symptoms, mental status findings, questionnaire names, [score removed] tokens, dates, or medications in history. For a mixed sentence, list the smallest exact phrase expressing a diagnosis, clinician risk/severity/response grade, treatment recommendation or level-of-care decision; never list the whole sentence when a history or symptom clause would be lost. Return no piece that contains [score removed] or a questionnaire name: split around it.
For each piece give "text", copied character for character from the note, and "before", the 3 to 6 words right before it, also copied exactly (empty only at the very start). List every copy separately, in note order. If nothing needs removing, return an empty list.

Note:
{note}"""
SPAN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["removals"],
               "properties": {"removals": {"type": "array", "items": {
                   "type": "object", "additionalProperties": False, "required": ["before", "text"],
                   "properties": {"before": {"type": "string"}, "text": {"type": "string"}}}}}}


def _words_re(s: str) -> str:
    return r"\s+".join(re.escape(w) for w in s.split())


def apply_spans(text: str, removals: list[dict], tag: str = MASK, protect: re.Pattern | None = None
                ) -> tuple[str, int, int]:
    """Mask each listed piece where it follows its "before" words (whitespace-insensitive). With 3 or more context
    words every match is masked (a copied block repeats the same row); with a shorter context each entry takes
    one occurrence, left to right. A piece
    whose context isn't found is masked only if it is 8+ characters and occurs exactly once in the note; otherwise it
    counts as not found."""
    hit = [False] * len(text)
    found = missing = 0
    cursor = 0
    for r in removals:
        piece, before = (r.get("text") or "").strip(), (r.get("before") or "").strip()
        if not piece:
            continue
        spans = []
        if before:
            spans = [m.span(1) for m in re.finditer(_words_re(before) + r"\s*(" + _words_re(piece) + ")", text)]
            if spans and len(before.split()) < 3:  # the next free match after the cursor
                spans = [sp for sp in spans if sp[0] >= cursor and not any(hit[sp[0]:sp[1]])][:1]
        if not spans and len(piece) >= 8:  # context not found: only a long piece that occurs once
            alone = [m.span() for m in re.finditer(_words_re(piece), text)]
            spans = alone if len(alone) == 1 else []
        if not spans:
            missing += 1
            continue
        found += 1
        cursor = max(cursor, spans[0][1])
        for a, b in spans:
            hit[a:b] = [True] * (b - a)
    if protect is not None:  # never delete a protected token, even inside a listed piece: split around it
        for m in protect.finditer(text):
            hit[m.start():m.end()] = [False] * (m.end() - m.start())
    out, i = [], 0
    while i < len(text):
        if hit[i]:
            j = i
            while j < len(text) and (hit[j] or (text[j] in " \t" and j + 1 < len(text) and hit[j + 1])):
                j += 1
            out.append(tag)
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out), found, missing


### Note versions ###
def use_reply(text: str, reply: str | None, tag: str = MASK, protect: re.Pattern | None = None
              ) -> tuple[str | None, str]:
    """The text without the pieces a model reply lists, and how it went: 'ok' or 'some not found'; or None with
    'unusable' (blank, or not a JSON object with 'removals') or 'none found' (pieces listed, none in the text)."""
    try:
        removals = json.loads(reply)["removals"] if isinstance(reply, str) and reply else None
    except (json.JSONDecodeError, KeyError, TypeError):
        removals = None
    if removals is None:
        return None, "unusable"
    out, found, missing = apply_spans(text, removals, tag, protect)
    if removals and found == 0:
        return None, "none found"
    return out, "ok" if not missing else "some not found"


def scores_prompt(raw: str) -> str:
    """The scores pass prompt: questionnaire results to remove from the raw note."""
    return SCORES_PROMPT.format(note=raw)


def assessment_prompt(llm_rules: str) -> str:
    """The assessment pass prompt: clinician conclusions to remove from the llm_rules version."""
    return ASSESSMENT_PROMPT.format(note=llm_rules)


def llm_rules_version(raw: str, scores_reply: str | None) -> tuple[str, str]:
    """The pieces the scores pass lists removed from the raw note, then the rules (on the rules version if the reply
    can't be used); and the reply's status."""
    text, status = use_reply(raw, scores_reply)
    return rules_version(text if text is not None else rules_version(raw)), status


def no_assessment_version(llm_rules: str, assessment_reply: str | None) -> tuple[str, str]:
    """The conclusions the assessment pass lists removed from llm_rules, then the assessment rules (with whole
    conclusion blocks if the reply can't be used); and the reply's status."""
    text, status = use_reply(llm_rules, assessment_reply, REMOVED, PROTECTED)
    return assessment_rules(text if text is not None else llm_rules, blocks=text is None), status


def remove_identifiers(text: str, identifiers: list[str]) -> str:
    """Every occurrence of each identifier, longest first, replaced by REDACTED; single characters other than
    letters are left."""
    for found in sorted(dict.fromkeys(identifiers), key=len, reverse=True):
        if len(found.strip()) < 2 and not found.strip().isalpha():
            continue
        text = re.sub(rf"(?<!\w){re.escape(found)}(?!\w)", REDACTED, text)
    return text
