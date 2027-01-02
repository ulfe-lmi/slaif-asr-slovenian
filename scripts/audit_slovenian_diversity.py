"""Report aggregate lexical and structural proxies for the pinned WO0058 bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.review_mistral_diversity import FROZEN_PINS, JOINT_SHA, pinned_helpers
from slaif_asr.real_eval import normalize_sl_asr_text

DUAL = set("sva bova sta midva midve vidva vidve".split())
NEG = set("ne ni nisem nisi nisva nista nismo niste niso nočem nočeš noče nočeva nočeta nočemo nočete "
          "nočejo nikoli nič nihče nikjer".split())
WEAK = set("se si ga jo jih ju mi ti mu ji nam vam jima nama vama me te nas vas".split())
CLITIC = WEAK | set("sem je sva sta smo ste so bom boš bo bova bosta bomo boste bodo bi naj".split())
WH = set("kaj kdo kje kam kod kdaj kako zakaj odkod odkodaj kateri katera katero koliko čigav čigava čigavo".split())
TENS = r"(?:dvajset|trideset|štirideset|petdeset|šestdeset|sedemdeset|osemdeset|devetdeset)"
NUM = re.compile(
    r"(?:nič|en|ena|eno|enega|eni|ene|dva|dve|dveh|dvem|tri|treh|štiri|štirih|pet|petih|šest|šestih|"
    r"sedem|sedmih|osem|osmih|devet|devetih|deset|desetih|"
    r"(?:ena|dva|tri|štiri|pet|šest|sedem|osem|devet)najst(?:ih)?|"
    rf"(?:(?:ena|dva|tri|štiri|pet|šest|sedem|osem|devet)in)?{TENS}(?:ih)?|"
    r"(?:dve|tri|štiri|pet|šest|sedem|osem|devet)?sto|stotih|tisoč|tisočih|"
    r"milijon(?:a|i|e|ov|ih|om)?|milijard(?:a|e|i|o|ah|am)?)"
)
UNIT = re.compile(r"(?:ur(?:a|e|o|i|ah|ama)?|minut\w*|sekund\w*|polnoč\w*|poldn\w*)")
EXPLICIT = r"pardon|hotel sem reči|hotela sem reči|hočem reči|bolje rečeno|natančneje rečeno|naj se popravim"
REPAIR = re.compile(rf"\b(?:mislim|pravzaprav|oziroma|{EXPLICIT})\b")
EXPLICIT_REPAIR = re.compile(rf"\b(?:{EXPLICIT})\b")
COLLOQUIAL = set("ja aha mhm hm no okej ok itak ej joj ma".split())


def measures(rows):
    counts = Counter()
    for row, _ in rows.values():
        text = row["spoken_text"]
        if text != row["target_text"]:
            raise ValueError("Text projections differ")
        normal = normalize_sl_asr_text(text)
        words = normal.split()
        tokens = set(words)
        first = words[0] if words else ""
        pairs = list(zip(words, words[1:]))
        size = len(words)
        counts["<=5" if size <= 5 else "6-11" if size <= 11 else "12-17" if size <= 17 else "18+"] += 1
        question = "?" in text
        counts["question"] += question
        counts["question_ali_a"] += question and first in {"ali", "a"}
        counts["question_wh"] += question and first in WH
        counts["question_other"] += question and first not in WH | {"ali", "a"}
        counts["dual"] += bool(tokens & DUAL)
        for marker in DUAL:
            counts[f"dual_{marker}"] += marker in tokens
        counts["negation"] += bool(tokens & NEG)
        counts["clitic"] += any(x in CLITIC and y in CLITIC and (x in WEAK or y in WEAK) for x, y in pairs)
        counts["numeral"] += any(NUM.fullmatch(word) for word in tokens)
        counts["time"] += any((NUM.fullmatch(x) and UNIT.fullmatch(y)) or
                              (x, y) in {("ob", "pol"), ("četrt", "do"), ("ob", "poldne")} for x, y in pairs)
        counts["bi"] += "bi" in tokens
        counts["ki"] += "ki" in tokens
        counts["broad_repair"] += bool(REPAIR.search(normal))
        counts["explicit_repair"] += bool(EXPLICIT_REPAIR.search(normal))
        counts["colloquial"] += first in COLLOQUIAL
    return {"rows": len(rows), "metrics": {key: {"count": value, "pct": round(100 * value / len(rows), 4)}
                                          for key, value in counts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wo58", type=Path)
    args = parser.parse_args()
    h = pinned_helpers()
    parts = []
    for location, name, pins in (
        ("prior", "v5.local.jsonl", h.PINS),
        ("prior", "supplement.local.jsonl", h.PINS),
        ("frozen", "reviewed-originals.local.jsonl", FROZEN_PINS),
    ):
        path = args.wo58 / location / name
        h.private(path, 0o600)
        raw = path.read_bytes()
        if h.digest_line(raw) != pins[name]:
            raise ValueError("Training text digest mismatch")
        parts.append(raw)
    v5, supplement, addon = map(h.read_rows, parts)
    if ((len(v5), len(supplement), len(addon)) != (32000, 792, 4096)
            or len(v5.keys() | supplement.keys() | addon.keys()) != 36888
            or h.digest_line(h.joins(*parts[:2], h.project(addon))) != JOINT_SHA):
        raise ValueError("WO0058 joint membership mismatch")
    print(json.dumps({"joint_sha256": JOINT_SHA, "prior": measures(v5 | supplement),
                      "wo58_additions": measures(addon)}, sort_keys=True))


if __name__ == "__main__":
    main()
