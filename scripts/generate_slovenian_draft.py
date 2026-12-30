"""WO 0051. Generate unreviewed synthetic text only, never audio or training input."""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import (
    atomic_write_json, atomic_write_jsonl, canonical_json_sha256, load_json,
    metadata_leakage, normalize_record_text, sha256_file, surface_form, validate_text_record,
)

DOMAINS = (
    "potovanje z javnim prevozom", "popravila doma", "delo na vrtu", "učenje v šoli",
    "kulturne prireditve", "občinske storitve", "priprava jedi", "rekreacija v naravi",
)
REGISTERS = (
    ("pogovorna vprašanja ali prošnje", 4, 11),
    ("spontane razlage v pogovoru", 10, 19),
    ("vnaprej pripravljen javni govor", 16, 30),
)
FEATURES = (
    "ujemanje v dvojini", "zanikanje z rodilnikom", "števniki, zapisani z besedo",
    "pogojni odvisniki", "različni skloni ob predlogih", "besedni red naslonk",
)
LINES = 10
ROLE = "synthetic_candidate"
CORPUS = "sl-mistral-draft-v2"
EXPANDED = "sl-mistral-expanded-v1"
EXPANDED_DOMAINS = DOMAINS + (
    "razmere v gorah", "knjižnica in izposoja", "delo v manjši delavnici",
    "gospodarjenje z odpadki", "vreme na podeželju", "življenje ob morju",
    "opazovanje živali", "usklajevanje izmenskega dela", "radijske oddaje",
    "računalniki in povezljivost", "urejanje stanovanja", "nakup na tržnici",
)
EXPANDED_REGISTERS = REGISTERS + (
    ("kratek ukaz ali opozorilo sodelavcu", 4, 10),
    ("pripoved o nepričakovanem preteklem dogodku", 12, 24),
    ("odgovor na vprašanje v radijskem intervjuju", 12, 25),
    ("vljudno nestrinjanje na sestanku", 8, 17),
    ("stvarno pojasnilo s količino, datumom ali časom", 10, 22),
)


def plan(model: str, *, expanded: bool = False):
    domains, registers = (EXPANDED_DOMAINS, EXPANDED_REGISTERS) if expanded else (DOMAINS, REGISTERS)
    for i, domain in enumerate(domains):
        for j, (register, low, high) in enumerate(registers):
            feature = FEATURES[(i * len(registers) + j + i // 2) % len(FEATURES)]
            prompt = (
                f"Napiši {LINES} izvirnih, naravnih in med seboj neodvisnih slovenskih povedi. "
                f"Tema: {domain}. Govorni položaj: {register}. "
                f"Vsaka poved naj ima od {low} do {high} besed in samostojen pomen. "
                f"V več povedih naj se naravno pojavi ta jezikovna značilnost: {feature}. "
                "Skrbno pregibaj besede in pazi na ujemanje. Menjaj besedišče, začetke, skladnjo "
                "in govorne položaje. Ne uporabljaj skupnih uvodov, zaključkov ali obrazcev. "
                "Ne prepisuj primerov. Brez osebnih podatkov, imen, kratic, števk ali oznak "
                "vrstic, skupin in serij. Števila zapiši z besedami. Izpiši samo povedi, vsako "
                "v svoji vrstici s končnim ločilom, brez oštevilčenja, narekovajev ali komentarja."
            )
            prompt += (
                " Vsaka poved naj se začne z drugo besedo. Spreminjaj tudi položaj odvisnikov "
                "in glagolov. Pogojni odvisnik naj sledi glavnemu stavku. Pri prošnjah uporabi tudi "
                "velelnik, pri vprašanjih različne vprašalnice. Izogibaj se ustaljenim frazam. "
                "Izberi različne vidike teme in različne govorce."
            )
            seed = (5300 if expanded else 5200) + i * len(registers) + j
            request = dict(model=model, messages=[dict(role="user", content=prompt)],
                           max_tokens=10240 if expanded else 8192, seed=seed,
                           temperature=0.75, reasoning_effort="low")
            yield domain, register, feature, low, high, request


class IncompleteResponse(RuntimeError):
    """The provider did not return a complete answer. Never use partial text."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def complete(base: str, key: str, payload: dict) -> str:
    parsed = urllib.parse.urlsplit(base)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or not key):
        raise ValueError("Expected HTTPS API base and a separate credential")
    request = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=240) as response:
            choice = json.load(response)["choices"][0]
        if choice["finish_reason"] == "stop" and isinstance(choice["message"]["content"], str):
            return choice["message"]["content"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Chat completion failed with HTTP {error.code}") from None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        raise RuntimeError("Chat completion request or response failed") from None
    raise IncompleteResponse("Incomplete chat completion")


def screen(text: str, low: int, high: int, seen: set[str]) -> str | None:
    if metadata_leakage(text):
        return "metadata"
    if not re.fullmatch(r"[A-ZČŠŽ][^.!?]*[.!?]", text) or any(
        not char.isalpha() and char not in " ,–-’'.!?" for char in text
    ):
        return "format"
    if not low <= len(text.split()) <= high or len(text) > 240:
        return "length"
    if surface_form(text) in seen:
        return "duplicate"
    return None


def generate(folder: Path, model: str, submit, *, expanded: bool = False) -> dict:
    corpus = EXPANDED if expanded else CORPUS
    config = load_json(REPO_ROOT / "configs/data_quality/training_text_v1.json")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    candidates, cells = [], []
    seen = set()
    rejected = Counter()
    for domain, register, feature, low, high, request in plan(model, expanded=expanded):
        seed = request["seed"]
        group = f"draft-{seed}"
        try:
            lines = [normalize_record_text(s) for s in submit(request).splitlines() if s.strip()]
        except IncompleteResponse:
            lines = []
        provenance = dict(model=model, revision=None, seed=seed, prompt_revision=corpus,
                          request_sha256=canonical_json_sha256(request), register=register,
                          requested_feature=feature, output_sha256=canonical_json_sha256(lines))
        before = len(candidates)
        for n, text in enumerate(lines, start=1):
            reason = screen(text, low, high, seen) if n <= LINES else "excess"
            if reason:
                rejected[reason] += 1
                continue
            uid = f"{group}-{n:02}"
            row = dict(schema_version="2.0", language="sl-SI", partition_role=ROLE,
                       spoken_text=text, target_text=text, candidate_id=uid, source_type="generated_text",
                       source_id=uid, source_family_id=group, utterance_family_id=group,
                       template_family_id=None, domain=domain, phenomena=[], entities=[],
                       license="unverified-local-review-only", generation=provenance)
            validate_text_record(row, expected_role=ROLE, config=config)
            candidates.append(row)
            seen.add(surface_form(text))
        cells.append(dict(domain=domain, register=register, feature=feature,
                          generated=len(lines), retained=len(candidates) - before))
        atomic_write_json(folder / f"{group}.local.json", dict(request=request, lines=lines))
    output = folder / "candidates.local.jsonl"
    atomic_write_jsonl(output, candidates)
    summary = dict(corpus_id=corpus, requested=len(cells) * LINES, generated=sum(c["generated"] for c in cells),
                   retained=len(candidates), accepted=0, rejected=dict(rejected), retries=0,
                   missing_cells=sum(c["generated"] == 0 for c in cells),
                   draft_shortfall=sum(max(0, 8 - c["retained"]) for c in cells),
                   cells=cells, manifest_sha256=sha256_file(output))
    atomic_write_json(folder / "generation.json", summary)
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Run the separate 160-cell draft plan")
    expanded = parser.parse_args().expanded
    base, key, model = (os.environ["DRAFT_" + name] for name in ("API_BASE", "API_KEY", "MODEL"))
    summary = generate(REPO_ROOT / "runs" / (EXPANDED if expanded else CORPUS), model,
                       lambda payload: complete(base, key, payload), expanded=expanded)
    print(json.dumps({key: value for key, value in summary.items() if key != "cells"}))


if __name__ == "__main__":
    main()
