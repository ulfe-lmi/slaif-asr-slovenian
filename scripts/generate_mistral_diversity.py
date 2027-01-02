"""Generate the bounded WO0059 pilot, one blocking request at a time."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
from types import ModuleType
from urllib import error, parse, request

from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import (
    atomic_write_jsonl, load_json, normalize_record_text, sha256_file,
    surface_form, validate_text_record,
)

PRIOR = "0ecc9dd6957e7f6581c183716cde68d51d6aacf3"
CORPUS = "sl-mistral-diversity-v1"
REVISION = "wo0059-sl-diversity-prompt-v1"
LINES = 12
DOMAINS = (
    "potovanje in nastanitev", "športni komentar in izidi",
    "delovni sestanki in projekti", "cene na tržnici in naročila",
    "radijski pogovori in krajevni dogodki", "družinski načrti in vsakdanji dogovori",
)
PHENOMENA = (
    (2, 5, "Kratki, razumljivi in različni govorjeni odgovori v okoliščinah iz teme; vključuj členke."),
    (6, 16, "Naravno se popravi ali si premisli znotraj ene govorne poteze."),
    (6, 16, "Uporabi jasno glagolsko dvojino in v nizu menjaj čase in spole."),
    (6, 16, "Uporabi vsaj dve zaporedni naslonki, med njima naj bo zaimenska; upoštevaj naravni besedni red."),
    (6, 17, "Uporabi izrecno zanikan prehodni glagol in izrazi njegov premi predmet v rodilniku."),
    (6, 18, "Smiselno izrazi čas, ceno, mero ali količino; števnike izpiši z besedami in jih pravilno sklanjaj."),
    (8, 18, "Uporabi naravni pogojnik z bi; menjaj položaje in stavčno zgradbo."),
    (18, 30, "Napiši tekočo večstavčno pripoved ali odgovor v intervjuju; vključi odvisnik, ki je oziralen, časoven ali izraža poročanje."),
)
REGISTERS = (
    "sproščen pogovor", "odziv na dogajanje", "neposreden dogovor",
    "živahno ustno pripovedovanje", "spontan odgovor v pogovoru", "neformalno ustno poročanje",
)


class Blocked(RuntimeError):
    """Sanitized operator-facing failure."""


def cells() -> list[dict]:
    result = []
    for round_index in range(6):
        for phenomenon, (low, high, instruction) in enumerate(PHENOMENA):
            domain = (round_index + phenomenon) % len(DOMAINS)
            register = REGISTERS[(round_index + 2 * phenomenon) % len(REGISTERS)]
            seed = 590001 + len(result)
            prompt = (
                f"Napiši dvanajst izvirnih govorjenih slovenskih povedi. Tema je {DOMAINS[domain]}. "
                f"Način govora je {register}. {instruction} Vsaka poved naj ima od {low} do {high} besed "
                "in najmanj šest znakov ter naj bo razumljiva sama zase. Uporabi naravno knjižno pogovorno "
                "slovenščino in pravilne č, š in ž. Pred izpisom tiho preveri sklone, ujemanje in smisel. "
                "Menjaj začetke, vsebino in skladnjo. Ne dodajaj ponavljajočih se uvodov, pojasnjevalnih "
                "zaključkov ali enakih stavčnih obrazcev. Brez imen, osebnih podatkov, števk, okrajšav, "
                "oznak in nevarnih nasvetov. Izpiši samo povedi, vsako v svoji vrstici s končnim ločilom."
            )
            result.append(dict(call_id=f"diversity59-{seed}", seed=seed, domain=DOMAINS[domain],
                               domain_code=f"D{domain + 1:02}", phenomenon=f"P{phenomenon + 1:02}",
                               register=register, low=low, high=high, prompt=prompt))
    return result


def pinned_growth(repo: Path):
    code = subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{PRIOR}:scripts/generate_mistral_growth.py"],
        stderr=subprocess.DEVNULL,
    )
    module = ModuleType("wo0057_pinned_generation")
    exec(compile(code, "<pinned WO0057 generator>", "exec"), module.__dict__)
    return module


def serial_transport(base: str, key: str, no_redirect):
    url = parse.urlsplit(base)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or not key):
        raise Blocked("invalid_private_profile")
    opener = request.build_opener(no_redirect)

    def send(body: bytes) -> dict:
        req = request.Request(base.rstrip("/") + "/chat/completions", data=body,
                              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=180) as response:
                choice = json.loads(response.read(2_000_000))["choices"][0]
            text = choice["message"]["content"]
            if choice["finish_reason"] != "stop" or not isinstance(text, str):
                return {"status": "incomplete"}
            return {"status": "complete", "content": text}
        except error.HTTPError as exc:
            return {"status": f"http_{exc.code}"}
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return {"status": "transport_or_response_ambiguous"}

    return send


def prepare(root, growth, revision):
    path = root / "plan.local.json"
    plan = dict(corpus_id=CORPUS, code_revision=revision, prompt_revision=REVISION,
                prior_growth_revision=PRIOR, prior_screen_revision=growth.PRIOR_REV,
                lines_per_call=LINES, max_tokens=12288, reasoning_effort="low",
                temperature=0.75, matrix=cells())
    if not path.exists():
        growth.persist_receipt(path, plan)
    elif load_json(path) != plan:
        raise Blocked("frozen_plan_mismatch")
    return plan


def verify_recovery(root, path, plan):
    relative = path.resolve().relative_to(REPO_ROOT)
    committed = subprocess.check_output(
        ["git", "show", f"HEAD:{relative.as_posix()}"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL,
    )
    if committed != path.read_bytes():
        raise Blocked("recovery_must_be_committed")
    recovery = json.loads(committed)
    receipts = [root / "calls" / f"{cell['call_id']}.json" for cell in plan["matrix"][:2]]
    expected = dict(work_order="0059", decision="SKIP_TWO_FAILED_CELLS", call_limit=48,
                    remaining_call_limit=46, parent_runner_revision=plan["code_revision"],
                    plan_sha256=sha256_file(root / "plan.local.json"),
                    failed_status="http_502", failed_receipt_sha256=[sha256_file(path) for path in receipts])
    if recovery != expected or any(load_json(path)["status"] != "http_502" for path in receipts):
        raise Blocked("recovery_binding_mismatch")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", plan["code_revision"], "HEAD"],
                              cwd=REPO_ROOT, capture_output=True)
    if ancestor.returncode:
        raise Blocked("recovery_parent_not_ancestor")
    return frozenset(receipts)


def run_pilot(root, plan, approval, model, send, prior, growth, *, recovery_receipts=frozenset()):
    if approval != sha256_file(root / "plan.local.json"):
        raise Blocked("pilot_approval_hash_mismatch")
    frozen = root / "pilot-snapshot"
    if frozen.exists():
        return growth.verify_snapshot(frozen, root / "plan.local.json")
    if (root / ".pilot-snapshot.pending").exists():
        raise Blocked("incomplete_snapshot")
    folder = root / "calls"
    folder.mkdir(mode=0o700, exist_ok=True)
    spec = [(cell, folder / f"{cell['call_id']}.json") for cell in plan["matrix"]]
    if set(folder.glob("*.json")) - {path for _, path in spec}:
        raise Blocked("unexpected_call_receipt")
    receipts = {path: load_json(path) for _, path in spec if path.exists()}
    if any(record["status"] not in {"complete", "incomplete"}
           and (path not in recovery_receipts or record["status"] != "http_502")
           for path, record in receipts.items()):
        raise Blocked("previous_call_unresolved")
    for cell, path in spec:
        if path in receipts:
            continue
        payload = dict(model=model, messages=[dict(role="user", content=cell["prompt"])],
                       seed=cell["seed"], max_tokens=plan["max_tokens"],
                       temperature=plan["temperature"], reasoning_effort=plan["reasoning_effort"])
        body = json.dumps(payload).encode()
        record = dict(call_id=cell["call_id"], prompt_revision=REVISION, request_sha256=growth.digest(body))
        growth.persist_receipt(path, {**record, "status": "in_flight"})
        terminal = send(body)
        status = terminal["status"]
        record["status"] = status
        if status == "complete":
            content = terminal["content"]
            lines = [(number, normalize_record_text(line)) for number, line in enumerate(content.splitlines(), 1)
                     if line.strip()]
            record.update(output_sha256=growth.digest(content.encode()), generated=len(lines), lines=[], rejected={})
            rejected = Counter()
            for index, (number, text) in enumerate(lines):
                invalid = ("excess" if index >= LINES else "length" if len(text) < 6
                           else prior.screen(text, cell["low"], cell["high"], set()))
                if invalid:
                    rejected[invalid] += 1
                else:
                    record["lines"].append([number, text])
            record["rejected"] = dict(rejected)
        growth.persist_receipt(path, record)
        if status not in {"complete", "incomplete"}:
            raise Blocked(status)
        receipts[path] = record
    return export(root, spec, receipts, growth)


def export(root, spec, receipts, growth):
    config = load_json(REPO_ROOT / "configs/data_quality/training_text_v1.json")
    rows, seen = [], set()
    rejects, statuses = Counter(), Counter()
    generated = 0
    for cell, path in spec:
        receipt = receipts[path]
        statuses[receipt["status"]] += 1
        generated += receipt.get("generated", 0)
        rejects.update(receipt.get("rejected", {}))
        for number, text in receipt.get("lines", []):
            surface = surface_form(text)
            if surface in seen:
                rejects["duplicate"] += 1
                continue
            uid = f"{cell['call_id']}-{number:02}"
            row = dict(schema_version="2.0", language="sl-SI", partition_role="synthetic_candidate",
                       spoken_text=text, target_text=text, candidate_id=uid, source_type="generated_text",
                       source_id=uid, source_family_id=cell["call_id"], utterance_family_id=uid,
                       template_family_id=None, domain=cell["domain"], phenomena=[], entities=[],
                       license="unverified-local-review-only",
                       generation=dict(model="Mistral 5 Nano", revision=None, seed=cell["seed"],
                                       prompt_revision=REVISION, request_sha256=receipt["request_sha256"],
                                       output_sha256=receipt["output_sha256"], register=cell["register"],
                                       phenomenon=cell["phenomenon"], domain_code=cell["domain_code"],
                                       labels_provisional=True))
            validate_text_record(row, expected_role="synthetic_candidate", config=config)
            rows.append(row)
            seen.add(surface)
    manifest = root / "candidates.local.jsonl"
    aggregate = root / "generation.aggregate.json"
    atomic_write_jsonl(manifest, rows)
    summary = dict(corpus_id=CORPUS, status="DRAFT", requested=LINES * len(spec), generated=generated,
                   retained=len(rows), accepted=0, retries=0, call_status=dict(statuses), rejected=dict(rejects),
                   plan_sha256=sha256_file(root / "plan.local.json"), manifest_sha256=sha256_file(manifest),
                   ordered_call_receipts_sha256=growth.digest(json.dumps([sha256_file(p) for _, p in spec]).encode()))
    growth.persist_receipt(aggregate, summary)
    growth.snapshot(root, manifest, aggregate)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--growth-repo", type=Path, required=True)
    parser.add_argument("--draft-repo", type=Path)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare", action="store_true")
    phase.add_argument("--approved-plan-sha256")
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    if args.recovery and args.prepare:
        parser.error("--recovery requires the approved original plan hash")
    root = args.root
    os.umask(0o077)
    if not root.is_absolute() or root.name != CORPUS or root.parent.name != "runs" or root.resolve() != root:
        raise Blocked("invalid_private_root")
    root.mkdir(mode=0o700, exist_ok=True)
    if root.stat().st_uid != os.getuid() or stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise Blocked("private_root_permissions")
    with (root / ".serial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT):
            raise Blocked("uncommitted_runner")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        growth = pinned_growth(args.growth_repo)
        recovery_receipts = frozenset()
        if args.recovery:
            original = load_json(root / "plan.local.json")
            plan = prepare(root, growth, original["code_revision"])
            recovery_receipts = verify_recovery(root, args.recovery, plan)
        else:
            plan = prepare(root, growth, revision)
        digest = sha256_file(root / "plan.local.json")
        if args.prepare:
            print(digest, flush=True)
            return
        if args.approved_plan_sha256 != digest:
            raise Blocked("pilot_approval_hash_mismatch")
        if args.draft_repo is None:
            raise Blocked("missing_pinned_draft_repository")
        base, key, model = (os.environ.get("DRAFT_" + name) for name in ("API_BASE", "API_KEY", "MODEL"))
        if not (base and key and model):
            raise Blocked("missing_private_profile")
        prior = growth.prior_generator(args.draft_repo)
        send = serial_transport(base, key, prior.NoRedirect)
        print(json.dumps(run_pilot(root, plan, digest, model, send, prior, growth, recovery_receipts=recovery_receipts), sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Blocked as exc:
        raise SystemExit(f"WO0059 blocked: {exc}") from None
    except Exception as exc:
        raise SystemExit(f"WO0059 failed: {type(exc).__name__}") from None
