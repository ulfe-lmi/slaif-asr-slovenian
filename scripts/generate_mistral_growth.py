"""WO0057 text-only Slovenian draft pilot."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
from statistics import median
import subprocess
from threading import Lock
import time
from types import ModuleType
import urllib.error
import urllib.parse
import urllib.request

from slaif_asr.config import REPO_ROOT
from slaif_asr.data_quality import (
    atomic_write_json, atomic_write_jsonl, canonical_json_sha256, load_json,
    normalize_record_text, sha256_file, surface_form, validate_text_record,
)

PRIOR_REV = "55d9d27469a126cb7a64e1691ab51b77ccc46d96"
CORPUS = "sl-mistral-growth-v1"
PROMPT_REV = "wo0057-sl-growth-prompt-v1"
SCALE_PROMPT_REV = "wo0057-sl-growth-prompt-v2"
SCALE_SUFFIX = (
    " Dopolnilo: Prednost imajo neposredne, samostojne povedi brez obveznih pojasnjevalnih "
    "dostavkov, vzročnih zaključkov ali časovnih prehodov. Izmed desetih povedi največ dve "
    "skupaj smeta vsebovati ker, zato ali medtem ko. Menjaj stavčne zgradbe in uporabi "
    "naravne glagolske čase. V pogovornih povedih govori kot udeleženec v konkretnem položaju "
    "in se izogibaj splošnim predlogom v slogu pomočnika. Pred izpisom tiho preveri sklone, "
    "ujemanje in smiselnost logičnih povezav."
)
MODEL_LABEL = "Mistral 5 Nano"
PILOT_CALLS = 32
LINES = 10

DOMAINS = (
    "mestni avtobus in vlak", "poti po podeželju", "kolesarjenje in pešpoti", "stanovanje in soseska",
    "manjša hišna popravila", "gospodinjski aparati", "vrt in sadovnjak", "tržnica in sezonska živila",
    "kuhanje in shranjevanje hrane", "šolske dejavnosti", "knjižnica in branje", "gledališče in lokalna kultura",
    "šport in razgibavanje", "pohodništvo in varnost na poti", "vreme v vsakdanjem življenju", "reke in voda",
    "gozd in gozdne živali", "mestne živali in opraševalci", "odpadki in ponovna raba", "ogrevanje in varčevanje z energijo",
    "občinska uprava in storitve", "javne površine in igrišča", "poštne storitve", "popravila v delavnici",
    "digitalne naprave doma", "dostopnost javnih prostorov", "lokalna zgodovina in dediščina", "obrt in materiali",
    "preprosta fizika v praksi", "rastline in tla", "pomoč sosedom", "prostovoljstvo in skupnost",
)

REGISTERS = (
    ("vprašanje", 4, 17, (
        "pristno vprašanje o kraju ali poti", "vprašanje o razlogu za opaženo spremembo",
        "vprašanje o naslednjem koraku", "vprašanje za razjasnitev konkretne razlike",
    )),
    ("prošnja ali navodilo", 4, 16, (
        "kratko prijazno navodilo za prvo dejanje", "prošnja za pomoč pri skupnem opravilu",
        "kratko opozorilo pred vsakdanjo napako", "praktično navodilo za varno dokončanje opravila",
    )),
    ("vsakdanji pogovor", 5, 20, (
        "naraven odgovor na povabilo", "opazka med skupnim opravilom",
        "razumen predlog pri dogovarjanju", "odziv na nepričakovano manjšo nevšečnost",
    )),
    ("stvarna razlaga", 10, 25, (
        "pojasnilo preprostega vzroka in posledice", "razlaga delovanja znanega predmeta ali postopka",
        "primerjava dveh navadnih možnosti", "pojasnilo koristne vsakdanje navade",
    )),
    ("kratka pripoved", 10, 26, (
        "kratek dogodek, ki se je že zgodil", "nepričakovana podrobnost znanega opravila",
        "odkritje med opazovanjem okolice", "majhna sprememba načrta z razumljivim izidom",
    )),
    ("javno obvestilo", 9, 24, (
        "obvestilo o običajnem poteku storitve", "jasna usmeritev za obiskovalce",
        "pojasnilo dogovora o skupnem prostoru", "obvestilo o začasni praktični ureditvi brez izmišljene novice",
    )),
    ("opis in opazovanje", 9, 24, (
        "opis otipljive podrobnosti", "opažanje preproste spremembe skozi čas",
        "opis razlike v videzu ali delovanju", "opažanje med sprehodom ali opravilom",
    )),
    ("praktičen nasvet", 8, 24, (
        "nasvet ob prvem poskusu", "priporočilo za večjo jasnost ali dostopnost",
        "pojasnjen napotek za manj napak", "uporaben naslednji korak pri vsakdanji težavi",
    )),
)


class Blocked(RuntimeError):
    """Sanitized service failure."""


def cells() -> list[dict]:
    result = []
    for i, domain in enumerate(DOMAINS):
        for j, (register, low, high, situations) in enumerate(REGISTERS):
            for k, situation in enumerate(situations):
                seed = 570001 + i * 32 + j * 4 + k
                prompt = (
                    f"Napiši deset izvirnih, samostojnih slovenskih povedi za glasno branje. Tema: {domain}. "
                    f"Način govora: {register}. Konkretni položaj: {situation}. "
                    f"Vsaka poved naj ima od {low} do {high} besed in izraža naravno govorno dejanje. "
                    "Uporabi živo, idiomatično slovenščino, jasne zveze med dogodki in običajne besede. "
                    "V opisih in razlagah uporabi zanesljiva vsakdanja dejstva ali opažanja. "
                    "Menjaj prve besede, stavčno zgradbo in vidik teme; ne ponavljaj uvodov ali obrazcev. "
                    "Izogibaj se nelogičnim trditvam, samoprotislovjem, prevodnim kalkom in pogojnim stavkom brez razloga. "
                    "Brez izmišljenih novic, imen, osebnih podatkov, strokovnega žargona, oznak ali števk. "
                    "Izpiši samo povedi, vsako v svoji vrstici s končnim ločilom, brez oštevilčenja in komentarjev."
                )
                result.append(dict(call_id=f"growth57-{seed}", seed=seed, domain=domain, register=register,
                                   situation=situation, low=low, high=high, prompt=prompt,
                                   pilot=j == i % 8 and k == (i // 8 + j) % 4))
    return result


def scale_order(matrix: list[dict]) -> list[dict]:
    # Each 32-call block covers every domain, with four calls per register
    # and eight per situation index. Offset zero reproduces the pilot.
    ordered = []
    for offset in range(32):
        for domain in range(32):
            register = (domain + offset // 4) % 8
            situation = (domain // 8 + domain % 8 + offset % 4) % 4
            ordered.append(matrix[domain * 32 + register * 4 + situation])
    return ordered


def prior_generator(path: Path):
    content = subprocess.check_output(
        ["git", "-C", str(path), "show", f"{PRIOR_REV}:scripts/generate_slovenian_draft.py"],
        stderr=subprocess.DEVNULL,
    )
    module = ModuleType("wo0051_pinned_generator")
    exec(compile(content, "<pinned WO0051 generator>", "exec"), module.__dict__)
    return module


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def retry_delay(value: str | None, attempt: int) -> float:
    fallback = 5 * 2 ** (attempt - 1)
    if value:
        try:
            delay = int(value)
        except ValueError:
            try:
                delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = fallback
        return max(fallback, float(delay))
    return float(fallback)


class Transport:
    def __init__(self, base: str, key: str, no_redirect):
        parsed = urllib.parse.urlsplit(base)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment or not key):
            raise Blocked("invalid_private_profile")
        self.url = base.rstrip("/") + "/chat/completions"
        self.key = key
        self.no_redirect = no_redirect
        self.lock = Lock()
        self.until = 0.0

    def send(self, body: bytes) -> dict:
        for attempt in range(1, 4):
            while True:
                with self.lock:
                    delay = self.until - time.monotonic()
                if delay <= 0:
                    break
                time.sleep(delay)
            request = urllib.request.Request(
                self.url, data=body, headers={"Authorization": "Bearer " + self.key,
                                              "Content-Type": "application/json"},
            )
            try:
                with urllib.request.build_opener(self.no_redirect).open(request, timeout=120) as response:
                    choice = json.loads(response.read(2_000_000))["choices"][0]
                value = choice["message"]["content"]
                if choice["finish_reason"] != "stop" or not isinstance(value, str):
                    return {"status": "incomplete", "attempts": attempt}
                return {"status": "complete", "attempts": attempt, "content": value}
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    pause = retry_delay(error.headers.get("Retry-After"), attempt)
                    if attempt < 3 and pause <= 60:
                        with self.lock:
                            self.until = max(self.until, time.monotonic() + pause)
                        continue
                return {"status": f"http_{error.code}", "attempts": attempt}
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                return {"status": "transport_or_response_ambiguous", "attempts": attempt}
        raise AssertionError("unreachable attempt")


def persist_receipt(path: Path, record: dict) -> None:
    atomic_write_json(path, record)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def run_call(folder: Path, cell: dict, model: str, send, screen) -> dict:
    receipt = folder / f"{cell['call_id']}.json"
    revision = cell.get("prompt_revision", PROMPT_REV)
    payload = dict(model=model, messages=[dict(role="user", content=cell["prompt"])],
                   max_tokens=10240, seed=cell["seed"], temperature=0.75, reasoning_effort="low")
    body = json.dumps(payload).encode()
    common = {"request_sha256": digest(body), "call_id": cell["call_id"]}
    if revision != PROMPT_REV:
        common["prompt_revision"] = revision
    persist_receipt(receipt, {**common, "status": "in_flight"})
    started = time.monotonic()
    result = send(body)
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    content = result.pop("content", None)
    if result["status"] == "complete":
        result.update(output_sha256=digest(content.encode()), generated=0, lines=[], rejected={})
        for number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            result["generated"] += 1
            text = normalize_record_text(line)
            invalid = (screen(text, cell["low"], cell["high"], set())
                       if result["generated"] <= LINES else "excess")
            if invalid:
                result["rejected"][invalid] = result["rejected"].get(invalid, 0) + 1
            else:
                result["lines"].append([number, text])
    persist_receipt(receipt, {**common, **result})
    return result


def export(root: Path, pilot: list[dict], config: dict, *, allow_snapshot: bool, checkpoint: str | None = None, previous: Path | None = None) -> dict:
    rows, seen, rejects, statuses = [], set(), Counter(), Counter()
    generated = retries = 0
    for cell in pilot:
        path = root / "calls" / f"{cell['call_id']}.json"
        if not path.exists():
            statuses["not_started"] += 1
            continue
        receipt = load_json(path)
        statuses[receipt["status"]] += 1
        retries += max(0, receipt.get("attempts", 1) - 1)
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
                       generation=dict(model=MODEL_LABEL, revision=None, seed=cell["seed"], prompt_revision=receipt.get("prompt_revision", PROMPT_REV),
                                       request_sha256=receipt["request_sha256"], output_sha256=receipt["output_sha256"],
                                       register=cell["register"], situation=cell["situation"], labels_provisional=True))
            validate_text_record(row, expected_role="synthetic_candidate", config=config)
            rows.append(row)
            seen.add(surface)
    manifest = root / "candidates.local.jsonl"
    aggregate = root / "generation.aggregate.json"
    atomic_write_jsonl(manifest, rows)
    summary = dict(corpus_id=CORPUS, status="DRAFT", requested=LINES * len(pilot), generated=generated,
                   retained=len(rows), accepted=0, retries=retries, call_status=dict(statuses),
                   rejected=dict(rejects), plan_sha256=sha256_file(root / "plan.local.json"),
                   manifest_sha256=sha256_file(manifest))
    atomic_write_json(aggregate, summary)
    if checkpoint is not None:
        if not manifest.read_bytes().startswith((previous / manifest.name).read_bytes()):
            raise Blocked("checkpoint_prefix_mismatch")
        receipts = [sha256_file(root / "calls" / f"{cell['call_id']}.json") for cell in pilot]
        summary["previous_snapshot_sha256"] = sha256_file(previous / "snapshot.json")
        summary["ordered_call_receipts_sha256"] = digest(json.dumps(receipts).encode())
        atomic_write_json(aggregate, summary)
        snapshot(root, manifest, aggregate, name=checkpoint)
    if allow_snapshot and sum(statuses.get(s, 0) for s in ("complete", "incomplete", "in_flight")) == PILOT_CALLS:
        snapshot(root, manifest, aggregate)
    return summary


def snapshot(root: Path, manifest: Path, aggregate: Path, *, name: str = "pilot-snapshot") -> None:
    staging = root / f".{name}.pending"
    staging.mkdir(mode=0o700)
    index = {"plan_sha256": sha256_file(root / "plan.local.json")}
    for source in (manifest, aggregate):
        destination = staging / source.name
        destination.write_bytes(source.read_bytes())
        index[source.name] = sha256_file(destination)
        destination.chmod(0o400)
    atomic_write_json(staging / "snapshot.json", index)
    (staging / "snapshot.json").chmod(0o400)
    staging.chmod(0o500)
    staging.rename(root / name)


def verify_snapshot(folder: Path, plan: Path) -> dict:
    index = load_json(folder / "snapshot.json")
    if (index["plan_sha256"] != sha256_file(plan)
            or any(index[name] != sha256_file(folder / name)
                   for name in ("generation.aggregate.json", "candidates.local.jsonl"))):
        raise Blocked("snapshot_hash_mismatch")
    return load_json(folder / "generation.aggregate.json")


def verify_scale_approval(path: Path, root: Path) -> None:
    relative = path.resolve().relative_to(REPO_ROOT)
    content = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"HEAD:{relative.as_posix()}"],
        stderr=subprocess.DEVNULL,
    )
    if content != path.read_bytes():
        raise Blocked("scale_approval_must_be_committed")
    approval = json.loads(content)
    expected = {"work_order": "0057", "decision": "AUTHORIZE_SCALE", "total_call_limit": 1024,
                "plan_sha256": sha256_file(root / "plan.local.json"),
                "additional_call_limit": 992, "prompt_revision": SCALE_PROMPT_REV,
                "suffix_sha256": digest(SCALE_SUFFIX.encode()),
                "pilot_snapshot_sha256": sha256_file(root / "pilot-snapshot/snapshot.json")}
    if any(approval.get(key) != value for key, value in expected.items()) or not approval.get("decision_provenance"):
        raise Blocked("missing_bound_strategic_scale_authorization")


def run_batch(root, cells_to_run, model, send, screen, workers):
    remaining = iter(cell for cell in cells_to_run
                     if not (root / "calls" / f"{cell['call_id']}.json").exists())
    blocked = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = set()

        def submit_one():
            if (cell := next(remaining, None)) is not None:
                active.add(pool.submit(run_call, root / "calls", cell, model, send, screen))

        for _ in range(workers):
            submit_one()
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                if future.result()["status"] not in {"complete", "incomplete"}:
                    blocked = True
            if not blocked:
                for _ in done:
                    submit_one()
    return not blocked


def scale_workers(receipts: list[dict], cap: int) -> int:
    if any(receipt.get("attempts", 1) > 1 for receipt in receipts):
        return 2
    if all(receipt["status"] in {"complete", "incomplete"} and "elapsed_seconds" in receipt
           for receipt in receipts) and median(receipt["elapsed_seconds"] for receipt in receipts) <= 30:
        return cap
    return min(4, cap)


def scale(root, matrix, model, send, screen, config, max_workers):
    ordered = scale_order(matrix)
    ordered[PILOT_CALLS:] = [
        {**cell, "prompt": cell["prompt"] + SCALE_SUFFIX, "prompt_revision": SCALE_PROMPT_REV}
        for cell in ordered[PILOT_CALLS:]
    ]
    workers = min(4, max_workers)
    previous = root / "pilot-snapshot"
    start = PILOT_CALLS
    first_scale_window = PILOT_CALLS + 128
    boundaries = sorted([first_scale_window, *range(128, len(ordered) + 1, 128)])
    for end in boundaries:
        name = f"checkpoint-{end:04}"
        batch = ordered[start:end]
        start = end
        if (root / f".{name}.pending").exists():
            raise Blocked("incomplete_snapshot")
        if not (root / name).exists():
            if not run_batch(root, batch, model, send, screen, workers):
                raise Blocked("scale_request_failed")
        receipts = [load_json(root / "calls" / f"{cell['call_id']}.json") for cell in batch]
        if any(receipt.get("prompt_revision") != SCALE_PROMPT_REV for receipt in receipts):
            raise Blocked("scale_receipt_prompt_revision_mismatch")
        if any(receipt["status"] not in {"complete", "incomplete", "in_flight"} for receipt in receipts):
            raise Blocked("scale_request_failed")
        if end == first_scale_window:
            window = [load_json(root / "calls" / f"{cell['call_id']}.json")
                      for cell in ordered[PILOT_CALLS:end]]
            workers = scale_workers(window, max_workers)
            continue
        if not (root / name).exists():
            summary = export(root, ordered[:end], config, allow_snapshot=False, checkpoint=name, previous=previous)
        else:
            summary = verify_snapshot(root / name, root / "plan.local.json")
            ordered_hashes = [sha256_file(root / "calls" / f"{cell['call_id']}.json") for cell in ordered[:end]]
            if (summary["previous_snapshot_sha256"] != sha256_file(previous / "snapshot.json")
                    or summary["ordered_call_receipts_sha256"] != digest(json.dumps(ordered_hashes).encode())):
                raise Blocked("checkpoint_receipt_chain_mismatch")
        previous = root / name
        if end > first_scale_window:
            workers = scale_workers(receipts, max_workers)
        elif any(receipt.get("attempts", 1) > 1 for receipt in receipts):
            workers = 2
    return summary


def coordinate(root: Path, model: str, send, screen, *, workers: int, code_revision: str,
               scale_approval: Path | None = None) -> dict:
    matrix = cells()
    pilot = [cell for cell in matrix if cell["pilot"]]
    plan = dict(corpus_id=CORPUS, prompt_revision=PROMPT_REV, code_revision=code_revision, prior_revision=PRIOR_REV,
                alias_sha256=digest(model.encode()), matrix=matrix)
    path = root / "plan.local.json"
    if path.exists():
        existing = load_json(path)
        # A committed scale decision can be added after the pilot commit.
        # It binds the original plan bytes, including the pilot runner revision.
        if scale_approval is not None:
            plan["code_revision"] = existing["code_revision"]
        if existing != plan:
            raise Blocked("frozen_plan_mismatch")
    if not path.exists():
        atomic_write_json(path, plan)
    (root / "calls").mkdir(mode=0o700, exist_ok=True)
    frozen = root / "pilot-snapshot"
    if frozen.exists():
        pilot_summary = verify_snapshot(frozen, path)
        if scale_approval is None:
            return pilot_summary
    if scale_approval is not None:
        if not frozen.is_dir():
            raise Blocked("scale_requires_completed_pilot_snapshot")
        verify_scale_approval(scale_approval, root)
    config = load_json(REPO_ROOT / "configs/data_quality/training_text_v1.json")
    if scale_approval is not None:
        return scale(root, matrix, model, send, screen, config, workers)
    if (root / ".pilot-snapshot.pending").exists():
        raise Blocked("incomplete_snapshot")
    clean = run_batch(root, pilot, model, send, screen, workers)
    return export(root, pilot, config, allow_snapshot=clean)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior-repo", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(2, 9))
    parser.add_argument("--scale-approval", type=Path)
    args = parser.parse_args()
    workers = args.workers or (8 if args.scale_approval is not None else 2)
    if args.scale_approval is None and workers > 4:
        parser.error("Pilot concurrency cannot exceed four")
    root = args.root
    if not root.is_absolute() or root.name != CORPUS or root.parent.name != "runs" or root.resolve() != root:
        raise Blocked("invalid_private_root")
    root.mkdir(mode=0o700, exist_ok=True)
    if root.stat().st_uid != os.getuid() or stat.S_IMODE(root.stat().st_mode) != 0o700:
        raise Blocked("private_root_permissions")
    with (root / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            base, key, model = (os.environ["DRAFT_" + name] for name in ("API_BASE", "API_KEY", "MODEL"))
        except KeyError:
            raise Blocked("missing_private_profile") from None
        if not model:
            raise Blocked("missing_private_profile")
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT):
            raise Blocked("uncommitted_runner")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        prior = prior_generator(args.prior_repo)
        transport = Transport(base, key, prior.NoRedirect)
        result = coordinate(root, model, transport.send, prior.screen, workers=workers, code_revision=revision,
                            scale_approval=args.scale_approval)
        print(json.dumps(result, sort_keys=True), flush=True)
        clean_cells = sum(result["call_status"].get(s, 0) for s in ("complete", "incomplete", "in_flight"))
        return 0 if clean_cells == result["requested"] // LINES else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Blocked as error:
        print(f"WO0057 blocked: {error}", flush=True)
        raise SystemExit(1) from None
    except Exception as error:
        print(f"WO0057 failed: {type(error).__name__}", flush=True)
        raise SystemExit(1) from None
