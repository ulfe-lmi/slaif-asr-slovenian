"""WO0061 metadata-only schedule. This module has no execution backend."""
from __future__ import annotations

import argparse
import hashlib
import json

REVISION = "wo0061-diversity-matrix-v2"
BLOCKS = 8
CELLS_PER_DOMAIN_BLOCK = 8
LINES_PER_CALL = 32
TARGET = 32768
CONDITIONAL_RESERVE = 1667

# Settings are catalog metadata. They are never assembled into prompts.
DOMAINS = (
    ("travel and lodging", ("hostel check-in", "missed connection", "room vacancy", "luggage storage")),
    ("sports commentary and results", ("relay handoff", "league standings", "late equalizer", "rowing finish")),
    ("workplace meetings and projects", ("meeting agenda", "handover gap", "schedule slip", "prototype review")),
    ("market prices and orders", ("bulk order", "price comparison", "delivery adjustment", "stock shortage")),
    ("radio interviews and local events", ("listener call-in", "festival timetable", "guest introduction", "event relocation")),
    ("family plans and everyday coordination", ("school pickup", "shared weekend", "household calendar", "family visit")),
    ("emergency drill coordination", ("assembly point", "practice signal", "attendance check", "drill debrief")),
    ("apartment cooperative decisions", ("common-space vote", "shared expense", "caretaker rota", "notice board")),
    ("lost-property service", ("coat description", "claim window", "found umbrella", "office transfer")),
    ("community orchestra rehearsal", ("section entrance", "tempo change", "stand assignment", "concert lineup")),
    ("amateur astronomy gathering", ("cloud break", "telescope queue", "moon phase", "viewing location")),
    ("oral history collection", ("recording consent", "archival caption", "event chronology", "source comparison")),
    ("small museum operations", ("loan return", "object handling", "caption placement", "gallery rotation")),
    ("workplace induction", ("badge pickup", "mentor assignment", "shift introduction", "room booking")),
    ("childcare scheduling", ("meal schedule", "nap routine", "pickup list", "holiday opening")),
    ("campus student services", ("course transfer", "office hours", "enrolment queue", "room reassignment")),
    ("oral examination logistics", ("candidate order", "waiting room", "time allowance", "results notice")),
    ("court visitor orientation", ("hearing timetable", "public seating", "entrance screening", "room directions")),
    ("patient reception logistics", ("arrival time", "waiting queue", "appointment transfer", "desk opening")),
    ("parcel depot operations", ("locker collection", "damaged box", "sorting delay", "pickup window")),
    ("secondhand exchanges", ("condition inspection", "collection arrangement", "trade offer", "return discussion")),
    ("service cancellation and refunds", ("billing period", "partial refund", "cancellation date", "payment confirmation")),
    ("public consultation", ("speaker queue", "written submission", "deadline extension", "option comparison")),
    ("election-day administration", ("polling room", "queue guidance", "opening time", "staff handover")),
    ("local flood recovery logistics", ("road reopening", "supply handover", "temporary shelter", "cleanup shift")),
    ("industrial quality inspection", ("seal check", "batch report", "gauge discrepancy", "recheck instruction")),
    ("community translation support", ("interpreting appointment", "form explanation", "language choice", "meaning clarification")),
    ("recreation equipment hire", ("helmet fitting", "return time", "deposit receipt", "size exchange")),
    ("archive digitization", ("scan sequence", "folder dating", "catalogue mismatch", "proofing pass")),
    ("intergenerational skill exchange", ("lesson pairing", "tool demonstration", "practice feedback", "session swap")),
    ("visitor handling at animal shelters", ("adoption appointment", "kennel round", "quiet visiting hour", "food donation")),
    ("community weather observation", ("rain gauge reading", "fog report", "temperature comparison", "observation interval")),
)
INTENTS = (
    "short contextual spoken reply", "spontaneous self-repair", "dual verb agreement",
    "adjacent weak clitics", "negated transitive with genitive object",
    "spelled quantities and measures", "conditional with bi", "embedded multi-clause speech",
    "open wh-question", "yes-no or alternative question", "direct or polite request",
    "spontaneous live observation", "single speaker turn in a conversation", "explanatory speech",
    "extended account", "past-tense anecdote",
)


def schedule() -> list[dict]:
    calls = []
    for block in range(BLOCKS):
        for slot in range(CELLS_PER_DOMAIN_BLOCK):
            for position in range(len(DOMAINS)):
                # Rotate opening domains while preserving one visit per slice.
                domain = (position + block + slot) % len(DOMAINS)
                intent = (domain + 2 * slot + block % 2) % len(INTENTS)
                label, settings = DOMAINS[domain]
                serial = len(calls) + 1
                calls.append(dict(call_id=f"wo61-plan-{serial:04}", seed=610000 + serial,
                                  block=block + 1, slice=slot + 1, domain_code=f"D{domain + 1:02}",
                                  domain=label, intent_code=f"P{intent + 1:02}", intent=INTENTS[intent],
                                  setting=settings[(block // 2 + slot + domain) % len(settings)], planned_lines=LINES_PER_CALL))
    return calls


def canonical_bytes(calls: list[dict]) -> bytes:
    return json.dumps(calls, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def summary(calls: list[dict]) -> dict:
    return dict(revision=REVISION, blocks=BLOCKS, domains=len(DOMAINS), intents=len(INTENTS),
                calls=len(calls), planned_lines=sum(cell["planned_lines"] for cell in calls),
                matrix_sha256=hashlib.sha256(canonical_bytes(calls)).hexdigest(),
                target_net_approved=TARGET, reserve_if_validated=CONDITIONAL_RESERVE,
                remaining_if_reserve_validated=TARGET - CONDITIONAL_RESERVE,
                generation_calls_authorized=0, lines_generated=0, rows_approved=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="Print planned metadata instead of the aggregate.")
    args = parser.parse_args()
    calls = schedule()
    print(canonical_bytes(calls).decode() if args.matrix else json.dumps(summary(calls), sort_keys=True))


if __name__ == "__main__":
    main()
