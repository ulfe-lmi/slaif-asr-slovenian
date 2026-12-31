# WO0055 certified-run reproduction

Use the [curated v5 plan](0055-curated-v5-32000.md) and
[standalone supplement plan](0055-supplement-mistral-clean-views.md). The
[64,000-source plan](0055-v5-scale8000-clean-refresh.md) is superseded. Its
CPU preflight and the original 64,792-source joint CPU check were aborted.
The 64,000-source GPU launcher was held. Its two render commands and
finalizer never ran.

## Inputs and runtime

Use a fresh user-owned run root. Set these environment variables to paths
in the authorized private environment. Keep the root, checkout directories,
inputs, manifests, reviewer records, WAVs, hardware identifiers and logs
private. Use one shared lock file for every authorized GPU 1 consumer, and
preserve its inode across commands. Never put raw corpus rows, credentials,
machine-specific paths or GPU hardware identifiers in Git or public logs.

| Variable | Required input |
| --- | --- |
| `REPO`, `CHECKOUT_ROOT`, `REFRESH_ROOT` | Repository containing the protocol commits, private detached worktrees directory, and private runtime directory |
| `V5_SOURCE_DIR`, `HOLDOUT_SOURCE_DIR` | Read-only original v5 text and human decisions, and the original independent holdout text and human decisions |
| `PROTECTED_INDEX_DIR` | Pinned hash-only ARTUR-J and FLEURS-v2 indexes from the verified draft inputs |
| `MISTRAL_APPROVAL_DIR` | Exact 794 approved original JSONL rows and original AI review JSONL |
| `BLIND_EVIDENCE_DIR` | The private blinded sample, key, and original reviewer decision file |
| `TTS_PYTHON`, `ASR_PYTHON` | WO0053 Python 3.12 runtime and separate ASR CUDA probe Python, respectively |
| `ASSET_DIR`, `SOX_BIN_DIR`, `SOX_LIB_DIR` | Verified Supertonic 3 snapshot, SoX 14.4.2 binary directory and its library directory |

The synthesis package pins are Supertonic 1.3.1, ONNX Runtime GPU 1.23.2,
NumPy 2.2.6 and soundfile 0.14.0. The ASR probe used PyTorch 2.7.1+cu126.
Use Supertonic 3 revision `724fb5abbf5502583fb520898d45929e62f02c0b` with
asset-tree SHA-256 `c2ef7787750f10636ba30fbe426411802c09fdc0764e2935cca51be42d906136`.
The recipe uses `sl`, eight steps, speed 1.05, batch 32, seed namespace 5501,
and repeatable SoX conversion with `SOX_OPTS=-R`. The renderer verifies GPU 1
against the ASR probe's logical CUDA device 0, checks CUDA primary on each
session and disables automatic provider fallback. Use the same single A100,
one intra-op and one inter-op thread per session, up to eight workers in the
first 88% of length-ordered batches subject to the 160-character guard, and
at most two workers for the long tail. The renderers acquire the shared
exclusive lock for both waves. Finalization runs on CPU with 12 workers
subject to affinity and quota.

The copy commands use `sudo -n cat` only for the four authorized read-only
source files. Use the pinned hash indexes as supplied. No real reference
text, controller data, gate audio, or holdout TTS enters the run.

```bash
set -euo pipefail
umask 077
export REFRESH_ROOT PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SOX_OPTS=-R
export PATH="$SOX_BIN_DIR:$PATH"
export LD_LIBRARY_PATH="$SOX_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

install -d -m 700 "$CHECKOUT_ROOT" "$REFRESH_ROOT" "$REFRESH_ROOT/inputs" \
  "$REFRESH_ROOT/supplement" "$REFRESH_ROOT/supplement/inputs"
touch "$REFRESH_ROOT/gpu1.lock"
chmod 600 "$REFRESH_ROOT/gpu1.lock"

for file in fixed-combined-training-text.local.jsonl whole-file-text-decisions.local.jsonl; do
  sudo -n cat "$V5_SOURCE_DIR/$file" > "$REFRESH_ROOT/inputs/$file"
done
for file in accepted-holdout.local.jsonl accepted-holdout-linguistic-review.local.jsonl; do
  sudo -n cat "$HOLDOUT_SOURCE_DIR/$file" > "$REFRESH_ROOT/inputs/$file"
done
for file in artur-j-public-gate-v1.index.json fleurs-sl-si-test-full-v2.index.json; do
  install -m 600 "$PROTECTED_INDEX_DIR/$file" "$REFRESH_ROOT/inputs/$file"
done
for file in approved-originals.local.jsonl ai-linguistic-review.local.jsonl; do
  install -m 600 "$MISTRAL_APPROVAL_DIR/$file" "$REFRESH_ROOT/supplement/inputs/$file"
done
for file in blinded.local.jsonl blind-key.local.json blind-review-decisions.local.json; do
  install -m 600 "$BLIND_EVIDENCE_DIR/$file" "$REFRESH_ROOT/supplement/$file"
done

git -C "$REPO" fetch origin refs/pull/61/head
WO53=abc317f4e488e53ffaf7779ddfca6250fcf55c95
git -C "$REPO" show "$WO53:scripts/build_slovenian_rate_pairs.py" > "$REFRESH_ROOT/inputs/wo53.py"
chmod 600 "$REFRESH_ROOT"/inputs/*
printf '%s  %s\n' 339f4e96920e399d6abc6fdd762bbb03181a866bef030f001556de0b3e1282c2 \
  "$REFRESH_ROOT/inputs/wo53.py" | sha256sum --check
```

The runners verify all pinned input file digests, the original decisions,
and protected index reference identities before producing acceptance evidence.
The review policy dependency is [PR #62](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/62)
at `a7768b1974af76e3b69683ae549ac89921e726f5`. The WO0053 runtime and helper
dependency is [PR #61](https://github.com/ulfe-lmi/slaif-asr-slovenian/pull/61)
at the exact `WO53` pin above. Neither dependency changes the renderer or
review revision recorded in the historical certificates.

## Recreate text evidence

Run at the exact recorded revisions from clean detached worktrees.
`REPO` must contain the commits listed below. The reproduction utility is
pinned to the first commit that added it. It regenerates and checks the
historical report and pair digests without treating those reports as new
canonical verdicts.

```bash
REPRO=204659d9d03543efce4ca9d317001a9fe4891ff4
STANDALONE=ae735cc70c813f0db4164ae9e50bd579d49ac65f
SELECTOR=17a0917dd42517fba2037a07160c64cde843bc40
SUPPLEMENT=fdff011cd5270d28110526ad32e700db9142153a
CURATED=cddce852a230d68fca2c2ddf714137ca4c7ea320
for rev in "$REPRO" "$STANDALONE" "$SELECTOR" "$SUPPLEMENT" "$CURATED"; do
  git -C "$REPO" worktree add --detach "$CHECKOUT_ROOT/$rev" "$rev"
  chmod 700 "$CHECKOUT_ROOT/$rev"
done

at() (
  rev=$1
  shift
  cd "$CHECKOUT_ROOT/$rev"
  "$TTS_PYTHON" "$@"
)

at "$REPRO" scripts/reproduce_v5_refresh_diagnostics.py v5
at "$REPRO" scripts/reproduce_v5_refresh_diagnostics.py joint
at "$REPRO" scripts/reproduce_v5_refresh_diagnostics.py quarantine
install -d -m 700 "$REFRESH_ROOT/prefix-diagnostics" \
  "$REFRESH_ROOT/prefix-diagnostics/v5" "$REFRESH_ROOT/prefix-diagnostics/joint" \
  "$REFRESH_ROOT/v5-quarantine"
for scope in v5 joint; do
  for file in validation.diagnostic.json review-items.local.jsonl; do
    install -m 600 "$REFRESH_ROOT/recreated-diagnostics/$scope/$file" \
      "$REFRESH_ROOT/prefix-diagnostics/$scope/$file"
  done
done
install -m 600 "$REFRESH_ROOT/recreated-diagnostics/quarantine/exclusions.local.jsonl" \
  "$REFRESH_ROOT/v5-quarantine/exclusions.local.jsonl"

at "$STANDALONE" scripts/preflight_v5_refresh_supplement.py --standalone
at "$SELECTOR" scripts/select_v5_refresh_subset.py prepare
at "$SELECTOR" scripts/select_v5_refresh_subset.py prefix --scope base & base_pid=$!
at "$SELECTOR" scripts/select_v5_refresh_subset.py prefix --scope joint & joint_pid=$!
wait "$base_pid"
wait "$joint_pid"
at "$SELECTOR" scripts/select_v5_refresh_subset.py official --scope base & base_pid=$!
at "$SELECTOR" scripts/select_v5_refresh_subset.py official --scope joint & joint_pid=$!
wait "$base_pid"
wait "$joint_pid"
```

The standalone check requires 792+96. The two unchanged curated canonical
validations require 32,000+96 and 32,792+96. Both curated checks must pass
before starting the curated renderer. The prefix checks are exact diagnostics
and do not substitute for either official result.

## Render, audit and verify

Run with the recorded synthesis approvals and a durable private launcher.
Capture stdout and stderr only in private mode-0600 logs. Shared lock access
is internal to the two renderers. An external launcher must avoid taking the
same lock around these commands.

```bash
CUDA_VISIBLE_DEVICES=1 at "$SUPPLEMENT" scripts/run_v5_refresh_supplement.py render \
  --approved-commit "$SUPPLEMENT" --gpu-python "$ASR_PYTHON" --assets "$ASSET_DIR"
CUDA_VISIBLE_DEVICES="" at "$SUPPLEMENT" scripts/run_v5_refresh_supplement.py finalize --audit-workers 12

CUDA_VISIBLE_DEVICES=1 at "$CURATED" scripts/run_v5_refresh_curated.py render \
  --approved-commit "$CURATED" --gpu-python "$ASR_PYTHON" --assets "$ASSET_DIR"
CUDA_VISIBLE_DEVICES="" at "$CURATED" scripts/run_v5_refresh_curated.py finalize --audit-workers 12
```

The curated renderer produces 128,000 16 kHz mono PCM16 clips in two waves
of 64,000, with 8,000 clips per preset in each wave. The supplement produces
6,336 clips over two waves of 3,168, with 792 per preset. Each bank publishes
its own `training-audio-manifest.local.jsonl` and publishes its private
`certificate.json` last under `$REFRESH_ROOT/v5-32000/audio` or
`$REFRESH_ROOT/supplement/audio`. Compare the manifest digest with its
certificate. Check the per-wave outlier files, exact clip counts and Stage
9 result before consuming any manifest. The curated certificate also requires
the separate supplement digest check before mixed use. A different private
root or runtime receipt can change manifest or certificate byte digests.

[Curated audio result](../data-reports/0055-curated-v5-audio.json) ·
[Supplement audio result](../data-reports/0055-standalone-supplement-audio.json) ·
[Canonical text results](../data-reports/0055-curated-v5-text-validation.json) ·
[Diversity and blind review](../data-reports/0055-text-diversity-and-blind-review.md)

A Stage 9 pass is diagnostic evidence. WO0056 fidelity review and separate
training authorization remain required.
