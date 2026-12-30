# Replaying the Slovenian streaming comparison

See [WO 0050](work-orders/0050-slovenian-streaming-comparison.md) and the
[pins](../configs/evaluation/streaming_comparison_v1.json). This is an evaluation
of fixed weights. No parameter updates, selected checkpoint, new ASR parent,
training seeds, language-model rescoring, early stopping or publication.

## Environment

Use a fresh private Linux checkout. Install the two editable Apache-2.0
[NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) checkouts at
`cache_revision` in `.external/NeMo` and `unified_revision` in
`.external/Speech`. Unified needs the buffered script's explicit language
prompt. Keep its Lightning and Hydra versions isolated. NumPy 2.2.6 (BSD-3-Clause)
restores compatibility with the upstream use of `row_stack`. These pins
are local to this experiment. Transitive packages are not fully locked.

```bash
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -e . -e '.external/NeMo[asr]' \
  -r requirements/runtime-cu126.txt -c requirements/runtime-cu126-constraints.txt \
  --index-strategy unsafe-best-match
uv venv --python 3.12 --seed .venv-unified
uv pip install --python .venv-unified/bin/python -e . -e '.external/Speech[asr]' \
  -r requirements/runtime-cu126.txt --index-strategy unsafe-best-match
for v in .venv .venv-unified
do
  uv pip install --python "$v/bin/python" numpy==2.2.6
  uv pip check --python "$v/bin/python"
done
```

Obtain the three public checkpoints at the exact pinned revisions in
`models/checkpoints`. Follow the terms for
[Nemotron 3.5](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
[MediaAtlas](https://huggingface.co/texdata/nemotron-3.5-asr-streaming-slovenian)
and [Unified](https://huggingface.co/nvidia/nemotron-labs-unified-asr-0.6b).
MediaAtlas reports real ARTUR and Common Voice training. Its ARTUR-J overlap
is unknown, so it is an external comparator only. The optional fourth arm
requires the exact Experiment 0031 round 5 local artifact from PR #54.
The runner checks each file digest before model restoration.

## Private inputs

Use the repository gate builder from the checkout root. Keep existing original
gates intact and use a fresh output location for reconstruction. Cache the
pinned FLEURS archives locally first if running offline. Never commit builder
outputs. The ARTUR reconstruction used Ubuntu 22.04 SoX
`14.4.2+git20190427-2+deb11u2ubuntu0.22.04.1`, external to project code.

```bash
build=(.venv/bin/python scripts/build_real_evaluation_gates.py)
HF_HUB_OFFLINE=1 "${build[@]}" --gate fleurs --metadata-root runs/rebuilt
"${build[@]}" --gate artur --include-optional-artur-audio --metadata-root runs/rebuilt
for root in runs/repeatable runs/repeatable2
do
  SOX_OPTS=-R "${build[@]}" --gate artur --include-optional-artur-audio \
    --output-root "$root" --metadata-root "$root"
  grep public_metadata_hash "$root/artur-j-public-gate-v1.metadata.json"
done
```

Both printed digests must match the pinned diagnostic digest. The two builds
can share verified archives and extracted source files. The default SoX
invocation gave different hashes even on repeated trims of one segment.
The repeated builds with `-R` matched each other. All 256 selections matched
the original recording, transcript hash, time bounds, duration, ID and reference
hash, but **zero** reconstructed audio hashes matched the canonical certificate.
This disqualifies both builds as original-gate evidence.

## Replay

The default gate list checks both original certificates. For this run use
the explicitly named diagnostic instead of canonical ARTUR-J. Keep the two
base 320 ms processes separate to reproduce the recorded timing boundaries.
Use the same checkout for both environments or set `PYTHONPATH=$PWD` and
`--runs` to an existing private runs directory when sharing the inputs.
Each output directory is write-once. Never reuse failed or partial output.

```bash
f=fleurs-sl-si-test-full-v2
a=artur-j-sox-repeatable-diagnostic
runner=scripts/compare_streaming_asr.py
.venv/bin/python "$runner" base 320 --gate "$f"
.venv/bin/python "$runner" base 320 --gate "$a"
for ms in 320 160 560 1120
do
  if [ "$ms" != 320 ]
  then
    .venv/bin/python "$runner" base "$ms" --gate "$f" --gate "$a"
  fi
  .venv/bin/python "$runner" mediaatlas "$ms" --gate "$f" --gate "$a"
  .venv-unified/bin/python "$runner" unified "$ms" --gate "$f" --gate "$a"
done
```

Only `aggregate.json` is suitable for export after inspection. Input manifests,
subprocess logs, per-utterance predictions and monitor files remain private.
WER and CER are percentages from corpus edit totals, with the original and
`sl-asr-normalization-v1` views. Nominal milliseconds denote the cache chunk
or buffered chunk plus right context. The two engines have different streaming
implementations. The wall clock covers a full NeMo subprocess including load
and output, excluding preflight and local scoring. RTF divides that time by
audio duration. Do not compare split-process and joint-process timing as pure
decode speed. GPU memory is sampled every 0.5 s, so short spikes can be missed.
