# WO0056 recovery erratum v1

The original runner enforced its 20-second and 128-token dummy probe limits
as training guards. The locked schedule contains certified items outside
those limits. The delegated strategic reviewer authorized a repair of the
guards and a fresh no-update probe. Resumed optimization requires explicit
review of the corrected evidence and a committed erratum with authorization.

Only the original WO0056 run can use this erratum. Preserve its admission,
immutable lock, one-run claim, original training log and progress, and
complete round-0 recovery marker and state. Resume with `--resume` from that
checkpoint, including optimizer, model, buffers, RNG and OTF cursor. The
erratum adds a separate one-time resume claim, progress stream and rolling
recovery directory. The original lock remains the parent of the final
checkpoint and evaluation. Partial optimizer work after round 0 is discarded.

The amended guards are 336,000 waveform samples at 16 kHz and 131 target
tokens. The CPU verifier uses the pinned tokenizer on all distinct targets
in the exact exposure schedule, verifies both manifest hashes and the plan
digest, derives each deterministic augmentation and bounds its output frame
count. The fresh dummy probe exercises physical batch 2 and four accumulation
passes at the corrected envelope, including OTF, RNNT and no-update recovery.
The erratum records both proof hashes, the revised runner identity, and the
exact original checkpoint and round-0 state hashes.

Membership, schedule, optimizer, RNG restoration, augmentation transforms,
training objective, batch geometry, device and evaluation protocol all retain
their original settings. Evaluate just the final checkpoint. The erratum
authorizes no second diagnostic. A pending review record permits the CPU
lock check and blocks optimization.
