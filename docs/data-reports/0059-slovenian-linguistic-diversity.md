# WO0059 — Pilot service blocker

The pilot is paused before any candidate text was received. The frozen
48-cell plan covers six domains and eight phenomena, with all eight
phenomena and all six domains represented in the first eight calls.
The 576 requested lines are planned capacity. Exactly two generation
requests were attempted, both returned HTTP 502, and 46 cells remain
unattempted. No retries, draft rows, pilot snapshot, admission, or
scale generation resulted.

| Evidence | Binding |
| --- | --- |
| Starting main | `32ee3af9fa70f9da3e6ecf0f37a877d63c2cf4bc` |
| Original runner | `dd3d4d9229958ecf309e33d1544a87c064bde467` |
| First continuation, superseded | `12cfc850cf19dcea9b472fd9007c7ff0fa77e1f1` |
| Frozen plan SHA-256 | `c06f4b2377d26514aa4116305299a6b5135948c898b3e16f5464412664ced88f` |
| Failed receipt SHA-256, first | `886bd27a2723aaded9a63687a1e2b4e30fd5088461f520f47b1e46ad24601d93` |
| Failed receipt SHA-256, second | `fcc974b52f72cfd8c05130c59beb57e82cdaa6c7227bfcd3c7412030b7eaa73e` |

The previous private launcher selected the same configured HTTPS route
and exact model alias as WO0057. The generation request used the same
chat path, JSON request shape, and low reasoning effort. WO0059 changed
the prompt, seeds, line count and output-token cap (12,288 versus 10,240).
WO0057 and WO0059 used different client hosts. Offline comparison
confirmed the original client has a matching provider selector and
normalized base URL with a credential available. Both WO0059 chat checks
ran on the same host as the two failed pilot calls. The first two chat checks did not test the original client. Actual model weights are unknown. The private endpoint, credentials, response bodies and model
alias remain outside Git.

One authorized models GET after a cooldown returned HTTP 200 and
listed the requested alias. A separately authorized one-sentence chat
check at a 1,024-token cap returned HTTP 502 with the allowlisted
category `server_error`. Model listing availability alone does not
establish chat serving availability. The observed status does not identify
the underlying gateway or backend fault.

A second authorized one-sentence check used the same route after a
300-second cooldown and an idle-generator check. It again returned HTTP
502 with category `server_error`. Provider calls stopped. The two
chat checks were separate from the 48 planned pilot cells and contributed
no candidates. The new continuation binds the two pilot failure
receipts and permits at most 46 further calls only after fresh operator
approval. It was tested offline and has not been launched.

A third separately authorized one-sentence check used the original
WO0057 client and its existing matching local credential. Both hosts
were idle before the check. It returned HTTP 502 and `server_error`
with the same 1,024-token cap, reproducing the current chat failure on
both client hosts. No retry or further provider request followed.

## CPU verification

- Python 3.12.15 full unit suite ran 536 tests in 193.964 seconds, with
  527 passed and nine skipped. All six focused tests passed.
- All 180 tracked Python files compiled, all 18 shell scripts passed
  Bash syntax checks, and repository hygiene, Git whitespace and
  six-file artifact and secret scans passed.
- The private original plan and both receipt hashes were validated
  against the committed binding without sending a provider request.
- No GPU, synthesis, training, or data admission checks were run.
