# Third-party notices

## OpenClaw

`core/computer/observation.py` and `core/computer/outcome.py` adapt designs read from
`openclaw/openclaw` at `main` (2026-09-04): the stale-observation contract
(`ComputerContextEpoch`, `COMPUTER_STALE_OBSERVATION`) and the distinction between an input that
landed and an observation that failed. No code was copied.

OpenClaw is MIT licensed, Copyright (c) 2026 OpenClaw Foundation. Its own guidance profile is tagged
`sourceTag: "cua-driver-rs-v0.20.0"`, so parts of its contract are themselves adapted — check
OpenClaw's `THIRD_PARTY_NOTICES.md` before attributing any of it to OpenClaw alone.
