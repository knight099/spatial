# Pilot plan — TEMPLATE

> **This is a template, not a plan.** Copy it, fill every `TO BE AGREED`, and have the customer's
> engineer and quality lead agree it **before the station is installed**. A field left as
> `TO BE AGREED` means that part is not agreed, and the pilot does not start.
>
> Stage 6A's plan is explicit about why the order matters: a plan written after the data exists is
> not a plan, it is a conclusion with a preface.

## 1. The station

| | |
|---|---|
| Customer and site | TO BE AGREED |
| Bench and station id | TO BE AGREED |
| Product and part numbers | TO BE AGREED |
| Procedure (key and content digest from `core.guidance.loader`) | TO BE AGREED |
| Shift pattern and hours per day the station is used | TO BE AGREED |
| Operators involved (count, and pseudonyms only in every artefact) | TO BE AGREED |
| Edition and licence id (`GET /api/edition/state`) | TO BE AGREED |
| Commissioning sign-off date, per `docs/commissioning.md` | TO BE AGREED |

## 2. The question

**In one sentence:** TO BE AGREED.

One sentence, not a list. A pilot that answers three questions answers none of them well enough to
decide anything, and the falsifying condition below can only be written against one.

## 3. The falsifying condition

**Written before any data exists:** TO BE AGREED.

It must be a threshold on numbers this desk actually produces — the `PilotSummary` fields named in
§5 — and it must be able to come out against the platform. The worked example from the stage plan:

> *If fewer than 85 % of steps reach a machine verdict without operator resolution, or if median
> step time exceeds the paper-instruction baseline, the station is not ready.*

`machine_pass_rate` and `operator_resolution_rate` are counted apart precisely so a condition like
that can be evaluated; do not restate it as one combined "success rate", which hides how often the
desk deferred to a person.

## 4. The paper baseline

| | |
|---|---|
| Measured at this station, before installation, on | TO BE AGREED |
| Method (who timed, how many units, which steps) | TO BE AGREED |
| Median step time | TO BE AGREED |
| p95 step time | TO BE AGREED |
| Observed defect escape rate, if the customer measures one | TO BE AGREED |

Without this there is nothing to compare against, and "the desk felt slower" is not a finding.
Measure it with the paper instructions the operators actually use, not with the procedure file.

## 5. Metrics

**Bearing on the question** — these decide the falsifying condition:

| `PilotSummary` field | Target | Why it bears |
|---|---|---|
| `machine_pass_rate` | TO BE AGREED | TO BE AGREED |
| `operator_resolution_rate` | TO BE AGREED | TO BE AGREED |
| `median_step_s`, `p95_step_s` | TO BE AGREED (against §4) | TO BE AGREED |
| `uncertain_by_reason` | TO BE AGREED | TO BE AGREED |

**Observed only** — recorded and reported, but no target and no bearing on the decision:
`units_started`, `units_completed`, `steps_completed`, `recalibrations`, `advances_blocked`,
`safe_mode_entries`, `surface_disconnects`, `surface_reconnects`, `dwell_activation_rate`,
`fast_phrase_hit_rate`, `defects_by_severity`, `defects_by_disposition`, `logins`.

Separating the two lists in advance is what stops an observed number being promoted to a target
after the fact because it happens to look good.

## 6. Duration and stopping rules

| | |
|---|---|
| Planned duration | TO BE AGREED |
| Minimum units for the numbers to mean anything | TO BE AGREED |
| Who may stop the pilot | TO BE AGREED |

**The safety stopping rule is not negotiable.** Any incorrect `PASS` observed at any point stops the
pilot immediately and becomes a defect report against this platform. An incorrect `PASS` means the
desk recorded that a step was done right when it was not: it is the one failure that makes every
other number in the pilot worthless, because a record that can be wrong in that direction cannot
substantiate anything.

**No safety rule may be relaxed to keep the pilot running.** Not a latency budget, not a tolerance,
not a confirmation, and nothing that produces a `PASS` from anything but a verifier. If the pilot
cannot run within the rules, the report says that — and that is a successful pilot with a negative
answer, not a failed one.

## 7. What the customer gets

- The sealed `ProductionRecord` for every unit built during the pilot, seal included, readable
  through `GET /api/verify/record/{unit_serial}`.
- The telemetry summary (`core.telemetry.pilot.summarise`), and the raw event file if §8 permits it.
- The report, written to [`report-outline.md`](report-outline.md).
- Every measured number from the commissioning walk and the on-station smoke suite.

## 8. Data handling

Agreed in [`retention.md`](retention.md), which is part of this plan and not an appendix to it. It
must be filled in before installation, because two of its questions change what the station is
configured with: whether image evidence may be kept at all
(`content_persistence_enabled`), and where the pseudonym salt lives
(`pilot_telemetry_salt`, held by the customer).

Operators are told what is recorded before their first shift, using
[`consent.md`](consent.md). A pilot that measures people who were not told is not a pilot anybody
can publish.

## 9. Signatures

| Role | Name | Date |
|---|---|---|
| Customer engineering | TO BE AGREED | TO BE AGREED |
| Customer quality | TO BE AGREED | TO BE AGREED |
| Operator representative | TO BE AGREED | TO BE AGREED |
| Vendor | TO BE AGREED | TO BE AGREED |
