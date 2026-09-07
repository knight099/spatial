# The factory pilot

Stage 6A built everything a pilot needs to be *measurable* — the edition boundary, the runtime
licence, the feature catalogue, the telemetry model and the on-station smoke suite — and Tasks 1
and 7 were scoped out because a pilot needs a factory. This directory is Task 7's half, written
now so that the paperwork is not what delays the first installation.

**No pilot has run.** Nothing here contains a measurement. There is deliberately no `report.md`:
a report committed before the data exists is the exact failure the plan's own falsifying-condition
rule is written to prevent, so the outline the report must follow lives in
[`report-outline.md`](report-outline.md) and the report itself is created after the pilot, from it.

## The four documents, in the order they are used

| Document | When | What it fixes in place |
|---|---|---|
| [`plan.md`](plan.md) | Agreed with the customer **before** the station is installed | The question, the falsifying condition, the baseline, the stopping rules |
| [`consent.md`](consent.md) | Shown to every operator **before** their first shift on the station | What is recorded about a person, what is not, and what they may ask for |
| [`retention.md`](retention.md) | Agreed with the customer alongside `plan.md` | Which files exist, where, for how long, who may read them, and how they are destroyed |
| [`report-outline.md`](report-outline.md) | **After** the pilot | The order the findings are reported in — incorrect passes first |

`plan.md` is a template with `TO BE AGREED` in every field that is the customer's to fill. Those
markers are load-bearing: a plan that reaches a station with one still in it is not agreed. The
Stage 6A plan that says so is archived in `docs/archive/superpowers-2026-09-06.tar.gz`
(`plans/2026-09-01-stage-6a-factory-pilot.md`, Task 7); [`../STATUS.md`](../STATUS.md) §1 B5 carries
what is still open.

## What the desk can actually measure today

The pilot's numbers come from `core.telemetry.pilot.summarise` over the file
`apps/spatial_server/pilot_runtime.PilotMetrics` appends to. Two settings turn it on —
`pilot_telemetry_enabled` and `pilot_telemetry_salt` — and with either missing the desk records
nothing at all, which is not a fault to be worked around: measuring how long each operator takes is
something a customer agrees to.

Twenty-one event kinds are emitted from verification, the verify runtime, the surface and desk
routes, sign-in, safe mode, dwell, the phrase table and the proactive suggestions. Two —
`suggestion_accepted` and `suggestion_declined` — are emitted by `proactive_accept` and therefore
need `proactive_enabled`. `CLAUDE.md`'s pilot-telemetry table is the authoritative list of what
emits what; this directory does not restate it, because two lists disagree eventually and the one
next to the code wins.

**What it cannot measure, and the report must not claim:** operator satisfaction, error rates on
work the desk never observed, anything about a step whose region the camera could not see (those
are `UNCERTAIN` with an enumerated reason, and the reason is the finding), and time spent away from
the bench. There is no field on `PilotEvent` that could hold a name, a path, an image or an
utterance, and that is asserted by a test over the model's annotations rather than by this
paragraph.
