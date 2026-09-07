# The order the pilot report is written in

> This is the outline, not the report. The report is created **after** the pilot, as
> `docs/pilot/report.md`, by filling this in against one filled-in [`plan.md`](plan.md).
>
> The ordering below is the substance of this file. A report that puts the recommendation first and
> the incorrect passes in an appendix is a sales document; the same facts in this order are a
> finding.

## 0. Header

The station, the dates, the number of units, the procedure key and content digest, the edition and
licence id, and who wrote the report. One table, no prose.

## 1. Measured against the targets

The `PilotSummary` fields §5 of the plan marked as *bearing*, each with its agreed target beside the
measured value, and a plain "met" or "not met". `machine_pass_rate` and `operator_resolution_rate`
stay on separate rows: the plan counted them apart, and combining them here would hide how often the
desk deferred to a person.

Then the *observed only* fields, in one table, with no targets — because they never had any.

## 2. The falsifying condition: met, or not

One sentence, quoting the condition as it was written before installation, then the answer.

If it was met, say so here, before anything explanatory. A pilot that falsifies its own condition and
says so is a successful pilot with a negative answer; a pilot that reinterprets the condition after
seeing the numbers has produced nothing.

## 3. Every incorrect `PASS`

**Before the rest of the findings, and never merged into them.** One subsection each:

- the unit serial and the record id, so the sealed record can be pulled and its seal verified;
- the step, the `ObservationKind`, and what the verifier was looking at;
- what was actually on the bench, and how the error was noticed;
- the physical cause, or "not established" — which is itself a finding;
- whether the pilot was stopped, and when, per the plan's non-negotiable rule.

**If there were none, say "None observed" and then say what would have shown one.** Nobody watching
every step is a limit on that claim, and a report that does not state the limit has overclaimed the
strongest thing it says.

An incorrect `FAIL` is a separate, lesser subsection: expensive, but it cannot ship a bad unit.

## 4. `UNCERTAIN` by category, with a physical cause each

`uncertain_by_reason` is enumerated, so this is a table with one row per reason that occurred, the
count, and — the part that takes the work — the physical cause on *this* bench:
`insufficient_calibration_accuracy` because the projector was knocked, `region_not_reliable` because
a fixture shadowed the region, `sensor_unavailable` because the desk had not seen a clear bench since
the shift started, and so on.

A count with no cause is a number; a cause is an action for the next station. Reasons that never
occurred are listed as not observed, so the reader can tell an absence from an omission.

## 5. What broke, and what the workarounds cost

Every failure, degradation and safe-mode entry, in time order: what happened, how long the station
was down or degraded, what the operators did instead, and the cost of doing it. Include the boring
ones — a recalibration mid-shift, a surface that had to be reopened, a licence that expired at the
wrong hour.

**A workaround with no stated cost reads as a solved problem.** State it in minutes, units, or
"nothing was built for 40 minutes".

## 6. Which open questions were resolved

The list of things a factory answers and a simulator cannot: the five root blockers and the open
items in [`../STATUS.md`](../STATUS.md) §1, which is where the original spec's §17 now lives (the
spec itself is `specs/2026-09-01-spatial-desk-os-design.md` inside
`docs/archive/superpowers-2026-09-06.tar.gz`). For each item touched by this pilot: resolved and how,
partially resolved and what remains, or not reached. Do not add items here that the pilot did not
actually test.

## 7. Recommendation

One of: ship to this customer, ship after named changes, or do not ship. With the named changes, if
any, as a numbered list — each traceable to a finding above by section number.

The recommendation comes seventh because it is the least interesting part of the document to anyone
who has to act on it, and the easiest part to write without evidence.

## 8. What the simulation harness got wrong

Written for this repository rather than for the customer, and the reason this section exists at all:
every place a green suite here disagreed with the bench. A tolerance that held in simulation and not
under a light; a latency that fitted the budget with a simulated camera and not with the real one; a
verifier that had never seen a real frame until this pilot; an assumption in a test fixture that a
real desk does not satisfy.

Each entry names the test file that should have caught it, and whether it now does.

## 9. Attachments

The sealed records and their `verify_seal` results, the telemetry summary (and the raw file only if
[`retention.md`](retention.md) permits its export), the commissioning walk numbers, and the smoke
suite output from the station.
