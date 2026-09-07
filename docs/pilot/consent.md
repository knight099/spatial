# What this station records about you

> Read to, and left with, every operator working the pilot station before their first shift. Written
> in the second person on purpose: it is addressed to the person being measured, not to their
> employer.

## The short version

This bench watches the work, not you. It keeps numbers about how the *station* performed and a
signed record of each unit that was built on it. It does not keep video, it does not keep audio, and
nothing it stores carries your name.

## What is recorded

**About each unit:** which steps were checked, what the desk decided (`PASS`, `FAIL` or
`UNCERTAIN`, and for an `UNCERTAIN` the enumerated reason it could not tell), the moment each step
began and ended, any defect raised and what was decided about it, and — if your site agreed to it in
[`retention.md`](retention.md) — a cropped picture of the small rectangle of bench a verdict rested
on. A crop shows that region of the desk, drawn with the region border and the part outline. It is
kept because a verdict nobody can check is not a verdict.

**About the shift:** how many units were started and finished, how long steps took, how often the
desk had to ask a person to decide, how often it lost sight of the bench and had to recalibrate, and
how often a spoken phrase was answered without a model.

**About you:** one thing — a pseudonym. When a step needs a person's authority (resolving an
`UNCERTAIN`, approving a disposition, sealing a unit) your account id is turned into a 12-character
code by a keyed hash, using a key your own site holds. The code is stable for this pilot so that
"the same person resolved these forty steps" is answerable, and it is useless anywhere else: another
site's file cannot be joined to this one to follow you between benches.

## What is **not** recorded

- **No audio.** The listener holds about one second of sound in memory to hear a wake word and
  overwrites it in place. No module in it may open a file or import an audio library, and a test
  parses every one of them to keep that true.
- **No video, and no photograph of you.** Camera frames are processed and dropped. The only images
  that can be kept are the region crops described above, and only when your site enabled them.
- **No transcript.** What you say is not stored in the telemetry file. There is no field on a
  telemetry event that could hold an utterance, a name, a file path or an image — the model forbids
  it and a test asserts it over the model's own fields.
- **No keystrokes, no screen recording, no idle timer.** Time away from the bench is not measured.
- **No performance ranking.** The pilot's question is whether the *station* works, and the numbers
  are per station and per step, not per person. The pseudonym exists so that authority can be
  attributed on a record, which is a quality requirement, not so that people can be compared.

## What you can ask for

- **To see it.** Ask the station's engineer to show you the record for any unit you worked on and
  the telemetry summary for the shift; both are readable and neither is secret from you.
- **To have the desk stop measuring.** Telemetry is a setting, off by default. If it is switched off
  the station still works; the pilot simply has fewer numbers, and the report says so.
- **To say a verdict is wrong.** A `FAIL` you disagree with is a finding, not an argument. Raise it —
  a `FAIL` can only be overturned by an approver, and the record keeps both the original verdict and
  the resolution, on purpose, so nobody can quietly launder one into the other.
- **To stop the pilot.** Any incorrect `PASS` — the desk saying a step was done right when it was
  not — stops the pilot immediately. If you see one, say so; that is the most valuable thing anybody
  can report during a pilot.

## Who to contact

| | |
|---|---|
| Station engineer | TO BE AGREED |
| Site quality lead | TO BE AGREED |
| Operator representative | TO BE AGREED |
| Who holds the pseudonym key | TO BE AGREED (your site, not the vendor) |

## Acknowledgement

I have read what this station records, and I know who to ask.

| Name | Date | Signature |
|---|---|---|
| | | |
