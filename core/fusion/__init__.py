"""Physical / digital fusion: the thing on the desk and the row on the screen (spec §18.5).

**This package is not in the industrial artefact.** `core.editions.manifest.INDUSTRIAL` forbids
it, for the reason `core.computer` is forbidden: fusion has no meaning without a screen a
certified assembly station does not have. The boundary is the file's absence, never a flag.

The shape of this package is one decision repeated everywhere: **a link is a claim, not a
fact.** `core.world.understanding.PerceivedThing` settled the precedent in Stage 5.8 — a label
as `UntrustedText`, bounds as a `RectMM`, a measured `reliable_fraction`, and deliberately
nowhere to write an `Outcome`. A correspondence between a desk object and a screen element is
the same kind of object: it may cause a highlight to be drawn, it may resolve a pronoun, and it
may never be the reason a unit shipped. That is the 11 → 12 gate.

Three consequences, each of which is asserted rather than remembered:

**A link is not a field on a world object.** `core.world.models.WorldObject.identity` is what
the world believes an object *is*; writing a screen row into it would turn a correlation into an
identity, and the next reader would have no way to tell them apart. So `LinkStore` sits *beside*
`SpatialWorld` and nothing in `core/world/` gains a field.

**A confidence is never collapsed.** No threshold in this package turns a confidence into a
boolean, and no judging method returns `bool`. A reader who cannot see the number cannot argue
with the link.

**Both sides need a frame.** A spatial link with no display pose or no desk calibration is not a
low-confidence link — it is not produced at all, and the absence carries an enumerated
`UnlinkedReason`. A guess in a field named like a measurement is the defect this whole
repository is written against.

`core/fusion/` is pure: no `apps`, no `devices`, no `transport`, no `providers`, no socket and no
clock. Time arrives as `now_s`. It does not import `core.verify` either, which is stronger than
it looks — see `core/fusion/models.py` on why evidence travels as a content hash.
"""

from __future__ import annotations

__all__: list[str] = []
