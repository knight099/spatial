# `surface.draw`, and asking a model whether the desk is lying to itself

Two specifications, written 2026-09-07 at the operator's request. They are one document because
they meet at one object: **the raster** — the picture of its own light that the server computes from
the scene and hands to `ProjectorNormalizer`. Part A is about letting an agent add shapes to the desk
without blinding the desk to itself. Part B is about noticing when the prediction and the world have
come apart.

Neither is built. Both are implementable today, on a development desk, with no hardware — which is
unusual in this repository and is most of the argument for doing them now.

**The question that produced them.** "Let the agent invent and paint pixels, so every case is
covered." The answer is that *inventing* is fine and *painting raw pixels* is not, because
`ProjectorNormalizer.normalize()` divides the camera frame by a `NDArray[np.uint8]` of predicted
illumination, per pixel. A shape whose brightness cannot be computed makes that division wrong, and
the things that consume the result are occupancy, drift, marker localisation and **every verifier**.
So the constraint is not a fixed catalogue of shapes. It is that a drawn thing must be *describable
well enough to predict its light*. Part A is how much freedom that actually leaves, which is more than
it sounds.

---

## Part A — `surface.draw`

### What exists already, and is enough for most of it

`rasterize` is not limited to rectangles. It already renders:

* filled boxes for `FILLED_KINDS` (`rect`, `image`) via `fillConvexPoly` over the element's bounds
* **arbitrary polylines** for `outline` and `arrow`, read from `style["points"]` as an element-local
  SVG points string and offset by the element's origin (`_points_mm`)
* ellipses for `ring`, sampled at `RING_SEGMENTS`
* deliberately *nothing* for `text` and `group` — glyphs are a few percent of their box, and a group
  has no ink of its own

So "draw an arbitrary shape on the desk" is already expressible and already predictable. Guidance has
been doing it since Stage 5. What an agent lacks is not expressiveness; it is a **skill that creates
elements at all**. The four `surface.*` skills operate on panels that already exist.

### The one genuine gap: a filled non-rectangular shape

There is no way to fill a polygon. `outline` strokes; `rect` fills a box. Two options, and the choice
should be made explicitly rather than discovered:

**Option 1 — stroked shapes only.** No new `ElementKind`, no raster change, ships in a day. An agent
can draw any outline, any arrow, any ring, any box, any photo, any label. It cannot fill a triangle.

**Option 2 — add a `polygon` kind.** One `ElementKind`, one branch in `_draw`, and it must use
`cv2.fillPoly` rather than `fillConvexPoly` — a concave polygon through the convex call renders
*wrong*, which here means claiming light in a place the projector is dark, which reads back as an
object that is not on the desk. That is precisely the failure mode the module's docstring is built
around, so the test for it is not optional: a concave shape rasterized, and the notch asserted dark.

Recommendation: **ship Option 1, add Option 2 only when something needs it.** CLAUDE.md's rule is that
a new abstraction waits for the second real caller, and guidance chose stroke-and-dash over fill
deliberately, for a lit bench.

### The skill

```python
SkillSpec(
    name="surface.draw",
    tier=RiskTier.reversible,
    capabilities=frozenset({Capability.surface_write}),
    argument_schema={
        "kind": str,          # one of the seven, minus "group"
        "w_mm": float,
        "h_mm": float,
        "x_mm": float,        # a *preference*, not a position — see placement
        "y_mm": float,
        "label": str,         # or "" — becomes `content` for a text element
        "points": str,        # or "" — element-local SVG points, for outline/arrow
        "content_hash": str,  # or "" — for an image, resolved through ContentStore
    },
    handler=draw,
    description="Draw a shape on the desk.",
    reverser=_reverse_draw,   # -> surface.erase(handle_id)
)
```

with `surface.erase` (`reversible`, reverser re-draws from the scalars in the result) and
`surface.list_drawings` (`info`).

Seven decisions, each with the failure it prevents:

**1. Its own id namespace: `agent-`.** Written only through `SceneStore.mutate`, exactly as
`GuidanceController` owns `guidance-`, `ShellController` owns `shell-` and `CastController` owns
`cast-`. Never `set_scene`, which would take the fast loop's `pointer` with it. This is what makes it
*structurally* impossible for an agent to overwrite a work instruction, a part-state stroke, a warning
or a cast pane — not a check that could be forgotten, but a prefix it cannot write outside of.

**2. The position is a preference, not a coordinate.** The handler calls
`core.desk_sense.placement.place` with a `PlacementRequest`, and honours what comes back.
`PlacementDecision` already carries `bounds_m | None`, `honoured_preference` and a `reason`, so a
refusal is readable and a relocation is truthful. Before that, `core.guidance.fit.polygon_restricted`
— a rectangle the customer has declared off-limits must refuse, and checking afterwards is the bug
that module's reuse-map entry warns about. Consequence: an agent cannot place a shape over the desk's
restricted area, cannot place one where nothing would be legible, and cannot cover something already
there, because `place` takes `occupied_by_others`.

**3. No pixels, ever.** An image arrives as a **content hash**, resolved through the existing
`ContentStore` — which validates, re-encodes to PNG and addresses by the hash of the *stored* bytes.
Note that `ContentStore.put` must not be called from `apps/`, and a test asserts its absence: ingest
is an action on a caller's authority, so getting a picture onto the desk is two steps by design, and
the second one is not this skill.

**4. Reversal carries scalars only.** `Reversal(skill="surface.erase", arguments={"handle_id": …})`,
and `erase`'s reverser rebuilds the element from the scalars its own `SkillResult.data` carried —
following `_reverse_move`, which captures `previous_x_m` / `previous_y_m` as floats rather than
capturing the panel. A reverser that held an element would be a second history and would outlive the
session that minted it.

**5. A cap on count and on total area.** `MAX_AGENT_ELEMENTS` and a fraction of the usable desk.
Reached is a refusal with a reason, never an eviction: an agent that can silently push out its own
earlier work cannot be reasoned about, and one that can cover the whole desk has found a denial of
service against the operator's own bench.

**6. `interactive` is not settable.** It stays `False`. An interactive element is a thing a finger can
press, and what a press *does* is a question for a skill registry, not for a drawing call.

**7. No `text` without a size check.** `place`'s `min_legibility` defaults to 0.5, and imagery already
demands 0.55. A label the operator cannot read is not a label.

### What this deliberately does not give an agent

Raw pixels, a `set_scene` call, an `ElementKind` outside the seven, a way to write in another
namespace, a filename, an interactive element, or a position it chose unilaterally. It is a paintbrush
with a described tip — which is what keeps the desk able to subtract its own light.

### Tests that can fail

Bounded both ways, per CLAUDE.md, and each with a mutation to prove it bites:

* a drawn `outline` appears in `rasterize`'s output at its own points **and** the bounding box's four
  edges are dark — the paired negative, since stroking the box is the tempting wrong implementation
* an `agent-` write leaves every `guidance-`, `shell-`, `cast-` and `pointer` element byte-identical,
  and the scene version moves by exactly one
* a draw over `polygon_restricted` refuses, **and** an identical draw a few centimetres away succeeds
  — refusing everything would pass a one-sided test
* `surface.erase` after `surface.draw` returns the scene to its exact prior element set, and
  `DoGateway.undo` on the draw does the same through the journal
* the cap refuses the (N+1)th element and the scene still holds exactly N
* a `content_hash` no `ContentStore` knows is a refusal, not an element with a missing picture
* the registry refuses `surface.draw` if its `reverser` is removed (the registry already enforces this
  for `reversible`; the test asserts the enforcement covers the new skill)

---

## Part B — asking a vision model whether the raster is honest

### What already exists, and why this is *not* a second drift detector

`core/desk_sense/drift.py` is already here, and it is stronger than anything a model can offer: a
four-step coded blob probe, compared against where the current calibration says those blobs should
land, reported as `DriftReport(drift_mm, needs_recalibration, observed_count, confident)` with
`MIN_CONFIDENT_BLOBS = 4` and an explicit "I could not tell" rather than a guess. **Nothing in Part B
may compute a millimetre of drift, and nothing may recommend a recalibration.** That question is
answered, by geometry, with a probe.

What the probe cannot be is *passive*. It projects patterns, so it interrupts the desk, so it runs
every few minutes at best. Between probes, nothing notices that the raster and the world have come
apart.

### What a model can honestly contribute

One thing: **the model already tells us, per detection, how much of it fell on light we trust.**
`PerceivedThing.reliable_fraction` is measured through `normalize.reliable_coverage`, and its own
comment says why it exists — *"a detection over projected glare is a detection of our own light."*

So the signal is available without asking the model anything new:

> When the model reports things whose regions the desk considers unreliable, the desk's prediction of
> its own light disagrees with what the camera got.

That is a **cheap, passive, always-on agreement statistic**, derived from data already flowing, and it
costs nothing extra: `refresh_understanding` is already rate-limited at `vision_advisor_interval_s`
and bounded at `vision_advisor_timeout_s`, already runs in the slow loop, and is already excluded from
`STAGE0_BUDGETS`.

### The shape

A pure function, in `core/desk_sense/agreement.py`:

```python
@dataclass(frozen=True)
class RasterAgreement:
    considered: int              # things with a region to judge
    unreliable: int              # of those, over light we do not trust
    agreement: float | None      # None when `considered` is 0 — not 1.0
    suspect: bool                # below AGREEMENT_FLOOR, with enough samples
    samples_sufficient: bool
```

Taking plain floats and rectangles, **not** a `SceneUnderstanding` — `core/desk_sense/` should not
learn to import `core.world.understanding` for this, the same way `core/agent/context.py` carries four
plain millimetre floats rather than importing `core.surface`. The caller in `perception_cycle` does
the unpacking.

### The three rules that make it safe

**1. It may only ever lower confidence.** `suspect` can push regions toward `Occupancy.unknown`. It
can never mark a region free, never raise a `reliable_fraction`, and never contribute to a `PASS`.
One-directional, so the worst case is a desk that refuses to judge — which is the correct failure.

**2. It may not reach a verdict, and cannot.** `tests/test_stage5_5_architecture.py` asserts that no
module under `core/verify/` imports `ai`, `providers` or `core.listen` **at any scope**. That test is
what keeps "no `PASS` from a language-model output" true, and Part B must not require an exemption.
Since the statistic is computed from `reliable_fraction` — a number `normalize` produced — the model's
*labels* never enter the calculation at all. Only its choice of *where to look* does. Write the
architecture test that asserts this before writing the module: the new module's transitive import
closure contains no provider.

**3. A refusal is not a disagreement.** `SceneUnderstanding` cannot carry both a refusal and things,
by validator. So a timeout yields `considered == 0`, which yields `agreement is None` and
`samples_sufficient is False` — never `0.0`, which would read as total disagreement and would make a
network hiccup look like a moved projector. This is the single most important assertion in Part B, and
the one an implementation is most likely to get wrong.

### What it does when it fires

Publishes a number on `GET /api/desk/state`, and — at most — **requests the existing probe**. It sets
a flag `check_drift` already knows how to answer. It does not recalibrate, does not compute
`drift_mm`, and does not decide anything: a passive statistic that suspects something asks the
authoritative instrument to look.

### Tests that can fail

* an understanding whose things all sit on trusted light gives `agreement == 1.0` and `suspect is
  False`; the same things over untrusted light give a value **below** the floor and `suspect is True`
  — both sides, one fixture apart
* a **refusal** gives `agreement is None`, `samples_sufficient is False`, `suspect is False`; asserted
  as three separate facts, because collapsing any of them to a zero is the defect
* one thing over glare does not trip it — `samples_sufficient` needs a floor, exactly as
  `MIN_CONFIDENT_BLOBS` does
* the architecture test: the new module's import closure holds no `providers`, and — the paired
  positive over the same walk — it *does* import `core.desk_sense.normalize`, so the test is walking a
  real graph rather than an empty one
* `suspect` never widens anything: a property test that occupancy after the check is never *more*
  free than before it

---

## Order, and what blocks what

1. **Part A, Option 1** — no hardware, no new kind, no raster change. It is the first thing that makes
   an agent able to put something new on the desk within the authority model.
2. **Part B** — no hardware. Needs a configured `vision_advisor`, which is a setting and an API key,
   not a bench.
3. **Part A, Option 2** (`polygon` + `fillPoly`) — only when a caller needs a filled shape.

Both are behind **B2**: the gateway answers `503` until a station is provisioned, so `surface.draw`
will be unexecuted on arrival, exactly like the other four `surface.*` skills. That is not a reason to
delay it — it is the same state every skill in the tree is in — but it does mean *"a shape reached the
desk through the gateway"* cannot be claimed until somebody provisions a desk.

And the honest limit on all of it: the raster has never been divided out of a **real** camera frame,
because that needs a projector and a measured calibration (B1). Part A makes the raster describe more
kinds of thing; Part B makes the desk notice when the raster is wrong. Neither makes the raster *true*.
Only the bench does that.
