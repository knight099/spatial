# Plan 04 — Action selection, as a basis ladder

Written 2026-09-06, the fourth item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md).
It replaces the proposed Plan 07, whose defect the review stated as:

> **Plan 07's ladder puts MCP above accessibility.** For *observation* that inverts trust: an
> accessibility tree is the application's own statement (`Basis.tree`); an MCP server is a third
> party whose output is `UntrustedText`. The ladder must carry a **basis downgrade** a caller can
> refuse on, rather than being a silent preference. MCP above pixels for *action* is fine.

Two things came out of measuring the tree, and both are stronger than that.

**There is no accessibility action rung to be above.** `core.computer.tree.AccessibilityTree` is
`available`, `snapshot`, `find`, `window_origin_px` — four methods, all reads. Neither
`providers/accessibility/macos.py` nor `providers/accessibility/atspi.py` has a method that presses,
activates, sets a value or performs an action, and neither imports an API that could. So the
proposed ladder's top two rungs are one rung and a category error: accessibility is an *observation*
lane, and Plan 03 already settled that MCP has no rung on the observation side at all.

**And nothing in the tree selects.** No module under `core/`, `apps/`, `ai/` or `providers/`
composes a `SkillRequest` naming `computer.click`, `computer.move`, `computer.focus_window` or
`browser.click`. The only thing that names a skill at all is
`core.listen.agent.BoundedAgent`, which reads names off `DoGateway.describe` and produces a request
the gateway may still refuse. There is no selection site, so there is nothing today whose behaviour
a selector would change.

**Verdict: the ladder is a specification, not a module — yet.** Section 5 says what has to be true
before it becomes one, and section 6 records the two prose overclaims this plan fixed.

## 1. The rungs, and how many a desk can actually reach

Ordered by how strongly the desk can say *what it acted on*. This is the ordering `core.fusion`'s
`BASIS_CEILING` uses — rank by **why** the desk believes something, in non-overlapping bands, never
by a tuned score.

| Rung | Skill | Names its target by | Reachable on a desk today? |
|---|---|---|---|
| **operator** | none — a person is asked | a person's own eyes | always; it is the floor and it is not a skill |
| **element** | `browser.click` / `browser.fill` | an element handle from `BrowserBroker` | **no** — `core.computer.browser.Browser` has no adapter |
| **window** | `computer.focus_window` / `computer.close_window` | a window handle from `AppBroker` | **no** — `core.computer.apps.WindowHost` has no adapter |
| **delegated** | `mcp.call` | a tool handle from `McpBroker` | **no** — Plan 03 is a design; nothing is built |
| **coordinate** | `computer.click` / `move` / `drag` | a pixel in a named observation | only on a **commissioned** station with a mapping at `MappingBasis.identity_verified`, which per Plan 01 nothing headless can earn |

So: **one rung has an implementation, and it is the weakest one, and on this machine it is refused
by name.** A selector written today would choose between one option and a refusal. That is the
`CLAUDE.md` rule about speculative interfaces, arriving with a worked example — *"only when two real
callers need it; write the second caller first"*.

Note what the ordering is **not**. It is not "most reliable first" and not "cheapest first". It is
*what the desk can say afterwards*: a click on an element handle acted on the thing the application
itself named; a click at a coordinate acted on whatever was under that coordinate, which is why
`core.computer.observation` makes the three coordinate skills carry a `screen_version` and why
`ActionResult` has `unobserved` in it. The rung and the strength of the after-the-fact claim are the
same fact.

## 2. Delegated sits above coordinate, and that is not a contradiction

The review permits it — "MCP above pixels for *action* is fine" — and it is worth saying why,
because it looks like the trust inversion Plan 03 refused.

An MCP server's *statement* is a third party's assertion, which is why it arrives as
`UntrustedText(source=mcp_server)` and gets no `Basis`. An MCP server's *action* is something the
station's own operator installed, catalogued at commissioning and approved by tool name, executed
through `mcp.call` at `RiskTier.consequential` with an explicit confirmation. Those are different
questions. Believing a claim needs the claim's provenance; taking an action needs the *authority* to
take it, and the gateway is where authority is decided.

The asymmetry has a name in this tree already: `providers/accessibility/base.py` raises for
`no_adapter` and defers the other two reasons to `available`, because **reading a screen degrades
and driving one does not**. Same principle here. A weaker observation lane still tells you
something; a weaker action lane hits something else.

## 3. The contract: a floor, stated by the caller, refused rather than silently taken

Not a preference order the desk walks down. Three properties, each with a precedent in the tree:

**The caller states the weakest rung it will accept.** `PointerMapping.is_sufficient_for` and
`CalibrationAccuracy.is_sufficient_for` are both this shape: the *caller* names a tolerance, and an
unmeasured accuracy fails it however loose the tolerance is. A selection request that omits its
floor is not a request with a permissive default — it is malformed, for exactly the reason
`PointerMapping.scale` has no default.

**A rung below the floor is a refusal carrying which rung was available.** Not `None`, not an empty
result, not the next rung down. `core.agent.router.ModelRouter` is the precedent and its docstring
is the argument: *"An unconfigured route refuses. It does not fall back to a weaker model, and it
does not return an empty answer."* Falling back here means an operator who asked the desk to press
the button their application named getting a click at a coordinate instead — right most of the time,
and wrong in the one way that lands on whatever is next to it.

**The selection is advisory and acts on nothing.** It returns a skill *name* and a reason. It never
holds a callable, never holds a handle, and executing what it named is still a `SkillRequest`
through `DoGateway`, refused independently on tier, capability, `SkillGate`, confirmation and then
every broker gate in `GatedPointer._may_act`. A selector that could act would be a second authority
path, and *"nothing acts on the host except through `DoGateway`"* would need an exception again — the
sentence that only became true without one when `SpatialToolRegistry.project()` was deleted.

Two things follow that are worth stating as rules rather than leaving to be inferred:

- **A rung a station has not commissioned is absent, not attempted.** `CommissioningRecord.permits`
  already refuses by *skill name*, and `pointer_group` returns `None` on four different absences. A
  selector must read those and drop the rung, so "we cannot" and "we tried and it failed" stay
  different answers — the `Occupancy.unknown` rule on a fourth surface.
- **No rung is chosen from an untrusted assertion.** Plan 03's rug-pull defence applies unchanged: a
  tool's `readOnlyHint` / `destructiveHint` decides nothing, and the read/act split is declared by
  the station's catalogue. A ladder that could be climbed by a server describing itself is a ladder
  a third party owns.

## 4. What must never appear

- **No fourth three-valued outcome enum.** `ActionOutcome` is `worked` / `failed` / `unobserved` and
  answers "what did the desk's action do". A selection answers "which lane may the desk use" and is
  a different question; giving it PASS-shaped or `worked`-shaped members is how the Stage 11 gate
  erodes. The strings `"PASS"` / `"FAIL"` / `"UNCERTAIN"` stay absent from `core/computer/`.
- **No `Basis` on the action side.** `Basis` has three members and they are all about where a
  *claim* came from. A selection is not a claim about the screen.
- **No new `STAGE0_BUDGETS` row.** Selection is arithmetic over what is already known. If it ever
  needs a bound, that bound is an instrument, like `computer_pointer_tolerance_px` and
  `computer_action_lock_timeout_s`.
- **No `resume`, `arm` or `retry_at_a_lower_rung`.** Review item 4: `EmergencyStop` has `engage` and
  no way back except a restart. A selector that retried down the ladder after a refusal would be
  re-deriving the operator's authority from a machine's disappointment.

## 5. When this becomes a module

The trigger is a **second reachable rung**, and it is the same trigger Plan 02 recorded for
`ObservationProvider`: write the second caller first, then extract.

Plan 05 (`WindowHost` adapter) or Plan 06 (`Browser` adapter) lands one. At that point a desk can
genuinely choose — `computer.focus_window` on a window handle, or `computer.click` at a coordinate —
and the module to write is a pure `core/computer/selection.py`: an `ActionLane` StrEnum in the order
of section 1, a frozen `SelectionRequest` carrying a required floor, a frozen `Selection` carrying a
lane, the skill name and a reason, a `SelectionRefused` enumerating why (`below_floor`,
`not_commissioned`, `no_adapter`, `no_observation`), and one function over them. No I/O, no clock,
no handle.

Until then the ladder lives here, in this document and in the refusals that already implement its
bottom rung — and that is the honest state rather than a package no desk can reach, which per Plan
00's eighth drift item is the mistake `core/sdk/` and `core.input.host` already made once.

## 6. What this plan changed

Two prose sites claimed something the code cannot do, in the same sentence, copied from one to the
other:

- `providers/accessibility/base.py` — *"a working way to enumerate and activate another
  application's controls"*. Now says enumerate, states the four read methods, and says there is no
  accessibility action lane, so a reader looking for one stops here instead of going to look.
- `core/editions/manifest.py`, the `providers.accessibility` exclusion comment — same sentence. Now
  says enumerate, and says why the exclusion is still right for a weaker reason: what a factory
  station must not ship is a reader of another application's contents with nothing in front of it.

The exclusion itself is unchanged, and so is every other line of code.

## 7. Gates

Comments and a docstring only, so behaviour is untouched. `python3 -m pytest -q` →
**2295 passed, 11 deselected**. `python3 -m ruff check .` clean. `python3 -m mypy .` clean over 638
files. The web gates are unaffected by this plan and stand where Plan 02 left them: `npm run build`
plus `npx playwright test` → 67 passed.
