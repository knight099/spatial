# Plan 02 — Provider lifecycle

Written 2026-09-06, the second item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md).
Plan 01 (commissioning-for-real) is hardware-blocked on this machine; this one needs none.

The review called this **"the one real abstraction gap"**: a generic `ObservationProvider` /
`ActionProvider` lifecycle, on the grounds that `ResourceBroker` is the nearest thing and has no
`health`, `discover` or `shutdown`.

**Verdict: three quarters of that gap is not real, and the quarter that is real was a defect rather
than a missing abstraction.** What follows is why, and what was fixed instead.

## 1. Health already exists, and a generic one would be a regression

Three shapes of "can this adapter work", each fitted to what its port can honestly say:

| Adapter | How it answers | What the answer carries |
|---|---|---|
| `AccessibilityTree` | `available` — a property, re-asked every call | backed by `_trusted()` / `_reachable()`, which return **`TreeUnknown \| None`** — a *reason* |
| capture | `providers.capture.window.capture_backend_available()` | a bool, and `available_windows()` raises `CaptureUnavailable` naming the extra |
| `PointerSink` | nothing on the object; `build_pointer()` raises `PointerUnavailable` | the reason is in the exception |

A generic `health() -> bool` over these would flatten the best of the three. `no_adapter` and
`permission_not_granted` are **different values** in `TreeUnknown` precisely because a station fixing
the wrong one gets no tree either way, and `tests/test_stage10_architecture.py` asserts they never
collapse. An abstraction whose return type cannot hold that distinction is not an improvement; it is
the collapse, with a Protocol around it.

What is worth noting, and *not* worth "fixing" with a shared base: the two seams disagree about when
to raise. `build_tree` raises only for `no_adapter` and defers the missing-binding and
ungranted-permission cases to `available`, so a desk can say which. `build_pointer` raises for
everything, because a `PointerSink` has no `available` and adding one would make an eighth gate
between `GatedPointer._may_act` and the mouse. Deliberate asymmetry: reading a screen degrades,
driving one does not.

## 2. Discovery already exists four times, and each returns a domain type

`OpenCVCameraDiscovery.discover` → `DiscoveredCamera` (device index *or* redacted URL, transport,
limitation). `available_windows()` → display source ids. `displays.enumerate_displays` +
`choose_projector` → a `ProjectorChoice` carrying **a display and a reason**. `ConfiguredDisplays` →
host display targets, from two measured ints or nothing.

A generic `discover()` would have to return a lowest-common-denominator record, which is a second
answer about what a device is — the exact failure mode `CLAUDE.md`'s reuse map exists to prevent. The
four are not four solutions to one problem; they answer four different questions, and three of them
already carry a *reason* alongside the thing found.

## 3. Shutdown has nothing to shut down

Measured on the actual adapters:

- `WindowCaptureSource.grab` opens `mss.mss()` **inside a `with`, on every grab**, and holds nothing
  between calls. A `close()` would be a no-op.
- `QuartzPointer` holds only the imported module; every injection is independent, which is why its
  `revoke()` is documented as a no-op with the comment saying a stateful sink would clear state there.
- `MacOSAccessibilityTree` and `AtSpiAccessibilityTree` hold no handle across calls; both re-ask
  permission per call.
- `ProcessBroker.forget` is a bare `return`, because aliases are process-wide by design and nothing
  is minted per session.

A Protocol whose every implementation is `pass` is the definition of the speculative interface
`CLAUDE.md` warns about — *"only when two real callers need it; write the second caller first"*. There
is not one real caller here, let alone two.

Worth recording for a later plan, though: re-opening `mss` per grab is a per-frame cost nobody has
measured, because `mss` is not installed on this machine. It rides the slow loop behind
`computer_screen_interval_s`, so it is very likely irrelevant — but it is an *unmeasured* choice, not
a verified one, and the docstring's reason ("a second capture path would be a second permission
prompt") argues for one adapter, not for constructing it per frame.

## 4. The real gap: a session ended and nothing was released

`ResourceBroker` **does** have a teardown — `forget(session_id)`, implemented by every broker in the
tree. The defect was that only one of the three ways a session ends ever called it.

`DoGateway.logout` called `broker.forget` for every broker, plus
`policy.confirmations.forget` and `journal.forget`. But `SessionStore.get` **purges an expired session
itself** (`del self._sessions[session_id]`, so a caller whose clock disagrees cannot resurrect it) and
told nobody, and `revoke_all` — credential rotation — did the same. Measured before the fix:

```text
handles while live     : 1
get after expiry       : SessionExpired
sessions in store      : 0
handles after expiry   : 1        ← the session is gone; its handles are not
```

Not an authorisation hole: executing anything needs a live session, so a surviving handle is unusable.
It is two other things. It is unbounded growth on a station that is never signed out of — which is
every appliance desk, since `packaging/appliance-boot.sh` starts a desk nobody logs out of. And it made
the comment at the teardown site — *"handles die with the session that minted them, which is what
makes a leaked handle worthless"* — **false**, in the one package whose entire security argument is
that a handle is worth nothing outside its session.

### What was changed

`core/do/session.py` gained the vocabulary, because the store is the only thing that knows *which* way
a session ended:

- `SessionEnd` — `logged_out`, `expired`, `credential_revoked`. Three reasons, never collapsed: an
  operator reads them differently (somebody finished, a desk was left unattended, an administrator
  took a login away mid-shift).
- `SessionEnded` — a Protocol taking `(session_id, reason, at_s)`, in this package's own vocabulary,
  on the `PilotSink` / `SafeModeSink` / `OutcomeSink` precedent.
- `SessionStore.notify(sink)` — one slot, and it **raises** on a second registration rather than
  replacing: two teardowns over one store would each believe they had released everything while one
  had not been told.
- `_end` is called from all three removal sites, and **only when a session was really removed**, so
  polling a dead id does not re-trigger a teardown.
- `logout` and `revoke_all` now take `now_s`, like everything else in `core/do/`.

`core/do/gateway.py` gained `SessionTeardown` — a separate object, not a gateway method, for two
reasons. `tests/test_stage12_architecture.py` pins `DoGateway`'s public surface **by value** so a new
entry point has to be argued for, and this is not one: it is an inbound notification that grants
nothing and decides nothing. And separate, it is testable without a gateway, which is how the leak
above was measured. It writes one `session_ended` audit line carrying the reason — for an expiry that
is the only record that can exist, because nobody made a request, so there is no allow or deny to log.
`DoGateway.logout` no longer repeats the release; the store announces it on that path too.

### The tests, and that they bite

Four added to `tests/test_stage3_gateway.py`, beside the logout case that already existed:

- handles gone after an *expiry*, counted **before and after** (two, then zero — an assertion that
  only counted afterwards would pass against a broker that never minted one), with the audit line's
  `reason` asserted as `expired`;
- exactly **one** teardown however many times a dead id is offered;
- a credential revocation releasing handles and saying `credential_revoked`;
- a second `notify` refused.

Proved by mutation: deleting the one `_end(…, SessionEnd.expired, …)` line — reinstating the original
defect exactly — failed the first two by `assert 0 == 1`. Restored by copying the file back, never
`git checkout`, and `__pycache__` cleared.

## 5. What this plan does *not* do

It does not add an `ObservationProvider` or an `ActionProvider`. If a later plan wants one, the second
caller has to exist first — and Plan 05 (`WindowHost` adapter) plus Plan 06 (`Browser` adapter) are
exactly where that second caller would appear. Revisit then, with two implementations in hand, and
note that both of those ports already have brokers written against them, so what they need is an
adapter, not a lifecycle.

It also does not sweep expired sessions in the background. Nothing calls `active_count`, and there is
no periodic sweep — so a session that expires and is never offered again still sits in the dict until
someone presents its id. That is bounded by logins rather than by requests, and adding a sweeper means
adding a clock to a store whose docstring says it deliberately has none. Recorded, not fixed.

## 6. Gates

`python3 -m pytest -q` → **2295 passed, 11 deselected** (four new). `python3 -m ruff check .` clean.
`python3 -m mypy .` clean over 638 files. `npm run build` + `npx playwright test` → 67 passed,
unchanged and untouched by this plan.
