"""Proactive assistance: notice, say, offer — and act only if asked.

This is the last package in the platform's order, and the order is the argument. Everything
before it made the desk *able* to act: a gateway that authorises, brokers that hold the
resources, skills that name what may happen, a hold window that shows an operator what is
about to be done before it is done. This package decides when the desk may **start** an action
nobody requested, and the answer is: never. It may start a *sentence*.

    notice  →  say  →  offer  →  act if asked
      │         │        │            │
      │         │        │            └── `core.do.gateway.DoGateway`, its own
      │         │        │                `request_confirmation`, and the same
      │         │        │                `listen_hold_s` window a spoken request gets.
      │         │        │                Zero new authority, zero new path.
      │         │        └── an `Offer` is a scene element and a spoken line. It names a
      │         │            skill and holds **no handle**, so there is nothing on it to
      │         │            call `.execute()` with.
      │         └── every `Suggestion` states its `SuggestionBasis`, and there is no
      │             member of that enumeration a model can be.
      └── an observation over what the desk already knows: the `Timeline`, Desk Sense
          occupancy, a recorded verdict, a confirmed link, the procedure ordinal. No new
          sensor and no new detector.

The one genuinely new mechanism is the **interruption budget**, and it is the reason this
package is worth having at all. An assistant that is right nine times out of ten and speaks
every eight seconds is worse than silence. So this is the only package in the repository where
the number of correct answers is not the metric: a rate limit per minute, a minimum gap, a
suppression of anything already declined, and a hard silence while a `consequential` action is
held or in flight — because a prompt arriving mid-confirmation is how an operator confirms the
wrong thing.

What is here is pure: no `apps`, no `devices`, no `transport`, no `providers`, and time arrives
as `now_s`. `core.proactive` is in `INDUSTRIAL.forbidden_modules` — a factory station that
volunteers ideas mid-procedure is a different product, and the boundary is the file not being
copied rather than a flag. `tests/test_stage12_architecture.py` is the release blocker and was
written before any of this: a proactive path that mutates without an operator's acceptance is
not a finding, it is a reason not to ship.
"""

from __future__ import annotations

__all__: list[str] = []
