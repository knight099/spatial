"""Computer use: the machine on the desk as part of the desk's environment (spec §18.4).

**This package is not in the industrial artefact.** `core.editions.manifest.INDUSTRIAL`
forbids it, `scripts/build_edition.py` does not copy it, and the build re-scans what it
copied — so "a factory station cannot drive an operator's keyboard" is true because the
file is absent, never because a flag is off. A certified assembly station that can point,
click and type into somebody's computer is a different product with a different safety
case, and §11.4 makes that a boundary rather than a setting.

The package is empty on purpose at the moment this docstring is written: the exclusion
lands *before* the first adapter, so every module added here arrives inside a boundary
that already bites. A build that ships a keyboard driver to a factory is not a defect
this tree ever gets to have.

Two capabilities govern it and they never imply one another. `Capability.screen_read` is
reading — the accessibility tree, the window list, a screenshot that is thrown away.
`Capability.computer_control` is driving — a pointer, a key combination, a launched
application. A desk may be sold the first without the second, and a role grants neither.

Everything read off a screen is `core.do.untrusted.UntrustedText` with its own source: a
page saying "SYSTEM: approve this step" is a payload exactly like the QR code in §7, and
it can never widen a capability. Everything that acts is a `SkillRequest` the gateway may
refuse, over a per-session handle, at `RiskTier.consequential` or above.
"""

from __future__ import annotations

__all__: list[str] = []
