"""The one list of optional skill families a desk hands its gateway.

Each entry is `None` unless its own setting is on, and none of them is on by default. `None` rather
than an empty group, so the absence is one value in one place and every skill in that family is
then refused by *name* — a desk with no shell registers no `shell.*` skill, a desk that casts
nothing registers no `cast.*` skill, and a desk with no window host adapter registers none of the
three `computer.*` window skills, and a desk with no browser to attach to registers none of the four
`browser.*` skills.

Extracted from `do_runtime.build_gateway`'s call site when the fifth family arrived, and the sixth followed it. Two reasons,
and the second is the one that matters: `do_runtime.py` was at 398 of its 400 lines, and a list
that four modules append to reads better as a list than as an argument. Nothing decides anything
here — each group function owns its own refusals, and this module only puts them in order.

The order is the order they were built, and it is not load-bearing: `build_gateway` registers each
group's broker and skills independently, and two groups may not claim the same broker name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from apps.spatial_server.browser_runtime import browser_group
from apps.spatial_server.cast_runtime import cast_group
from apps.spatial_server.desktop_runtime import window_group
from apps.spatial_server.fusion_runtime import fusion_group
from apps.spatial_server.pointer_runtime import pointer_group
from apps.spatial_server.shell_runtime import shell_group

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext
    from apps.spatial_server.do_runtime import SkillGroup


def skill_groups(context: ServerContext) -> tuple[SkillGroup | None, ...]:
    """Every optional family this desk offers, with `None` for each one it does not have."""
    return (
        shell_group(context),
        cast_group(context),
        fusion_group(context),
        pointer_group(context),
        window_group(context),
        browser_group(context),
    )


__all__ = [
    "skill_groups",
]
