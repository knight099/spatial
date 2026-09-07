"""Per-platform accessibility adapters. Absent from the industrial artefact.

Deliberately re-exports only the composition seam: importing this package must not import a
platform binding, so the two adapters are reached through `build_tree` or by their own module.
"""

from providers.accessibility.base import ACCESSIBILITY_EXTRA, build_tree

__all__ = ["ACCESSIBILITY_EXTRA", "build_tree"]
