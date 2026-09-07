"""The port a real pointer arrives through, and the one macOS adapter.

Absent from the industrial artefact. Re-exports only the composition seam, on
`providers/accessibility/__init__.py`'s precedent: importing this package must not import a
platform binding, so `QuartzPointer` is reached through `build_pointer` or by its own module.
`__all__` without these two imports was a name this package promised and did not have.
"""

from providers.pointer.base import PointerUnavailable, build_pointer

__all__ = ["PointerUnavailable", "build_pointer"]
