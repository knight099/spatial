"""Vendor tools: they build and licence an edition, and they are never part of one.

A package rather than a bare directory so that `scripts.build_edition` has exactly one
module name — mypy refuses a file it can reach under two. `scripts` is deliberately absent
from every `EditionManifest.allowed_top_level`, so the build tool and the licence tool are
not copied into any artefact, and a shipped module that imported one would be a violation.
"""
