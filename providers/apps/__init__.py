"""Adapters that run a third-party app. The port is `core.sdk.host.AppProcess`.

Separate from `core/` for the reason `providers/capture/` is: this is where a real child process is
launched, and `core/sdk/host.py` is a supervision policy that must stay testable without one.
"""
