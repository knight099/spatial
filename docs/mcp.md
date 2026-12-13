# The MCP bridge — letting Claude or ChatGPT use the desk

`apps/spatial_mcp/` is an MCP server that a model client launches over stdio. It is an HTTP client
of the running desk server and adds no authority of its own:

- Every read is one of the desk's open `GET`s.
- Every action is `POST /api/do/execute`, made by a principal that signed in like any operator.

So the gateway's token, capability, licence and audit rules all still apply.

This is the opposite direction from [`computer-use/03-mcp-integration.md`](computer-use/03-mcp-integration.md).
That plan, still unbuilt, makes the desk an MCP *client* of other people's servers. This bridge
makes the desk an MCP *server* for a model.

## Tools

| Tool | Reaches | Needs a principal |
|---|---|---|
| `desk_status` | `/api/health`, `/api/desk/state`, `/api/calibration/planar/cameras`, `/api/devices/projectors` | no |
| `look` | `/api/camera/frame`, returned as an MCP image | no |
| `projection_scene` | `/api/surface/snapshot`: what the projector is told to draw, in desk mm | no |
| `world` | `/api/world` | no |
| `interaction_status` | `/api/interaction/status` | no |
| `list_skills` | `GET /api/do/skills`, each marked `runnable_here` | yes |
| `run_skill` | `POST /api/do/token` then `POST /api/do/execute` | yes |
| `undo_last` | `POST /api/do/undo` | yes |

The bridge draws on the desk through the skills the desk already registers. With
`SPATIAL_SHELL_ENABLED=true`, that means the `shell.*` family: for example, `shell.open_panel` with
`kind` = `note` | `clock` | `timer` | `list` | `status` plus a `title`, then `shell.move_panel` or
`shell.resize_panel` in millimetres. There is no side door to `SceneStore`. Anything new the model
should be able to draw is a new `SkillSpec`, not a new bridge tool.

## What it refuses

- **A `consequential` skill.** The gateway lets a session request its own confirmation, so a
  bridge that did that would let a model approve itself. The bridge never calls the confirm route;
  `tests/test_mcp_bridge.py` asserts this with `ast`. A person runs those skills from the dashboard.
- **Acting with no principal.** With `SPATIAL_MCP_PRINCIPAL_ID` / `SPATIAL_MCP_SECRET` unset, the
  bridge still reads the desk. When asked to act, it says which settings are missing.
- **Plain `http` to a non-loopback host.** The login body carries the secret.
- **Judging a step.** `look` hands a model a photograph. Its reading of that photograph is advice;
  nothing in the bridge constructs a `Verdict`.

## Running it

The desk server runs as usual, with the gateway configured (see `docs/commissioning.md`). Then add
the bridge to the client's MCP configuration. For Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "spatial-desk": {
      "command": "python3",
      "args": ["-m", "apps.spatial_mcp"],
      "cwd": "/path/to/spatial",
      "env": {
        "SPATIAL_MCP_DESK_URL": "http://127.0.0.1:8000",
        "SPATIAL_MCP_PRINCIPAL_ID": "<an operator id>",
        "SPATIAL_MCP_SECRET": "<that operator's secret>"
      }
    }
  }
}
```

Give the bridge its own principal with the lowest role that holds the skills you want. Its audit
lines then name it, and revoking it is revoking one credential.

ChatGPT only reaches remote MCP servers over HTTPS. This bridge is stdio-only, like Plan 03, so
using it from ChatGPT needs a stdio-to-HTTP relay in front of it. That relay sits outside this
repository and has to provide its own authentication.

## Protocol

Hand-rolled JSON-RPC, one message per line, with no SDK dependency (Plan 03 §5 gives the reason).

- **Handshake.** It answers `initialize` for revisions `2024-11-05` through `2025-11-25`. It also
  serves `tools/list` / `tools/call` with no handshake, for the stateless `2026-07-28` revision.
- **Oversized lines.** A line over 1 MiB is discarded before parsing, and the server keeps serving.
- **Two error channels.** A malformed or unknown call is a JSON-RPC error. A desk refusal is a
  result with `isError: true` and the desk's own reason.

## Limits

- **Every model turn takes seconds.** That suits "project, look, adjust". Dwell, pinch and hand
  tracking stay in the desk's own fast loop (see `docs/STATUS.md`).
- **The bridge can only use skills the desk registers.** On a desk with no shell, the gateway has
  no drawing skill to offer.
