"""An MCP server over stdio that lets a model client (Claude Desktop, ChatGPT) use this desk.

Run it as `python3 -m apps.spatial_mcp`. It is a *client* of the running desk server, not a part
of it: every read is an open `GET`, and every action is `POST /api/do/execute` under a principal
that signed in like any operator. So it adds no authority — the gateway's token, capability,
licence and confirmation checks all still apply, and every action leaves its one audit line.

Three things it deliberately cannot do:

- **Confirm a `consequential` skill.** The gateway's confirm route lets a session confirm its
  own request, so a bridge that called it would let a model approve itself. It never does; such a skill is
  refused here with a reason, and a person runs it from the dashboard.
- **Draw anything the gateway does not already offer.** Projection is the registered
  `shell.*` / `surface.*` skills; there is no side door to `SceneStore`.
- **Judge a step.** A camera frame handed to a model is advice. Nothing here constructs a
  `Verdict`, and a model's reading of a photograph is not a `PASS`.
"""
