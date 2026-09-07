# Plan 03 — MCP integration

Written 2026-09-06, the third item of the rewritten program in
[`../reviews/2026-09-06-computer-use-program-review.md`](../reviews/2026-09-06-computer-use-program-review.md),
and the only one the review called *wholly new work*: MCP has zero references in `core/`, `apps/`,
`providers/`, `devices/`, `transport/`, `ai/`, `tests/` or `scripts/`. The only `mcp` matches in the
Python tree are MediaPipe hand-landmark names (`index_mcp`, `thumb_mcp`, …).

The review required a current-version research step first, and left exactly one question open:

> How an MCP operation is capability-bounded. Everything else above has a settled answer in the
> tree; this one does not.

This document is the design, and it settles that question. **No code is written here** — the
subsystem is a package, an adapter, a server seam and a route, and it is scoped as its own follow-on
so that the decisions below can be argued with before anything depends on them.

## 1. What the protocol actually is now

Read from the specification, not from memory. The current revision is **`2026-07-28`**, and it is
not the MCP most implementations were written against.

- **There is no session and no handshake.** "MCP is stateless and has no protocol-level sessions."
  The `initialize` exchange belongs to `2025-11-25` and earlier. A modern client sends its protocol
  version, capabilities and identity in `_meta.io.modelcontextprotocol/*` on **every request**.
- **Two standard transports.** `stdio` — a client-launched subprocess, newline-delimited JSON-RPC,
  messages "**MUST NOT** contain embedded newlines". And **Streamable HTTP** — one POST endpoint per
  message, replies as JSON or a request-scoped SSE stream, with the whole OAuth 2.1 authorization
  specification behind it.
- **Servers never initiate a request.** "servers do not initiate JSON-RPC requests and clients do
  not send JSON-RPC responses." What used to be a server→client call is now an
  `InputRequiredResult` reply the client may choose to satisfy and retry.
- **`tools/list`** is paginated and cacheable (`ttlMs`, `cacheScope`), and the set "**MAY** change
  over time". **`tools/call`** takes `{name, arguments}` and returns `content[]` (text, image, audio,
  `resource_link`, embedded resource) plus optional `structuredContent`, plus `isError`.
- **Two error channels.** A JSON-RPC `error` for a malformed or unknown call; `isError: true` inside
  a successful result for an execution failure the model is meant to read and retry.
- **Annotations are untrusted.** "clients **MUST** consider tool annotations to be untrusted unless
  they come from trusted servers." A tool's own description of its behaviour is a claim by the party
  whose behaviour is in question.
- **Handles are names, not capabilities.** The spec's own guidance for stateful servers, and its
  "State Handle Hijacking" section, arrive independently at the rule `core/do/brokers/` is built on.

Three things in that list decide most of this design, and the third decides the rest.

## 2. Scope: stdio only, and why that is the whole security argument

**Streamable HTTP is out of scope, and its absence is load-bearing.** The specification's own
security-best-practices document is, by volume, almost entirely about the HTTP transport: the
confused deputy problem, token passthrough, SSRF through OAuth metadata discovery (including
`169.254.169.254`), mix-up attacks, `localhost` redirect-URI impersonation, CIMD trust policies,
scope minimisation, `javascript:` authorization URLs. Every one of those is a consequence of the
desk being an OAuth client against a network it did not configure.

A desk that speaks MCP only over stdio, only to servers a commissioned station declared, has none of
that surface — not mitigated, absent. And the one section that *does* apply, "Local MCP Server
Compromise", asks for precisely what this tree already has:

| The spec asks a client to | The tree's existing answer |
|---|---|
| show the exact command, untruncated, before executing it | a station catalogue an admin authored at commissioning, not a one-click config |
| require explicit user approval | the commissioning record, with a named check |
| launch with restricted filesystem, network and environment | `providers.apps.subprocess.app_environment` — a **fresh** dictionary, `os.environ` never read |
| use stdio to limit access to just the client | the only transport this plan implements |

The industrial edition is a factory station with no internet, so the transport it would never be
allowed to use is also the one not built. If HTTP is ever wanted, that is a separate plan with an
authorization design, and it is the point at which adopting the official SDK starts buying something
(§5).

## 3. The capability question, settled

The review's constraint is exact: `mcp.<provider>.<operation>` cannot be a `Capability`, because
`core.editions.licence.CAPABILITY_MODULES` maps every capability to **one module a build can
exclude**, and `SAFE_MODE_SKILLS` refuses **by name**. A dynamically minted capability is
unlicensable, unexcludable and unrefusable.

Nor can the *skills* be dynamic. Registering one skill per discovered tool would put the contents of
`SkillRegistry` under a third party's control, make `DoGateway.describe` non-deterministic, and hand
`notifications/tools/list_changed` — a documented rug pull — the power to add a name the station
never approved.

### Two capabilities, three skills, and the tool named by a handle

**Capabilities.** Two, on the `screen_read` / `computer_control` precedent, because §11.3 sells them
apart — a customer may buy the ability to *read* from their own services without the ability to *act*
through them:

```python
mcp_read = "mcp.read"     # → CAPABILITY_MODULES: "core.mcp.skills"
mcp_call = "mcp.call"     # → CAPABILITY_MODULES: "core.mcp.skills"
```

Both map to one module, as `shell_layout` and `shell_setup` both map to `core.shell.skills`.
`core.mcp` and `providers.mcp` both go in `INDUSTRIAL.forbidden_modules`, so a factory build contains
neither and `capabilities_in_edition` drops both with no runtime branch.

**Skills.** Three, fixed at build time:

| Skill | Tier | Capability |
|---|---|---|
| `mcp.list_tools` | `info` | `mcp_read` |
| `mcp.read` | `info` | `mcp_read` |
| `mcp.call` | `consequential` | `mcp_call` |

`mcp.call` has **no reverser**, and that is not an omission. A reverser must return a `Reversal` of
scalars that re-authorises through the gateway; nothing about a third party's side effect is
expressible that way. The only signal that would suggest otherwise is `annotations.idempotentHint`,
which the spec says to distrust.

**Which tool is called is a handle, never a string.** `McpBroker.surface(session_id)` mints one
handle per *declared* tool per session, and the skill's argument schema has no field that names a
tool. This is the `browser.navigate` rule — "a URL is the one actuating argument a caller can
compose" — applied to a tool name, and it is what makes the allow-list unbypassable rather than
merely checked: a model cannot ask for a tool the station did not declare, because there is no
parameter that means "a tool".

### The read/act split is declared by the station, never read off the server

The desk cannot sort a third party's tools into reads and writes. `readOnlyHint` and
`destructiveHint` are exactly the annotations the spec says a client **MUST** treat as untrusted, and
a tool that lies in that field would be lying about the one bit that decided whether it needed a
confirmation. So the split lives in the catalogue an admin wrote, and `core/mcp/` must contain no
read of an annotation for a decision at all — a negative an `ast` test can assert.

The cost is stated plainly: every acting call is `consequential`, so it takes a single-use
confirmation bound to that call. That is the same bargain `cast.open_pane` and `input.type` already
make.

### The rug pull: pin the schema digest at commissioning

`listChanged` means the tool set may change after approval, and `tools/list` is explicitly allowed to
vary. The defence is the one this tree already uses twice — `ContentStore` addresses by the hash of
the *stored* bytes, and `DefectCodeBook` puts its own **computed** digest on every defect:

> A catalogue entry records the tool's name **and a digest over its declared `inputSchema`**,
> computed by the desk at commissioning. On every `tools/list`, a tool whose digest has moved is
> **dropped and counted**, never silently re-approved.

A server that legitimately changes a tool's shape needs re-commissioning. That is the point: the
person who approved a tool approved its arguments.

## 4. The transport already exists, and it is not in `core/`

`providers/apps/subprocess.py`'s `SubprocessApp` is, decision for decision, an MCP stdio transport
that has never been pointed at an MCP server: newline-delimited JSON one message per line, a
pre-parse ceiling (`MAX_MESSAGE_BYTES`) with a no-newline line discarded rather than accumulated,
`READ_CHUNK` back-pressure so a flooding child fills a pipe instead of being drained, pipes only,
`cwd` of its own, a fresh environment, `RLIMIT_AS` between fork and exec, and SIGTERM → grace →
SIGKILL that does not return until `returncode` is set.

Four deltas, each a real difference rather than a detail:

1. **Shutdown closes stdin first.** The spec: closing the input stream is "the primary
   graceful-shutdown signal and the only portable one". `SubprocessApp.stop` goes straight to
   SIGTERM. The MCP sequence is close stdin → wait → SIGTERM → SIGKILL.
2. **stderr is not an error channel.** "Clients ... **SHOULD NOT** assume `stderr` output indicates
   error conditions." So a line on stderr must not move a failure counter — a server that logs at
   `info` would otherwise be killed for logging.
3. **Restart policy is inverted.** A client **SHOULD** restart a server that exits unexpectedly,
   because in-flight requests are simply lost on a stateless protocol. `AppStatus.failed` is
   deliberately terminal, because "it recovered on its own" and "it is broken intermittently" look
   identical on a bench. Both are right for their own case, so MCP gets its own policy, and it is
   **bounded** — a restart count, the way `packaging/appliance-boot.sh` bounds its own.
4. **The timeout is a different shape.** `AppLimits.call_timeout_s` is half a 33 ms frame because an
   app draws into the desk's frame. An MCP call is not in the draw path, so its bound is a per-call
   timeout in seconds — and the non-negotiable is that **no MCP call runs in `fast_loop` or blocks
   `perception_cycle`**, on the `refresh_understanding` precedent.

`core/sdk/` is **not** refactored to share this. It is a complete, tested boundary; it is excluded
from the industrial artefact; and — see §7 — no running desk can currently reach it. Rewriting its
working transport to serve a package that does not exist yet buys nothing and risks the one thing it
has. What is shared is the *decisions*, and a pure `core/mcp/framing.py` (bytes in, bounded complete
messages out, no I/O) is where MCP's half of them lives, so it is testable with no subprocess.

**An argv is a command string.** `tests/test_stage3_architecture.py` walks every public signature in
`core/do/` for exactly that, so the argv lives in the station's catalogue, is read at composition,
and appears in no skill argument, no broker signature and no handle. The exact command reaches the
*commissioning* record, where the spec wants a person to see it; the per-call audit line names the
catalogue entry.

## 5. The dependency decision, measured

`mcp` on PyPI is at **2.1.1**, and the 2.x line is the rework that supports `2026-07-28`. Its
runtime dependencies are:

```
anyio, httpx2>=2.5, jsonschema, mcp-types==2.1.1, opentelemetry-api,
pydantic>=2.12, pyjwt[crypto], python-multipart, sse-starlette,
starlette, typing-extensions, typing-inspection, uvicorn, pywin32 (win32)
```

Fourteen packages, of which a **second HTTP stack** (`httpx2`, against this tree's dev-only
`httpx>=0.27,<1`), a web server (`starlette`, `uvicorn`, `sse-starlette`), a form parser
(`python-multipart`), a JWT implementation (`pyjwt[crypto]`) and a tracing API
(`opentelemetry-api`) exist to serve the *server* half of the SDK and the HTTP transport §2
excludes. It also raises the pydantic floor from `>=2.8` to `>=2.12`.

Against that, a stdio-only client needs: JSON-RPC id correlation, one `_meta` block,
`tools/list` with pagination, `tools/call`, `notifications/cancelled`, and a shutdown sequence.
The framing and the process supervision are already in the tree (§4), and the stateless revision
removed the handshake that used to be the intricate part.

**Recommendation: hand-rolled, stdio only, no new dependency.** The risk is honest and it is
version drift: a hand-written client tracks a revision by hand. The mitigation is that
`MCP_PROTOCOL_VERSION = "2026-07-28"` is **one constant**, and a server that does not support it is
refused at commissioning with a reason. Which brings the second scoping decision:

**The legacy `initialize` fallback is not implemented.** The spec's era-detection dance —
`server/discover` probe, three outcomes, a compatibility matrix, and a fallback that "**MUST NOT** be
keyed to one specific error code" — exists for clients that meet arbitrary servers. This desk meets
servers an administrator declared. A pre-`2026-07-28` server is a commissioning refusal naming the
version, not a runtime downgrade. The reversal condition for the whole decision is stated so it can
be checked later: **adopt the SDK when HTTP transport is wanted**, because that is when its weight
starts buying something.

## 6. What comes back, and what it can never become

**`UntrustedText`, with a new source.** Recommend `UntrustedSource.mcp_server`, beside
`third_party_app` rather than reusing it. The tree splits sources by *why the text will be believed*
— that is why `symbol_scan` is not `camera_ocr` and `vision_model` is not `language_model`. An SDK
app is signed, bundled, and its capabilities were granted by a person reading a consent dialog; an
MCP server is a binary an administrator named in a file. Different provenance, so a report must be
able to tell them apart. (The counter-argument, that `third_party_app`'s reason — "somebody else
wrote the program" — already covers it, is real; it is rejected because the two have different
evidence behind them, not different wording.)

**No `Basis`, ever.** The review asked for MCP to sit *below* accessibility on the observation ladder
with a basis downgrade a caller can refuse on. The stronger and cheaper answer is that MCP has no
rung on the observation side at all: `Basis` is `tree` (the application said so), `pixels` (somebody
recognised it) or `operator`, and a third party's assertion about the world is none of those.
`core/mcp/` therefore imports no `core.computer` type that carries a `Basis`, constructs none, and
produces context rather than a claim about the desk or the screen. On the *action* side, MCP above
pixels is fine, and the rung is `mcp.call` — the gateway is that ladder's gate. Plan 04 writes the
ladder; this is the constraint it inherits.

**No verdict, enforced by import closure.** `tests/test_stage11_architecture.py` asserts that the
transitive import closure of every module constructing a `Verdict` contains nothing under
`core.computer` or `core.fusion`. **`core.mcp` is added to that assertion.** No third party's output
may reach a `PASS`, and the mechanism is the same one that already holds for a screen-derived link.

**Only text and structured content cross the boundary.** A `tools/call` result may carry image or
audio bytes, an embedded resource, or a `resource_link` URI. v1 takes `text` and `structuredContent`;
the rest are **dropped and counted**. Bytes from a third party reaching the desk is the
`ContentStore` question — validated, re-encoded, addressed by the hash of the stored bytes — and MCP
is not how a photograph gets onto a bench. A `resource_link` is dropped for the sharper reason: the
desk does not fetch a URL a third party named, which is the same rule that keeps a URL out of
`browser.navigate`. `structuredContent` is bounded by size **and** nesting depth before it is
parsed, on `core.sdk.protocol`'s precedent.

**`InputRequiredResult` is refused with a reason.** A server asking to elicit something from the
operator is two questions at once — what appears on the desk, and what a person is consenting to —
and answering it would put a third party's form on a bench. Out of scope, named rather than
unhandled.

**`isError: true` is a result, not an exception.** It is the server saying its own work failed, which
is a truthful `SkillResult(ok=False)` with the reason carried as `UntrustedText`. A JSON-RPC `error`
is a different thing and is refused differently. They must not collapse — that is the same discipline
as `worked` / `failed` / `unobserved`.

## 7. This plan ships its server seam, or it is not built

Plan 00's eighth drift item is the reason this section exists. `core/sdk/` is 1,782 lines and
`core.input.host` is 436 — a complete, tested third-party-code boundary and a complete host-typing
boundary — and **no running desk can reach either**. There is no `sdk_runtime.py`, no
`keyboard_runtime.py`, nothing under `apps/` imports either, and neither appears in
`do_runtime.build_gateway`'s four-group tuple.

Plan 03 proposes a *second* third-party-code boundary. Building it to the same standard and leaving
it equally unreachable would be the same mistake, twice, deliberately. So the deliverable includes:

- `apps/spatial_server/mcp_runtime.py` — `McpRuntime` (one `ServerContext` field), `mcp_group(context)`
  returning `None` on each separate absence with the reason available, and a **fifth** entry in
  `build_gateway`'s group tuple beside `shell_group`, `cast_group`, `fusion_group` and
  `pointer_group`. `None` for a group is how a desk says it does not have the feature, and every
  `mcp.*` skill is then refused by name.
- `GET /api/mcp/state` — a read: which servers were declared, which are running, which tools were
  dropped and why (unknown to the allow-list, digest moved, unsupported revision), the restart count
  and the call counters. **No `POST`**, and a test asserting the absence of one, on the
  `/api/computer/state` and `/api/fusion/links` precedent.
- Settings, all off by default: `mcp_enabled: bool = False`, `mcp_catalogue_path`,
  `mcp_call_timeout_s`, `mcp_max_calls_per_minute`, `mcp_max_restarts`. Every one is a cadence, a
  timeout or a ceiling — an **instrument**, never a row in `STAGE0_BUDGETS`, which stays at seven.
- A `Feature` row in `core/editions/catalogue.py` with `implemented=False` until the code exists,
  naming `mcp_read` and `mcp_call`.
- `core.mcp` and `providers.mcp` in `INDUSTRIAL.forbidden_modules` — the adapter named beside the
  package it serves, as `providers.apps` and `providers.capture` are — and
  `python3 scripts/build_edition.py --edition industrial` still green, because the build re-scans the
  **artefact**.

**No skill launches a server.** Servers are started by `mcp_runtime` at composition from the
station's catalogue, the way `devices_runtime` opens a camera — so no `mcp.*` skill declares
`Capability.process_launch`, `computer.launch_app` remains the only skill that does, and
`tests/test_stage4_architecture.py`'s gate test is untouched. The cost, stated: an operator cannot
start an MCP server mid-shift. That is correct — it is a commissioning act, and it is the act the
spec wants a person to see the exact command for.

## 8. Tests that can fail

The negatives worth writing, each paired with a positive over the same walk, and each with a
mutation that reproduces a defect this design is specifically avoiding:

- A tool absent from the catalogue **gets no handle**, and the two skills have no argument that could
  name one — asserted by walking their argument schemas, not by attempting a call.
- A tool whose `inputSchema` digest has moved is dropped, the drop **counter moves**, and a call
  through a handle minted before the move is refused. (Mutation: compare names only.)
- `readOnlyHint: true` on a tool the station declared as acting changes **nothing** — same tier, same
  confirmation. And no module in `core/mcp/` reads an annotation in a branch, by `ast`.
- A server writing 4 MB with no newline, and one writing a 10 000-deep array, are both refused
  before parsing; counted, and the desk is still serving.
- A server that logs to stderr for a hundred frames is **still running** at the end.
- Killing a server restarts it at most `mcp_max_restarts` times, and the count is published.
- Shutdown closes stdin **before** it signals — asserted on the order, since a passing SIGTERM path
  hides this entirely.
- `core.mcp` is in the `Verdict` import-closure assertion, and a deliberate import of `core.mcp` from
  a `Verdict`-constructing module fails it.
- No MCP call is reachable from `fast_loop`, by `ast`.
- `GET /api/mcp/state` exists; `POST /api/mcp/*` does not.

## 9. Gates

No code changed in this plan, so nothing new to run. The two checks that *do* read documentation
content were re-run: `tests/test_stage13_broker_defaults.py` (the only test that reads `CLAUDE.md`
and `docs/STATUS.md`) and the relative-link sweep over `docs/`.

The four gates stand where Plan 02 left them: `python3 -m pytest -q` → 2295 passed, 11 deselected;
`ruff` clean; `mypy` clean over 638 files; `npm run build` + `npx playwright test` → 67 passed.
