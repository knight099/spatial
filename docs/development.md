# Development

## Running the tree

This machine has **no `python` binary and no active virtualenv**. Use `python3 -m <tool>` for every
Python tool; `pip install -e '.[dev]'` if the dev extra is not already present.

```bash
uvicorn apps.spatial_server.main:app --reload        # the server, on 8000
cd apps/spatial-web && npm run dev                  # the web app, on 5173
```

The web app expects the API at the same origin — the Vite dev server proxies to 8000, so open
`http://localhost:5173` rather than the built bundle. Two pages: `/` is the operator dashboard and
`/surface` is the projector surface. Simulation is the default and needs no hardware.

## The four gates

All four must pass at every commit. There is no partial-credit state.

```bash
python3 -m pytest -q          # 2291 passed, 11 deselected
python3 -m ruff check .
python3 -m mypy .             # clean over 638 source files
cd apps/spatial-web && npm run build && npx playwright test    # 67 tests
```

**The Playwright suite is not optional.** Three of the seven Stage 0 latency budgets (`ws_transport`,
`browser_update`, `projector_update`) are only measurable in a real browser, so a green Python suite
alone proves nothing about them. Playwright starts its own uvicorn (8000) and vite (5173) — never
hand-start either, and never background one with `&`.

The 11 deselected are `tests/test_stage6a_smoke.py`, held out by `addopts = "-m 'not smoke'"` because
they need a real camera, projector, bench and commissioned principal. On a station:
`python3 -m pytest -q -s -m smoke`. **Deselected, not skipped** — a skip inside the suite would read
as coverage on every run, so without the hardware the suite fails and says what is missing.

Audit greps, all of which must print nothing:

```bash
grep -rn "as any\|@ts-ignore\|@ts-expect-error\|: any\|: Function\|ReturnType<typeof" apps/spatial-web/src apps/spatial-web/tests --include='*.ts' --include='*.tsx'
grep -rn "type: ignore" apps core
grep -rn "setInterval" apps/spatial-web/src/surface
grep -rn "\.skip(\|\.fixme(" apps/spatial-web/tests apps/spatial-web/src --include='*.ts' --include='*.tsx'
find apps/spatial_server apps/spatial-web/src -type f | xargs wc -l | awk '$1 > 400 && $2 != "total"'
```

## Extras

Eleven, and the suite runs green with none of the hardware-dependent ones installed — that is the
point of them. `dev`, `vision`, `hands`, `gemini`, `voice`, `database`, `cad`, `scan`, `cast`, `sdk`,
`computer`. Adding a dependency is a decision: check `[project.optional-dependencies]` first, pin the
version, never `"latest"`, and put anything that needs hardware in an extra.

Python is `>=3.12`.

## Writing tests here

The discipline that cost this repository the most: **a test must be able to fail.** Twenty-three
separate times a test or health metric read as success because nothing exercised it, always in the
same shape — the value you would see if nothing were measured lay inside the passing range.

```python
assert count >= 0          # can't fail — deleting the feature keeps it green
assert count == 3          # only true if it really counted 3
```

So: bound every numeric assertion from both sides, make any initial value impossible, and prove a new
test bites by breaking the code on purpose and watching it fail. Undo that mutation by copying the
file aside and copying it back in a `finally` — **never with `git checkout`**, which once discarded a
whole task's work. `toBeVisible()` returns true for overflow-clipped elements, so for anything visual
assert a computed style or a bounding box.

## Two things about this tree

- **Do not run git in it.** The operator commits it. Never `git add -A` — the tree accumulates
  `test-results/`, build caches and `*.pt` weights.
- **Never** open, print, echo or commit `.env`, any secret, any `*.pt` file, or
  `configs/do-credentials.json`, which holds password hashes for the people who may approve things.

## Where to read next

`CLAUDE.md` is the reuse map and the non-negotiables — read it before writing code. `ARCHITECTURE.md`
has the contracts and the diagrams, `docs/api.md` the endpoints, `docs/STATUS.md` what is open.
