# What the station keeps, where, and for how long

> Part of [`plan.md`](plan.md), agreed before installation. Two of the decisions here change how the
> station is configured, so they cannot be settled afterwards.

## The rule the code follows

**There is no delete path inside `core/`.** `EvidenceStore` has no `delete`, `prune` or overwrite;
`MetricsSink` opens its file append-only and has no `clear`; `AuditLog` exposes `append` and
`read_all` and nothing else; a `ProductionRecord` entry cannot be edited or removed, and a sealed
record cannot be changed at all. Tests assert each of those by walking the public surface.

That is deliberate, and it puts retention where it belongs: **destroying data is an operations
action taken on files by whoever owns them**, decided by the customer and recorded here. Nothing in
the platform will quietly age data out, and nothing in the platform will stop a site removing a
directory it owns.

## The seven artefacts

| # | Artefact | Where (default) | Contains | Written by |
|---|---|---|---|---|
| 1 | Sealed production records | in memory unless the gateway is commissioned, then under `do_file_root` via `BrokeredRecords` | per-step verdicts, deciders (pseudonym or principal id), defects, the HMAC seal | `VerificationService` |
| 2 | Evidence content | `content_root/evidence` (`configs/content/evidence`), **only if `content_persistence_enabled`** | region crops (PNG) and timeline windows (canonical JSON) | `EvidenceStore` over `content_runtime.evidence_store` |
| 3 | Reference content | `content_root/reference`, same setting | the customer's own SOP photographs | `ContentStore` |
| 4 | Pilot telemetry | `pilot_telemetry_path` (`configs/pilot-telemetry.jsonl`), only if `pilot_telemetry_enabled` **and** `pilot_telemetry_salt` | one `PilotEvent` per line; pseudonyms only | `pilot_runtime.PilotMetrics` |
| 5 | Audit log | `do_audit_path` (`configs/do-audit.jsonl`) | one line per allowed and per denied action, with the principal id — **not** pseudonymised | `DoGateway`, and `routes/agent.py` for the Phase-4 surface |
| 6 | Phase-4 records | `context.phase4_repository`, at `database_url` (SQLite by default) | projection layouts and the legacy audit category | `services/records.persist_phase4_record` |
| 7 | Secrets | `do_token_secret_path`, `verify_seal_secret`, `licence_secret`, `pilot_telemetry_salt` | keys | provisioning and the vendor's licence tool |

Note the asymmetry between 4 and 5, because it is the one people are surprised by: **telemetry is
pseudonymous, the audit log is not.** The audit log answers "who did this at this desk", which is a
question a pseudonym cannot answer to a quality auditor, and it never leaves the station. The
telemetry file is the artefact that may be exported, which is why it holds a pseudonym instead.

## The two configuration decisions

1. **May image evidence be kept at all?** TO BE AGREED.
   - *Yes* → set `content_persistence_enabled`, name the retention period below, and tell operators
     (it is in [`consent.md`](consent.md)).
   - *No* → leave it off. Crops then live only as long as the process, a restarted desk serves `404`
     for every hash, and **the pilot's claims narrow accordingly**: a `FAIL` can be reported but not
     shown afterwards. Say that in the report rather than working around it.
2. **Who holds the pseudonym salt?** TO BE AGREED — the customer, at least 16 bytes, and not the
   vendor. A shared salt would give the same person the same pseudonym at every site, and two sites'
   exports could then be joined to follow them between benches. The mapping from pseudonym to person,
   if the site keeps one, is kept outside this system.

## Periods, readers and destruction

| Artefact | Kept for | Who may read it | Destroyed by |
|---|---|---|---|
| Sealed records | TO BE AGREED (a quality-retention decision, usually years) | TO BE AGREED | TO BE AGREED |
| Evidence content | TO BE AGREED | TO BE AGREED | TO BE AGREED |
| Reference content | for the life of the procedure | station users | replacing the procedure |
| Pilot telemetry | TO BE AGREED — the stage's default expectation is that it is summarised and the raw file destroyed at the end of the pilot | TO BE AGREED | TO BE AGREED |
| Audit log | TO BE AGREED | site quality and the station engineer | TO BE AGREED |
| Phase-4 records | for the life of the station | station users | TO BE AGREED |
| Secrets | for the life of the station | nobody — they are read by the process | rotating them, which invalidates old seals |

**Two things destruction must not do:**

- **Do not delete an evidence crop a sealed record still points at.** The seal stays valid — it
  covers the record, not the bytes — but the verdict stops being checkable, and a record whose
  evidence is gone should be described that way rather than presented as substantiated.
- **Do not edit any of these files to remove a line.** Every one of them is append-only by design;
  a file with a line removed is indistinguishable from a file that was written wrong, which is
  exactly the ambiguity the seal and the audit log exist to remove. Destroy whole artefacts, on a
  stated date, with a note saying what was destroyed and by whom.

## At the end of the pilot

1. Export every sealed record and verify each seal with `verify_seal` **before** anything is removed.
2. Produce the telemetry summary; keep it with the report.
3. Destroy whatever §"Periods" says is destroyed, and write down that it was done.
4. Rotate `do_token_secret`, `verify_seal_secret` and `pilot_telemetry_salt` if the station is
   redeployed to another customer. Old seals stop verifying, which is correct: they belong to the
   previous engagement.
