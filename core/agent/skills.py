"""The two things a session may do to the desk's memory, and nothing else.

`memory.recall` is `info`: reading back what this bench remembers changes nothing, and a desk
that had to ask before remembering would be unusable.

`memory.forget` is `consequential`, and the tier is the argument. Forgetting is the one
irreversible thing this package can do — there is no tombstone, no undo journal entry that
could put the words back, and a `reversible` skill whose reverser cannot reverse is worse than
a confirmation. So the gateway asks, and audits either way.

There is deliberately no `memory.remember` skill. Records are written by
`MemoryStore.summarise_timeline` from the timeline, and by the loop from a model's summary at
the end of a turn — both inside the process, both already bounded. A skill that let a caller
write arbitrary prose into what the model is shown next turn would be a prompt-injection
channel with a capability attached to it.

The broker lives here rather than in `core/do/brokers/` for the reason `GuidanceBroker` does:
it hands over `MemoryRecord`s, which are `core.agent` types, and `core/do/` importing
`core/agent/` to hold them would point the dependency the wrong way. `ResourceBroker` is a
Protocol, so this satisfies it structurally without either package importing the other.
"""

from __future__ import annotations

from core.agent.memory import MemoryKind, MemoryStore
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability

BROKER_NAME = "memory"
RECALL_SKILL = "memory.recall"
FORGET_SKILL = "memory.forget"

#: How many records one recall may return. A cap here as well as in the context assembler,
#: because a skill result reaches an operator's panel too.
MAX_RECALL = 8


class MemoryBroker:
    """The desk's memory, reachable from a skill and from nowhere else."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.memory_read})

    @property
    def store(self) -> MemoryStore:
        return self._store

    def forget(self, session_id: str) -> None:
        """A desk remembers its own bench, not a session, so nothing is minted per session
        and nothing is dropped when one ends. The name is `ResourceBroker`'s, not a verb
        about memory — `memory.forget` is the skill that forgets."""


def _memory(context: SkillContext) -> MemoryBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, MemoryBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an operator
        # can read, where a TypeError would surface as a crash.
        raise LookupError("This desk has no memory broker")  # noqa: TRY004
    return broker


def recall(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Read back what this bench remembers about a phrase.

    Both arguments are required, because `PolicyEngine` requires every key in a schema — an
    absent one is a denial, not a default. An empty `query` means every record and an empty
    `kind` means both kinds, so "everything" is stated rather than implied by omission.
    """
    store = _memory(context).store
    query = request.arguments.get("query", "")
    if not isinstance(query, str):
        return SkillResult(ok=False, summary="A recall takes a phrase to look for.")
    kind_name = request.arguments.get("kind")
    kind: MemoryKind | None = None
    if isinstance(kind_name, str) and kind_name:
        try:
            kind = MemoryKind(kind_name)
        except ValueError:
            return SkillResult(
                ok=False,
                summary=f"There is no memory kind called {kind_name!r}; it is episodic or spatial.",
            )
    records = store.recall(query, limit=MAX_RECALL, kind=kind)
    return SkillResult(
        ok=True,
        summary=f"{len(records)} remembered of at most {MAX_RECALL}.",
        data={
            "records": [
                {
                    "id": record.id,
                    "kind": str(record.kind),
                    # Carried through, because a model-authored line that arrived looking like
                    # a measurement is the whole failure this field exists to prevent.
                    "authored_by": str(record.authored_by),
                    "text": record.text,
                    "written_at_s": record.written_at_s,
                }
                for record in records
            ]
        },
    )


def forget(context: SkillContext, request: SkillRequest) -> SkillResult:
    """Remove one remembered record. Asked for first, audited either way."""
    store = _memory(context).store
    record_id = request.arguments.get("record_id")
    if not isinstance(record_id, str) or not record_id:
        return SkillResult(ok=False, summary="Forgetting names one record.")
    outcome = store.forget(record_id, at_s=context.now_s)
    if not outcome.existed:
        return SkillResult(ok=False, summary=f"There is nothing remembered called {record_id!r}.")
    return SkillResult(
        ok=True,
        summary=f"Forgot {record_id}.",
        data={"record_id": record_id, "at_s": outcome.at_s},
    )


def register(registry: SkillRegistry) -> None:
    registry.register(
        SkillSpec(
            name=RECALL_SKILL,
            tier=RiskTier.info,
            capabilities=frozenset({Capability.memory_read}),
            argument_schema={"query": str, "kind": str},
            handler=recall,
            description="Read back what this bench remembers.",
        )
    )
    registry.register(
        SkillSpec(
            name=FORGET_SKILL,
            tier=RiskTier.consequential,
            capabilities=frozenset({Capability.memory_write}),
            argument_schema={"record_id": str},
            handler=forget,
            description="Forget one remembered thing. There is no way to put it back.",
        )
    )


__all__ = [
    "BROKER_NAME",
    "FORGET_SKILL",
    "MAX_RECALL",
    "RECALL_SKILL",
    "MemoryBroker",
    "forget",
    "recall",
    "register",
]
