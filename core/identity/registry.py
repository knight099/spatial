from collections import defaultdict
from datetime import datetime

from core.identity.models import EntityIdentity, EntityKind, ObservationAssociation


class IdentityRegistry:
    """Stable logical IDs independent of camera-local tracks or sensor vendors."""

    def __init__(self) -> None:
        self._entities: dict[str, EntityIdentity] = {}
        self._associations: dict[str, list[ObservationAssociation]] = defaultdict(list)
        self._counters: defaultdict[str, int] = defaultdict(int)

    def create(
        self,
        kind: EntityKind,
        entity_id: str | None = None,
        created_at: datetime | None = None,
    ) -> EntityIdentity:
        if entity_id is None:
            self._counters[kind] += 1
            entity_id = f"{kind}_{self._counters[kind]:03d}"
        # Named arguments in both branches, not a `**dict[str, object]` splat: the splat
        # is unverifiable, which is why it needed a silencing ignore, and it hid that
        # `kind` was typed `str` against a Literal field. Omitting `created_at` rather
        # than passing None is what lets the model's default_factory stamp it.
        identity = (
            EntityIdentity(id=entity_id, kind=kind)
            if created_at is None
            else EntityIdentity(id=entity_id, kind=kind, created_at=created_at)
        )
        self._entities[identity.id] = identity
        return identity

    def get(self, entity_id: str) -> EntityIdentity | None:
        return self._entities.get(entity_id)

    def associate(self, association: ObservationAssociation) -> None:
        self._associations[association.entity_id].append(association)

    def observations_for(self, entity_id: str) -> list[ObservationAssociation]:
        return list(self._associations[entity_id])
