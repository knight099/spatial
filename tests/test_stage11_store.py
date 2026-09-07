"""Stage 11 Task 4: links held beside the world, bounded both ways, confirmed by a person.

The trap this file is written against is a store that honours *one* of its two bounds. A count
bound alone passes any test that only adds links; an age bound alone passes any test that only
advances the clock. So the two are asserted separately, each with the other one held wide open,
and each by an exact surviving count rather than by an inequality.

The second trap is the central decision. A link store that quietly wrote onto the world object
would pass every test in this file — so the last two tests walk the world's own annotations and
this package's source, and each pairs its absence with a positive over the same walk.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText
from core.fusion.models import BASIS_CEILING, Link, LinkBasis, link_description
from core.fusion.skills import (
    CONFIRM_SKILL,
    LIST_SKILL,
    NO_HANDLE,
    STALE_HANDLE,
    FusionBroker,
)
from core.fusion.skills import register as register_fusion
from core.fusion.store import (
    LINK_STORE_MAX_AGE_S,
    LINK_STORE_MAX_LINKS,
    LinkStore,
    UnknownLink,
)
from core.world.models import WorldObject

REPO = Path(__file__).resolve().parent.parent
FUSION = REPO / "core" / "fusion"

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"

DESK_LABEL = UntrustedText(value="bracket", source=UntrustedSource.vision_model)
SCREEN_LABEL = UntrustedText(value="Row 12: BRK-4471", source=UntrustedSource.host_screen)

#: The two bounds, exercised one at a time. Small enough to assert exact survivors.
FEW = 3
BRIEF_S = 10.0

Argument = str | bool | int | float


def a_link(
    index: int,
    *,
    at_s: float,
    object_id: str | None = None,
    element: str | None = None,
) -> Link:
    return Link(
        id=f"link-{index}",
        desk_object_id=object_id or f"object-{index}",
        screen_element=element or f"element-{index}",
        basis=LinkBasis.spatial_proximity,
        confidence=0.4,
        observed_at_s=at_s,
        description=link_description(DESK_LABEL, SCREEN_LABEL),
    )


def credentials(role: Role) -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A gateway holding a fusion broker over one station's link store."""

    def __init__(
        self,
        tmp_path: Path,
        store: LinkStore,
        *,
        role: Role = Role.admin,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
    ) -> None:
        self.store = store
        self.registry = SkillRegistry()
        register_fusion(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        self.broker = FusionBroker(store)
        brokers: dict[str, ResourceBroker] = {self.broker.name: self.broker}
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            AuditLog(tmp_path / "audit.jsonl"),
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def request(self, skill: str, **arguments: Argument) -> SkillRequest:
        return SkillRequest(skill=skill, arguments=arguments)

    def run(
        self,
        skill: str,
        at_s: float = 1.0,
        *,
        confirmation_id: str | None = None,
        **arguments: Argument,
    ) -> SkillResult:
        request = SkillRequest(skill=skill, arguments=arguments, confirmation_id=confirmation_id)
        return self.gateway.execute(self.wire, request, at_s)

    def confirmed(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> SkillResult:
        confirmation = self.gateway.request_confirmation(
            self.session.id, self.request(skill, **arguments), at_s
        )
        return self.run(skill, at_s, confirmation_id=confirmation, **arguments)

    def handles(self, at_s: float = 1.0) -> dict[str, str]:
        """Every link's handle, keyed by the screen element it names."""
        listed = self.run(LIST_SKILL, at_s)
        assert listed.ok is True, listed.summary
        rows = listed.data["links"]
        assert isinstance(rows, list)
        found: dict[str, str] = {}
        for row in rows:
            assert isinstance(row, dict)
            element = row["screen_element"]
            handle = row["handle"]
            assert isinstance(element, str) and isinstance(handle, str)
            found[element] = handle
        return found


def python_files() -> list[Path]:
    return sorted(FUSION.rglob("*.py"))


# --- The bounds ---------------------------------------------------------------------------


def test_the_store_is_bounded_both_ways() -> None:
    """Two bounds, two assertions, each with the other held wide open."""
    # The count bound, with an age bound nothing can reach.
    by_count = LinkStore(max_links=FEW, max_age_s=1e6)
    dropped: list[str] = []
    for index in range(FEW + 4):
        dropped.extend(by_count.add(a_link(index, at_s=float(index)), now_s=float(index)))
    assert len(by_count) == FEW
    # Exactly the oldest four went, in order, and the survivors are the newest three by id.
    assert dropped == ["link-0", "link-1", "link-2", "link-3"], dropped
    assert [link.id for link in by_count.links()] == ["link-4", "link-5", "link-6"]

    # The age bound, with a count bound nothing can reach.
    by_age = LinkStore(max_links=1000, max_age_s=BRIEF_S)
    for index in range(4):
        by_age.add(a_link(index, at_s=float(index) * 2.0), now_s=6.0)
    assert len(by_age) == 4
    # 13 s in, the links observed at 0 s and 2 s are older than the 10 s window and the two
    # later ones are not. Exact, so a store that dropped everything or nothing fails.
    aged = by_age.add(a_link(9, at_s=13.0), now_s=13.0)
    assert sorted(aged) == ["link-0", "link-1"], aged
    assert [link.id for link in by_age.links()] == ["link-2", "link-3", "link-9"]

    # Both bounds are readable, so a caller can tell forgetting from quiet, and the defaults are
    # what a station gets.
    assert by_count.max_links == FEW
    assert by_age.max_age_s == pytest.approx(BRIEF_S)
    station = LinkStore()
    assert station.max_links == LINK_STORE_MAX_LINKS
    assert station.max_age_s == pytest.approx(LINK_STORE_MAX_AGE_S)
    assert LINK_STORE_MAX_LINKS == 256
    assert LINK_STORE_MAX_AGE_S == pytest.approx(300.0)

    # A bound that could not bound anything is refused rather than silently ignored.
    with pytest.raises(ValueError):
        LinkStore(max_links=0)
    with pytest.raises(ValueError):
        LinkStore(max_age_s=0.0)

    # And both indexes answer, so neither key is decorative.
    keyed = LinkStore()
    keyed.add(a_link(1, at_s=1.0, object_id="object-x", element="element-x"), now_s=1.0)
    keyed.add(a_link(2, at_s=1.0, object_id="object-x", element="element-y"), now_s=1.0)
    assert [link.id for link in keyed.for_object("object-x")] == ["link-1", "link-2"]
    assert [link.id for link in keyed.for_element("element-y")] == ["link-2"]
    assert keyed.for_object("object-nothing") == ()
    assert keyed.for_element("element-nothing") == ()


def test_a_stale_link_expires_rather_than_lingering() -> None:
    """The screen element is gone, so the link goes — and the removal is reported."""
    store = LinkStore()
    store.add(a_link(1, at_s=1.0, element="element-live"), now_s=1.0)
    store.add(a_link(2, at_s=1.0, element="element-closed"), now_s=1.0)
    assert len(store) == 2

    removed = store.expire(live_elements={"element-live"}, now_s=2.0)
    assert removed == ("link-2",), removed
    assert len(store) == 1
    assert [link.id for link in store.links()] == ["link-1"]
    # The index went with it: a link removed from one key and left in the other is a link that
    # comes back when somebody asks the other question.
    assert store.for_element("element-closed") == ()
    assert store.for_object("object-2") == ()
    assert [link.id for link in store.for_element("element-live")] == ["link-1"]

    # And a screen where everything is still open removes nothing: the count before and after,
    # by value, so "expire everything" would fail here.
    again = store.expire(live_elements={"element-live"}, now_s=3.0)
    assert again == ()
    assert len(store) == 1


# --- The confirmation ---------------------------------------------------------------------


def test_confirming_a_link_is_consequential_and_names_a_handle(tmp_path: Path) -> None:
    """The tier by value, one argument that is a handle, and a stale handle refused."""
    registry = SkillRegistry()
    register_fusion(registry)
    confirm = registry.get(CONFIRM_SKILL)
    assert confirm.tier is RiskTier.consequential
    assert confirm.capabilities == frozenset({Capability.surface_read})
    # Exactly one argument, and no raw id anywhere in the schema: a caller able to name an
    # object and an element could confirm a link the desk never proposed, at the top of the
    # ranking.
    assert dict(confirm.argument_schema) == {"link": str}
    listing = registry.get(LIST_SKILL)
    assert listing.tier is RiskTier.info
    assert dict(listing.argument_schema) == {}

    store = LinkStore()
    store.add(a_link(1, at_s=1.0, element="element-live"), now_s=1.0)
    desk = Desk(tmp_path, store)

    handle = desk.handles()["element-live"]
    # The handle is not the link's own id, and the id is not published: an id would make the
    # indirection decorative.
    assert handle != "link-1"

    made = desk.confirmed(CONFIRM_SKILL, 2.0, link=handle)
    assert made.ok is True, made.summary
    assert made.data["basis"] == LinkBasis.operator_confirmed.value
    assert made.data["confidence"] == pytest.approx(BASIS_CEILING[LinkBasis.operator_confirmed])
    assert made.data["confirmed_by"] == "who"
    assert "link-1" not in made.data.values()

    held = store.links()[0]
    assert held.confirmed_by is not None
    assert held.confirmed_by.principal_id == "who"
    assert held.confirmed_by.confirmed_at_s == pytest.approx(2.0)
    assert held.basis is LinkBasis.operator_confirmed

    # The paired refusals. A handle the desk never minted resolves to nothing rather than to
    # whichever link happens to be there.
    unknown = desk.confirmed(CONFIRM_SKILL, 3.0, link="handle-nobody-minted")
    assert unknown.ok is False
    assert unknown.summary == STALE_HANDLE
    # And the link's *own id* is refused, which is the assertion the handle exists for: an id is
    # a string a page or a model can compose, so a broker that fell back to treating the
    # argument as an id would make every link nameable without the desk having offered it.
    by_id = desk.confirmed(CONFIRM_SKILL, 3.5, link="link-1")
    assert by_id.ok is False
    assert by_id.summary == STALE_HANDLE
    assert store.links()[0].basis is LinkBasis.operator_confirmed  # from the confirmation above
    # And a handle for a link that has since expired is refused the same way, which is the
    # answer that matters: the element is gone, so nothing should be confirmed about it.
    store.expire(live_elements=set(), now_s=4.0)
    assert len(store) == 0
    gone = desk.confirmed(CONFIRM_SKILL, 5.0, link=handle)
    assert gone.ok is False
    assert gone.summary == STALE_HANDLE

    # A confirmation naming no link at all says so rather than confirming something.
    nothing = desk.confirmed(CONFIRM_SKILL, 6.0, link="")
    assert nothing.ok is False
    assert nothing.summary == NO_HANDLE

    # The store itself refuses an unheld id, which is what the broker's refusal rests on.
    with pytest.raises(UnknownLink):
        store.confirm("link-1", principal_id="who", now_s=7.0)

    # And the handles are per session: a session that has ended holds none.
    surfaced = desk.broker.handle_count(desk.session.id)
    assert surfaced >= 1
    desk.broker.forget(desk.session.id)
    assert desk.broker.handle_count(desk.session.id) == 0


# --- The central decision -----------------------------------------------------------------


def test_the_world_gained_no_link_field() -> None:
    """A link is a hypothesis, so it is not a field on the thing the desk believes exists."""
    annotations = WorldObject.model_fields
    names = set(annotations)
    for banned in ("link", "links", "screen", "screen_element", "element", "fusion"):
        assert banned not in names, (banned, sorted(names))
    # No field's *type* comes from this package either, however it is named.
    for name, field in annotations.items():
        rendered = str(field.annotation)
        assert "fusion" not in rendered.lower(), (name, rendered)
        assert "Link" not in rendered, (name, rendered)

    # The paired positive over the same fields: the world still says what it does know about an
    # object's identity, so this is an assertion about a populated model rather than an empty one.
    assert "identity" in names
    assert len(names) > 5, sorted(names)

    # And the package cannot reach the world to write one: no `core.world` import at any scope.
    for path in python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("core.world"), (path.name, alias.name)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("core.world"), path.name


def test_nothing_here_writes_the_timeline() -> None:
    """No timeline is reachable at all, and the walk did find the store's own `add`.

    Not "no `.append` anywhere": this package appends to its own index lists, and a rule that
    banned the method name would be satisfied by spelling it `extend`. What is asserted is that
    nothing here can *name* a timeline — no import, no `Timeline`, and no attribute called
    `timeline` on anything it was handed. A history it cannot reach is a history it cannot write.
    """
    reaches: list[str] = []
    store_methods: list[str] = []
    for path in python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and "timeline" in node.attr.lower():
                reaches.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
            if isinstance(node, ast.Name) and "timeline" in node.id.lower():
                reaches.append(f"{path.name}:{node.lineno} {node.id}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "timeline" not in alias.name.lower(), (path.name, alias.name)
            if isinstance(node, ast.ImportFrom):
                assert "timeline" not in (node.module or "").lower(), path.name
                for alias in node.names:
                    assert "timeline" not in alias.name.lower(), (path.name, alias.name)
            if isinstance(node, ast.FunctionDef) and path.name == "store.py":
                store_methods.append(node.name)
    assert reaches == [], reaches
    # The paired positive over the same walk: the store really does have the methods this task
    # asked for, so the absences above are about a populated package.
    for expected in ("add", "links", "for_object", "for_element", "confirm", "expire"):
        assert expected in store_methods, (expected, store_methods)
