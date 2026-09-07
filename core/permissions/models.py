from pydantic import BaseModel, Field


class Permission(BaseModel):
    subject: str
    resource: str
    actions: set[str] = Field(default_factory=set)


class PermissionSet:
    def __init__(self, permissions: list[Permission] | None = None) -> None:
        self._items = permissions or []

    def allows(self, subject: str, resource: str, action: str) -> bool:
        return any(item.subject == subject and item.resource == resource and action in item.actions for item in self._items)
