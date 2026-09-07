from __future__ import annotations

from fastapi import FastAPI

from apps.spatial_server.context import ServerContext
from apps.spatial_server.lifespan import lifespan
from apps.spatial_server.routes import register_routes


def create_app(context: ServerContext | None = None) -> FastAPI:
    app = FastAPI(title="Spatial", version="0.1.0", lifespan=lifespan)
    app.state.context = context or ServerContext.create()
    register_routes(app)
    return app
