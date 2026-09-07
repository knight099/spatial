import logging

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.app import create_app
from core.config import settings
from core.logging import configure_logging

logger = logging.getLogger(LOGGER_NAME)
configure_logging(settings.log_level)

app = create_app()
