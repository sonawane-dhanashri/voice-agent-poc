"""Run the mock booking service: ``python -m voice_agent.booking.service``."""

from __future__ import annotations

import uvicorn

from voice_agent.booking.service.app import create_app
from voice_agent.booking.service.repository import BookingRepository
from voice_agent.config import get_settings
from voice_agent.logging_setup import configure_logging, get_logger


def main() -> None:
    settings = get_settings()
    configure_logging(settings.app.logging)
    service_config = settings.app.booking_service

    repository = BookingRepository.from_seed_file(service_config.seed_file)
    get_logger(__name__).info(
        "booking_service_starting",
        bookings=len(repository),
        seed_file=str(service_config.seed_file),
    )

    app = create_app(repository, api_key=settings.secrets.require("booking_api_key"))
    # log_config=None keeps uvicorn on the logging configured above.
    uvicorn.run(app, host=service_config.host, port=service_config.port, log_config=None)


if __name__ == "__main__":
    main()
