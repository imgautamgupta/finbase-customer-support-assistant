"""Run the FinBase backend with Uvicorn using settings from the environment.

Usage (from the ``backend`` directory)::

    .venv\\Scripts\\python.exe -m app --reload

``APP_HOST`` and ``APP_PORT`` from ``.env`` / the process environment decide
where the server listens; ``--reload`` enables auto-reload for development.
"""

from __future__ import annotations

import argparse

import uvicorn

from app.config import get_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FinBase AI Customer Support Assistant backend."
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart the server when source files change (development only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=args.reload,
        log_level="debug" if settings.debug else "info",
    )


if __name__ == "__main__":
    main()
