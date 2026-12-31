"""rag-api: run the HTTP API."""

import uvicorn

from rag_assistant.api.app import create_app
from rag_assistant.config import Settings
from rag_assistant.console import prepare_console


def main() -> None:
    prepare_console()
    settings = Settings()
    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
