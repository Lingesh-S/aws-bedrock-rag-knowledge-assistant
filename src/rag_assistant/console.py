"""Setup shared by the command line tools."""

import logging
import sys


def prepare_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # older Windows consoles lack some characters
    # It logs a full traceback before raising. The tools print a short message instead.
    logging.getLogger("langchain_aws").setLevel(logging.CRITICAL)
