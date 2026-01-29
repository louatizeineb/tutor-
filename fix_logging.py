import sys
import io
import logging
from typing import Optional, Any, cast


def setup_logging(logfile: str = "training.log",
                  level: int = logging.INFO,
                  fmt: str = "%(asctime)s - %(levelname)s - %(message)s"):
    # ...existing code...
    try:
        try:
            # Cast to Any so the type checker allows calling the runtime-only `reconfigure` method.
            cast(Any, sys.stdout).reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            cast(Any, sys.stderr).reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            # Fallback: wrap the binary buffer in a TextIOWrapper
            if hasattr(sys.stdout, "buffer"):
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
            if hasattr(sys.stderr, "buffer"):
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        # Last-resort: ignore, logging will still try to write but may replace characters
        pass

    # Remove existing handlers to avoid duplicate logs if module imported multiple times
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    # Create handlers: FileHandler with utf-8 + StreamHandler using sys.stdout
    file_handler = logging.FileHandler(logfile, encoding="utf-8")
    stream_handler = logging.StreamHandler(stream=sys.stdout)

    formatter = logging.Formatter(fmt)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)