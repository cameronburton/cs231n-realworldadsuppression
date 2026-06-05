import logging

try:
    from rich.logging import RichHandler
except ImportError:
    RichHandler = None

def get_logger(name: str) -> logging.Logger:
    handlers = [RichHandler(rich_tracebacks=True)] if RichHandler else [logging.StreamHandler()]
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=handlers,
    )
    return logging.getLogger(name)
