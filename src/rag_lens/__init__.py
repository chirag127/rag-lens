"""rag-lens package."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("rag-lens")
except PackageNotFoundError:
    __version__ = "0.0.0"
