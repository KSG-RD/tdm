"""A reader for NI's TDM/TDX measurement format.

>>> import tdm
>>> f = tdm.open("run.tdm")
>>> f.groups()                       # group names, in header order
>>> f.labels_in(f.groups()[0])       # channel names in one group
>>> f.read(f.groups()[0], "torque")
"""

from __future__ import annotations

from .decode import MissingDataPolicy
from .errors import (
    TdmError,
    UnsupportedFormatError,
    UnsupportedRepresentationError,
    UnsupportedValueTypeError,
)
from .file import TdmFile, open  # noqa: A004


def version() -> str:
    """The installed package version.

    The package version is inferred from the git tag via hatch-vcs.

    Raises:
        importlib.metadata.PackageNotFoundError: If the package is not installed
            (for example a bare source checkout).
    """
    from importlib.metadata import version as _distribution_version

    return str(_distribution_version("tdm"))


__all__ = (
    "MissingDataPolicy",
    "TdmError",
    "TdmFile",
    "UnsupportedFormatError",
    "UnsupportedRepresentationError",
    "UnsupportedValueTypeError",
    "open",
    "version",
)
