"""Exceptions raised by the TDM reader."""

from __future__ import annotations


class TdmError(Exception):
    """Base class for every error this library raises."""


class UnsupportedFormatError(TdmError, ValueError):
    """The header declares a format version this reader does not handle.

    Raised before any decoding, so a future format never yields plausible but
    wrong numbers. ``format_version=None`` on :func:`open` disables the check.
    """


class UnsupportedRepresentationError(TdmError, NotImplementedError):
    """A channel uses a storage representation the reader does not implement."""


class UnsupportedValueTypeError(TdmError, NotImplementedError):
    """A channel's bulk value type is not decoded yet."""
