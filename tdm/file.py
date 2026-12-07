"""Open and read TDM files with a file abstraction.

:func:`open` returns a :class:`TdmFile`, a format-native view over one header and
its linked data files. It knows nothing about the host application's read model
(no ``Source`` protocol, no naming conventions), so the library can be extracted
into its own package unchanged. A host adapts it with a thin wrapper.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .decode import (
    DEFAULT_FLAGS,
    DEFAULT_MISSING_DATA,
    FlagsPolicy,
    MissingDataPolicy,
    RawLinearOrder,
    read_channel,
)
from .describe import Summary, describe
from .header import (
    EXPECTED_FORMAT_VERSION,
    TdmHeader,
    read_header,
)

logger = logging.getLogger(__name__)


class TdmFile:
    """One TDM header and its linked data files."""

    def __init__(
        self,
        path: str | Path,
        *,
        flags: FlagsPolicy = DEFAULT_FLAGS,
        raw_order: RawLinearOrder = "offset_factor",
        missing_data: MissingDataPolicy = DEFAULT_MISSING_DATA,
        format_version: int | None = EXPECTED_FORMAT_VERSION,
    ) -> None:
        """Parse the header and prepare the group and label lookups.

        Args:
            path: Path to the ``.tdm`` header.
            flags: How to apply a channel's ``flags`` validity mask.
            raw_order: How to read ``raw_linear`` ``generation_parameters``.
            missing_data: How to treat a channel with no value column.
            format_version: The ``<usi:tdm version>`` major version to require,
                or ``None`` to accept any.
        """
        self.path = Path(path)
        self.flags = flags
        self.raw_order = raw_order
        self.missing_data = missing_data
        self.header: TdmHeader = read_header(self.path, format_version=format_version)
        self._names = {
            channel_id: channel.name
            for channel_id, channel in self.header.channels.items()
        }
        # Channels that carry data, so a listed label can always be read. The
        # empty ones are worked out once, not per lookup.
        self._with_data = {
            channel_id
            for channel_id in self.header.channels
            if not self.header.has_no_data(channel_id)
        }
        # ``group -> {label: [channel_id, ...]}``: the read path is one dict
        # lookup, and a repeated name keeps every channel so a valueless one does
        # not shadow a readable one.
        self._group_labels: dict[str, dict[str, list[str]]] = {}
        for group in self.header.groups:
            labels: dict[str, list[str]] = {}
            for channel_id in group.channel_ids:
                name = self._names.get(channel_id, "")
                if name:
                    labels.setdefault(name, []).append(channel_id)
            self._group_labels[group.name] = labels
        # Built on the first ``unit()`` call: the header is immutable, so it
        # cannot go stale, and a caller that only reads samples never pays for it.
        self._units: dict[str, str | None] | None = None
        logger.debug(
            "opened tdm",
            extra={
                "path": str(self.path),
                "version": self.header.version,
                "exporter": self.header.exporter,
                "exporter_version": self.header.exporter_version,
                "channels": len(self.header.channels),
                "groups": len(self.header.groups),
            },
        )

    def groups(self) -> list[str]:
        """Group names, in header order."""
        return [group.name for group in self.header.groups]

    def _lists_missing(self) -> bool:
        """Whether a valueless channel still appears in the label lists."""
        return self.missing_data.action != "drop"

    def labels(self) -> list[str]:
        """Distinct channel names across all groups."""
        seen: dict[str, None] = {}
        for channel_id, name in self._names.items():
            if not name:
                continue
            if not self._lists_missing() and channel_id not in self._with_data:
                continue
            seen.setdefault(name, None)
        return list(seen)

    def labels_in(self, group: str) -> list[str]:
        """Distinct channel names present in ``group``.

        Raises:
            KeyError: If ``group`` is unknown.
        """
        labels = self._group_labels.get(group)
        if labels is None:
            raise KeyError(f"unknown group: {group!r}")
        if self._lists_missing():
            return list(labels)
        return [
            name
            for name, channel_ids in labels.items()
            if any(channel_id in self._with_data for channel_id in channel_ids)
        ]

    def unit(self, label: str) -> str | None:
        """The header's ``unit_string`` for ``label``, or ``None`` when absent."""
        if self._units is None:
            # The header's ``unit_string`` verbatim; the library never parses it.
            self._units = {
                channel.name: (channel.unit_string or None)
                for channel in self.header.channels.values()
                if channel.name
            }
        return self._units.get(label)

    def read(self, group: str, label: str) -> np.ndarray:
        """Read one label's samples from ``group``.

        Raises:
            KeyError: If ``group`` or ``label`` is unknown, or the label's only
                channels have no value column and ``missing_data`` says to raise.
            FileNotFoundError: If the backing data file is missing.
            UnsupportedRepresentationError: If the representation is unknown.
            UnsupportedValueTypeError: If the value type or a waveform channel is
                not decoded yet.
            ValueError: On a structural inconsistency in the header, or a flags
                mismatch when ``self.flags`` says to raise.
        """
        labels = self._group_labels.get(group)
        if labels is None:
            raise KeyError(f"unknown group: {group!r}")
        channel_ids = labels.get(label)
        if channel_ids is None:
            raise KeyError(f"unknown label: {label!r} in {group!r}")
        for channel_id in channel_ids:
            if channel_id in self._with_data:
                return read_channel(
                    self.header,
                    channel_id,
                    flags=self.flags,
                    raw_order=self.raw_order,
                )
        # The label exists, but only on channels that carry no values. ``drop``
        # never lists those, so a read of one is an unknown label; the other
        # actions list it and answer empty (``warn`` logs once).
        action = self.missing_data.action
        if action == "drop":
            raise KeyError(f"unknown label: {label!r} in {group!r}")
        if action == "raise":
            raise KeyError(f"channel {label!r} in {group!r} has no value column")
        if action == "warn":
            logger.warning(
                "channel has no data",
                extra={"channel": label, "group": group, "path": str(self.path)},
            )
        return np.empty(0, dtype=np.float64)

    def describe(self) -> Summary:
        """Return the structural summary for ``inspect``."""
        return describe(self.header)


def open(  # noqa: A001 - mirrors the builtin, as ``io.open`` does
    path: str | Path,
    *,
    flags: FlagsPolicy = DEFAULT_FLAGS,
    raw_order: RawLinearOrder = "offset_factor",
    missing_data: MissingDataPolicy = DEFAULT_MISSING_DATA,
    format_version: int | None = EXPECTED_FORMAT_VERSION,
) -> TdmFile:
    """Open a TDM header and its linked data files.

    Args:
        path: Path to the ``.tdm`` header.
        flags: How to apply a channel's ``flags`` validity mask.
        raw_order: How to read ``raw_linear`` ``generation_parameters``.
        missing_data: How to treat a channel with no value column.
        format_version: The ``<usi:tdm version>`` major version to require, or
            ``None`` to accept any.

    Returns:
        The opened :class:`TdmFile`.
    """
    return TdmFile(
        path,
        flags=flags,
        raw_order=raw_order,
        missing_data=missing_data,
        format_version=format_version,
    )
