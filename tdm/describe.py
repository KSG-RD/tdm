"""Build and render an informational summary of a TDM header and its data files."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, TypedDict

from .data import data_file
from .header import (
    DTYPE_SIZES,
    SUPPORTED_REPRESENTATIONS,
    Interleaved,
)

if TYPE_CHECKING:
    from .header import TdmHeader

TIME_SENSOR_NAME = "Laufzeit[s]_Sample"

_DEFAULT_GROUP_LIMIT = 12


class FileInfo(TypedDict):
    """One linked data file and how it resolved."""

    url: str
    path: str | None
    present: bool
    bytes: int | None
    implied_bytes: int
    byte_order: str
    blocks: int


class MetadataInfo(TypedDict):
    """Header and instance metadata shown by ``inspect``."""

    name: str
    title: str
    author: str
    description: str
    datetime: str
    instance_attributes: list[dict[str, str]]


class StorageInfo(TypedDict):
    """Channel-wise vs block-wise block counts."""

    style: str
    block: int
    block_bm: int


class GroupInfo(TypedDict):
    """One channel group."""

    index: int
    name: str
    channels: int
    sample_length: int
    has_time: bool


class SensorInfo(TypedDict):
    """A distinct sensor name and its representation."""

    name: str
    value_type: str
    representation: str
    count: int


class Summary(TypedDict):
    """The full ``inspect`` summary (also the ``--json`` document)."""

    tdm: dict[str, Any]
    exporter: dict[str, str]
    namespace: str
    byte_order: str
    files: list[FileInfo]
    storage: StorageInfo
    counts: dict[str, int]
    datatypes: dict[str, int]
    representations: dict[str, int]
    implied_bytes: int
    metadata: MetadataInfo
    groups: list[GroupInfo]
    sensors: list[SensorInfo]
    warnings: list[str]


def describe(header: TdmHeader) -> Summary:
    """Collect a machine-readable structural summary of a TDM header."""
    files: list[FileInfo] = []
    warnings: list[str] = []
    for index, file_ref in enumerate(header.files):
        resolved = data_file(header, index)
        # One stat answers both "is it there" and "how big"; a missing file
        # raises OSError rather than a second round trip.
        try:
            size: int | None = resolved.stat().st_size
        except OSError:
            size = None
        implied = header.implied_bytes_for(index)
        files.append(
            {
                "url": file_ref.url,
                "path": str(resolved),
                "present": size is not None,
                "bytes": size,
                "implied_bytes": implied,
                "byte_order": file_ref.byte_order,
                "blocks": sum(
                    1 for block in header.blocks.values() if block.file_index == index
                ),
            }
        )
        if size is None:
            warnings.append(
                f"data file not found: {file_ref.url} (expected {resolved})"
            )
        elif size < implied:
            warnings.append(
                f"data file {file_ref.url} is smaller than implied "
                f"({size} < {implied} bytes)"
            )
    if not header.files:
        warnings.append("header links no data file")

    unsupported = sorted(
        {
            localcolumn.sequence_representation
            for localcolumn in header.localcolumns.values()
            if localcolumn.sequence_representation not in SUPPORTED_REPRESENTATIONS
        }
    )
    if unsupported:
        warnings.append(
            "unsupported sequence_representation: "
            + ", ".join(unsupported)
            + " (reading those channels raises)"
        )

    # A block whose value type we do not size contributes 0 to the implied size,
    # so a short file would not be flagged. Say so instead of staying silent.
    unknown_types = sorted(
        {
            block.value_type
            for block in header.blocks.values()
            if block.value_type not in DTYPE_SIZES
        }
    )
    if unknown_types:
        warnings.append(
            "unknown valueType (implied size not computed): " + ", ".join(unknown_types)
        )

    # Channels that carry no data are dropped from the label lists; say how many.
    empty = sum(1 for channel_id in header.channels if header.has_no_data(channel_id))
    if empty:
        warnings.append(
            f"{empty} channel(s) carry no data and are not listed "
            "(reader.missing_data controls this)"
        )

    metadata_summary: MetadataInfo = {
        "name": header.metadata.get("name", ""),
        "title": header.metadata.get("title", ""),
        "author": header.metadata.get("author", ""),
        "description": header.metadata.get("description", ""),
        "datetime": header.metadata.get("datetime", ""),
        "instance_attributes": [
            {"name": name, "value": value}
            for name, value in header.instance_attributes.items()
        ],
    }

    groups: list[GroupInfo] = []
    for index, group in enumerate(header.groups):
        names = [
            header.channels[cid].name
            for cid in group.channel_ids
            if cid in header.channels
        ]
        groups.append(
            {
                "index": index,
                "name": group.name,
                "channels": len(group.channel_ids),
                "sample_length": header.sample_length(group),
                "has_time": TIME_SENSOR_NAME in names,
            }
        )

    sensor_map: dict[str, SensorInfo] = {}
    for channel in header.channels.values():
        if not channel.name:
            continue
        block = header.block_for_channel(channel.id)
        localcolumn = (
            header.localcolumns.get(channel.localcolumn_id)
            if channel.localcolumn_id is not None
            else None
        )
        entry = sensor_map.setdefault(
            channel.name,
            {
                "name": channel.name,
                "value_type": block.value_type if block else "",
                "representation": localcolumn.sequence_representation
                if localcolumn
                else "",
                "count": 0,
            },
        )
        entry["count"] += 1

    sensors = sorted(sensor_map.values(), key=lambda item: item["name"])

    wide = sum(1 for block in header.blocks.values() if isinstance(block, Interleaved))
    storage: StorageInfo = {
        "style": header.storage_style,
        "block": len(header.blocks) - wide,
        "block_bm": wide,
    }

    return {
        "tdm": {
            "path": str(header.path),
            "container": header.container,
            "encoding": header.encoding,
            "header_bytes": header.header_bytes,
        },
        "exporter": {
            "name": header.exporter,
            "version": header.exporter_version,
        },
        "namespace": header.namespace,
        "byte_order": header.byte_order,
        "files": files,
        "storage": storage,
        "counts": {
            "channel_groups": len(header.groups),
            "channels": len(header.channels),
            "blocks": len(header.blocks),
            "localcolumns": len(header.localcolumns),
            "submatrices": len(header.submatrices),
            "distinct_sensors": len(sensors),
        },
        "datatypes": dict(Counter(b.value_type for b in header.blocks.values())),
        "representations": dict(
            Counter(lc.sequence_representation for lc in header.localcolumns.values())
        ),
        "implied_bytes": header.implied_bytes,
        "metadata": metadata_summary,
        "groups": groups,
        "sensors": sensors,
        "warnings": warnings,
    }
