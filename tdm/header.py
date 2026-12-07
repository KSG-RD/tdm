"""Read the structural layout of a TDM header (ZIP-wrapped or plain XML).

Only the header is parsed here. Samples live in the external data files the
header links by ``url`` and are read via
:mod:`.data`. The header XML uses a ``usi:`` namespace for
its outer elements while ``file``/``block``/``tdm_*``/``localcolumn`` are
unprefixed, so lookups are done accordingly.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, NamedTuple
from xml.etree import ElementTree as ET

from .errors import UnsupportedFormatError

# Bytes read to detect the XML encoding before parsing; enough for a BOM and the
# declaration, which is all we look at.
_ENCODING_PREFIX_BYTES = 400

USI_NS = "http://www.ni.com/Schemas/USI/1_0"
USI = f"{{{USI_NS}}}"

# The ``<usi:tdm version="...">`` major version this reader handles. It has been
# ``1.0`` in every file since 2010s and a bump would indicate breaking changes,
# although a bump seems unlikely.
EXPECTED_FORMAT_VERSION = 1

# ``valueType`` -> (NumPy kind string, item size in bytes). The kind is empty for
# the types the reader can size but not parse as numbers -- a 16-byte datetime and
# variable-length text -- so ``sample_dtype`` rejects them.
VALUE_TYPES: dict[str, tuple[str, int]] = {
    "eInt8Usi": ("i1", 1),
    "eInt16Usi": ("i2", 2),
    "eInt32Usi": ("i4", 4),
    "eInt64Usi": ("i8", 8),
    "eUInt8Usi": ("u1", 1),
    "eUInt16Usi": ("u2", 2),
    "eUInt32Usi": ("u4", 4),
    "eUInt64Usi": ("u8", 8),
    "eFloat32Usi": ("f4", 4),
    "eFloat64Usi": ("f8", 8),
    "eTimeUsi": ("", 16),
    "eStringUsi": ("", 0),
}

# Item size per value type; a type we do not know sizes to 0.
DTYPE_SIZES: dict[str, int] = {name: size for name, (_, size) in VALUE_TYPES.items()}

# The representations whose samples are the stored numbers, read as-is. ``""``
# counts as ``explicit`` because older headers omit the element. Only such a
# channel can be "empty" (declared with no values at all); a generated channel
# with nothing to generate from is malformed instead.
READ_AS_IS_REPRESENTATIONS: frozenset[str] = frozenset({"", "explicit"})

# Every ``sequence_representation`` the reader applies; anything else fails loudly
# rather than return the stored numbers, which would be wrong.
SUPPORTED_REPRESENTATIONS: frozenset[str] = READ_AS_IS_REPRESENTATIONS | {
    "implicit_linear",
    "raw_linear",
}

# ``valueType`` values the reader cannot decode yet. Reading one raises rather
# than treating the bytes as the wrong shape: ``eTimeUsi`` is a 16-byte datetime
# and ``eStringUsi`` is variable-length text.
NOT_IMPLEMENTED_VALUE_TYPES: frozenset[str] = frozenset({"eTimeUsi", "eStringUsi"})

# Channel ``datatype`` (``DT_*``) a bulk ``valueType`` corresponds to, per the
# DIAdem spec ("must correspond with the bulk data type"). Implicit/raw channels
# are always ``DT_DOUBLE`` regardless of the raw block, so this only constrains
# ``explicit`` channels.
DATATYPE_VALUE_TYPES: dict[str, frozenset[str]] = {
    "DT_BYTE": frozenset({"eInt8Usi", "eUInt8Usi"}),
    "DT_SHORT": frozenset({"eInt16Usi", "eUInt16Usi"}),
    "DT_LONG": frozenset({"eInt32Usi", "eUInt32Usi"}),
    "DT_LONGLONG": frozenset({"eInt64Usi", "eUInt64Usi"}),
    "DT_FLOAT": frozenset({"eFloat32Usi"}),
    "DT_DOUBLE": frozenset({"eFloat64Usi"}),
    "DT_STRING": frozenset({"eStringUsi"}),
    "DT_DATE": frozenset({"eTimeUsi"}),
}

_ROOT_METADATA_KEYS = ("name", "title", "author", "description", "datetime")

_ID_RE = re.compile(r'id\("(.+?)"\)')


def _ids(text: str | None) -> list[str]:
    return [str(match) for match in _ID_RE.findall(text or "")]


def _dtype_size(value_type: str) -> int:
    return DTYPE_SIZES.get(value_type, 0)


@dataclass
class Contiguous:
    """A channel-wise ``block``: ``length`` items from ``offset``.

    ``file_index`` points into :attr:`TdmHeader.files`, so every block knows
    which file holds it.
    """

    offset: int
    length: int
    value_type: str
    file_index: int = 0

    def layout(self, item_size: int) -> tuple[int, int]:
        """``(byte offset, stride)`` of the channel's samples."""
        return self.offset, item_size

    def end(self) -> int:
        """Highest byte the block touches, exclusive."""
        return self.offset + self.length * _dtype_size(self.value_type)


@dataclass
class Interleaved:
    """A block-wise ``block_bm``: one channel in rows of ``row_bytes`` bytes.

    Rows start at ``base`` (the block's ``blockOffset``); the channel sits at
    ``channel_offset`` (its ``byteOffset``) in a row and repeats every
    ``row_bytes`` (``blockSize``).
    """

    base: int
    channel_offset: int
    row_bytes: int
    length: int
    value_type: str
    file_index: int = 0

    def layout(self, item_size: int) -> tuple[int, int]:
        """``(byte offset, stride)`` of the channel's samples."""
        return self.base + self.channel_offset, self.row_bytes or item_size

    def end(self) -> int:
        """Highest byte the block touches, exclusive, including row padding."""
        item = _dtype_size(self.value_type)
        return self.base + self.length * (self.row_bytes or item)


# A block is one of the two storage layouts above.
Block = Contiguous | Interleaved


class FileRef(NamedTuple):
    """A ``file`` element: a linked data file and its byte order."""

    url: str
    byte_order: str


@dataclass
class Channel:
    """A ``tdm_channel``."""

    id: str
    name: str
    localcolumn_id: str | None
    datatype: str = ""
    unit_string: str = ""
    instance_attributes: dict[str, str] = field(default_factory=dict)

    @property
    def waveform(self) -> bool:
        """Whether the channel carries LabVIEW waveform ``wf_*`` properties."""
        return any(key.startswith("wf_") for key in self.instance_attributes)


@dataclass
class LocalColumn:
    """A ``localcolumn`` (the value column of a channel)."""

    id: str
    sequence_representation: str
    values_id: str | None
    submatrix_id: str | None
    generation_parameters: str = ""
    flags_id: str | None = None


@dataclass
class Group:
    """A ``tdm_channelgroup`` (one group of channels)."""

    name: str
    channel_ids: list[str] = field(default_factory=list)
    submatrix_ids: list[str] = field(default_factory=list)


@dataclass
class TdmHeader:
    """Parsed structure of a TDM header."""

    path: Path
    container: str
    encoding: str
    header_bytes: int
    namespace: str
    version: str
    exporter: str
    exporter_version: str
    blocks: dict[str, Block] = field(default_factory=dict)
    channels: dict[str, Channel] = field(default_factory=dict)
    localcolumns: dict[str, LocalColumn] = field(default_factory=dict)
    submatrices: dict[str, int] = field(default_factory=dict)
    groups: list[Group] = field(default_factory=list)
    sequences: dict[str, str] = field(default_factory=dict)
    files: list[FileRef] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    instance_attributes: dict[str, str] = field(default_factory=dict)

    @property
    def byte_order(self) -> str:
        """Byte order of the first linked data file, or ``""``."""
        return self.files[0].byte_order if self.files else ""

    @property
    def storage_style(self) -> str:
        """``channel-wise``, ``block-wise`` or ``mixed`` based on block kinds."""
        wide = sum(
            1 for block in self.blocks.values() if isinstance(block, Interleaved)
        )
        if wide == 0:
            return "channel-wise"
        if wide == len(self.blocks):
            return "block-wise"
        return "mixed"

    def implied_bytes_for(self, file_index: int) -> int:
        """Highest byte the header implies for one data file, exclusive."""
        return max(
            (
                block.end()
                for block in self.blocks.values()
                if block.file_index == file_index
            ),
            default=0,
        )

    @property
    def implied_bytes(self) -> int:
        """Total bytes implied across all linked data files."""
        return sum(self.implied_bytes_for(index) for index in range(len(self.files)))

    def representation_for_channel(self, channel_id: str) -> str | None:
        """Return the ``sequence_representation`` of ``channel_id``."""
        channel = self.channels.get(channel_id)
        if channel is None or channel.localcolumn_id is None:
            return None
        localcolumn = self.localcolumns.get(channel.localcolumn_id)
        return localcolumn.sequence_representation if localcolumn else None

    def localcolumn_for_channel(self, channel_id: str) -> LocalColumn | None:
        """The value column of ``channel_id``, if resolvable."""
        channel = self.channels.get(channel_id)
        if channel is None or channel.localcolumn_id is None:
            return None
        return self.localcolumns.get(channel.localcolumn_id)

    def block_for_localcolumn(self, localcolumn: LocalColumn) -> Block | None:
        """The storage block a value column points at, if resolvable."""
        if localcolumn.values_id is None:
            return None
        block_id = self.sequences.get(localcolumn.values_id)
        if block_id is None:
            return None
        return self.blocks.get(block_id)

    def rows_for_localcolumn(self, localcolumn: LocalColumn) -> int | None:
        """The submatrix row count of a value column, if resolvable."""
        if localcolumn.submatrix_id is None:
            return None
        return self.submatrices.get(localcolumn.submatrix_id)

    def block_for_channel(self, channel_id: str) -> Block | None:
        """Return the storage block backing ``channel_id``, if resolvable."""
        localcolumn = self.localcolumn_for_channel(channel_id)
        if localcolumn is None:
            return None
        return self.block_for_localcolumn(localcolumn)

    def has_no_data(self, channel_id: str) -> bool:
        """Whether the channel is declared but carries no values at all.

        Only the read-as-is representations qualify: a channel whose samples are
        the stored numbers, pointing at no block, is how an exporter says "this
        channel is empty". An ``implicit_linear`` or ``raw_linear`` channel with
        nothing to read from is malformed instead, and its own error is more
        useful than treating it as empty.
        """
        localcolumn = self.localcolumn_for_channel(channel_id)
        if localcolumn is None:
            return True
        if localcolumn.sequence_representation not in READ_AS_IS_REPRESENTATIONS:
            return False
        return not localcolumn.generation_parameters and localcolumn.values_id is None

    def sample_length(self, group: Group) -> int:
        """Number of rows for the group.

        The group's own ``submatrices`` reference is preferred; headers that omit
        it fall back to the first channel's submatrix.
        """
        for submatrix_id in group.submatrix_ids:
            rows = self.submatrices.get(submatrix_id)
            if rows is not None:
                return rows
        for channel_id in group.channel_ids:
            localcolumn = self.localcolumn_for_channel(channel_id)
            if localcolumn is not None and localcolumn.submatrix_id is not None:
                rows = self.submatrices.get(localcolumn.submatrix_id)
                if rows is not None:
                    return rows
        return 0


def _detect_encoding(raw: bytes) -> str:
    """Name the XML encoding of a header, from its BOM or declaration."""
    if raw.startswith(b"\xff\xfe"):
        return "utf-16le"
    if raw.startswith(b"\xfe\xff"):
        return "utf-16be"
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    head = raw[:_ENCODING_PREFIX_BYTES].replace(b"\x00", b"").decode("ascii", "ignore")
    match = re.search(r'encoding=["\']([\w-]+)["\']', head.lower())
    return str(match.group(1)).lower() if match else "utf-8"


@contextmanager
def _header_stream(path: Path) -> Generator[tuple[IO[bytes], str, int]]:
    """Open the header XML as a binary stream, with its container and byte size.

    Yields:
        ``(stream, container, header_bytes)``. The stream is rewound to the
        start, so the caller can peek a prefix for the encoding and then parse
        from it. Returning a stream rather than bytes keeps the whole header out
        of memory: the largest real header is 41 MB of XML.
    """
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            # The header entry is normally named header.xml; fall back to the
            # first entry only if it is absent.
            name = "header.xml" if "header.xml" in names else names[0]
            with archive.open(name) as stream:
                yield stream, "zip", archive.getinfo(name).file_size
    else:
        with path.open("rb") as stream:
            yield stream, "xml", path.stat().st_size


def _text(element: ET.Element | None) -> str:
    return (element.text or "").strip() if element is not None else ""


def _named_attributes(element: ET.Element | None) -> dict[str, str]:
    """Map ``name`` to value for the children of an ``instance_attributes``.

    ``string_attribute`` stores its text in a child ``<s>``; the numeric ones
    store it directly, so both are collected.
    """
    if element is None:
        return {}
    return {
        child.get("name", ""): (
            _text(child.find("s")) or "".join(child.itertext()).strip()
        )
        for child in element
    }


def _parse_file(file_el: ET.Element, header: TdmHeader, file_index: int) -> None:
    header.files.append(
        FileRef(url=file_el.get("url", ""), byte_order=file_el.get("byteOrder", ""))
    )
    for tag in ("block", "block_bm"):
        for block in file_el.findall(tag):
            block_id = block.get("id")
            if block_id is None:
                continue
            if tag == "block":
                header.blocks[block_id] = Contiguous(
                    offset=int(block.get("byteOffset", "0")),
                    length=int(block.get("length", "0")),
                    value_type=block.get("valueType", ""),
                    file_index=file_index,
                )
            else:
                header.blocks[block_id] = Interleaved(
                    base=int(block.get("blockOffset", "0")),
                    channel_offset=int(block.get("byteOffset", "0")),
                    row_bytes=int(block.get("blockSize", "0")),
                    length=int(block.get("length", "0")),
                    value_type=block.get("valueType", ""),
                    file_index=file_index,
                )


def _parse_root_metadata(data: ET.Element, header: TdmHeader) -> None:
    tdm_root = data.find("tdm_root")
    if tdm_root is None:
        return
    for key in _ROOT_METADATA_KEYS:
        header.metadata[key] = _text(tdm_root.find(key))

    attributes = tdm_root.find("instance_attributes")
    if attributes is None:
        return
    for child in attributes:
        value = _text(child.find("s")) or "".join(child.itertext()).strip()
        header.instance_attributes[child.get("name", "")] = value


def _major(value: str) -> int | None:
    """The major component of a dotted version string, or ``None``."""
    head = value.strip().split(".", 1)[0]
    return int(head) if head.isdigit() else None


def read_header(
    tdm_path: str | Path,
    *,
    format_version: int | None = EXPECTED_FORMAT_VERSION,
) -> TdmHeader:
    """Parse a TDM header (ZIP-wrapped or plain XML) into a :class:`TdmHeader`.

    Args:
        tdm_path: Path to the ``.tdm`` header.
        format_version: The ``<usi:tdm version>`` major version to require, or
            ``None`` to accept any.

    Raises:
        UnsupportedFormatError: If the header's version does not match
            ``format_version``.
    """
    path = Path(tdm_path)
    with _header_stream(path) as (stream, container, header_bytes):
        prefix = stream.read(_ENCODING_PREFIX_BYTES)
        stream.seek(0)
        # Local, trusted instrument files; defusedxml is not warranted here.
        root = ET.parse(stream).getroot()  # noqa: S314
    encoding = _detect_encoding(prefix)
    namespace = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    version = root.get("version", "")

    if format_version is not None:
        found = _major(version)
        if found is not None and found != format_version:
            raise UnsupportedFormatError(
                f"{path.name}: TDM format version {version!r} is not the "
                f"supported {format_version} (pass format_version=None to accept it)"
            )

    documentation = root.find(f"{USI}documentation")
    exporter = _text(
        documentation.find(f"{USI}exporter") if documentation is not None else None
    )
    exporter_version = _text(
        documentation.find(f"{USI}exporterVersion")
        if documentation is not None
        else None
    )

    header = TdmHeader(
        path=path,
        container=container,
        encoding=encoding,
        header_bytes=header_bytes,
        namespace=namespace,
        version=version,
        exporter=exporter,
        exporter_version=exporter_version,
    )

    for file_index, file_el in enumerate(root.findall(".//file")):
        _parse_file(file_el, header, file_index)

    data = root.find(f"{USI}data")
    if data is None:
        return header

    _parse_root_metadata(data, header)

    # Value sequences carry their value type in the tag (``double_sequence``,
    # ``long_sequence``, ...). The block they point at is the same regardless,
    # so every ``*_sequence`` element is collected: a ``raw_linear`` channel over
    # int32 data points at a ``long_sequence``, not a ``double_sequence``.
    for sequence in data:
        if not sequence.tag.endswith("_sequence"):
            continue
        seq_id = sequence.get("id")
        values = sequence.find("values")
        if seq_id is None or values is None:
            continue
        external = values.get("external")
        if external is not None:
            header.sequences[seq_id] = external

    for channel in data.findall("tdm_channel"):
        channel_id = channel.get("id")
        if channel_id is None:
            continue
        local_columns = _ids(channel.findtext("local_columns"))
        header.channels[channel_id] = Channel(
            id=channel_id,
            name=(channel.findtext("name") or "").strip(),
            localcolumn_id=local_columns[0] if local_columns else None,
            datatype=(channel.findtext("datatype") or "").strip(),
            unit_string=(channel.findtext("unit_string") or "").strip(),
            instance_attributes=_named_attributes(channel.find("instance_attributes")),
        )

    for localcolumn in data.findall("localcolumn"):
        lc_id = localcolumn.get("id")
        if lc_id is None:
            continue
        values = _ids(localcolumn.findtext("values"))
        submatrix = _ids(localcolumn.findtext("submatrix"))
        flags = localcolumn.find("flags")
        header.localcolumns[lc_id] = LocalColumn(
            id=lc_id,
            sequence_representation=(
                localcolumn.findtext("sequence_representation") or ""
            ).strip(),
            values_id=values[0] if values else None,
            submatrix_id=submatrix[0] if submatrix else None,
            generation_parameters=(
                localcolumn.findtext("generation_parameters") or ""
            ).strip(),
            flags_id=flags.get("external") if flags is not None else None,
        )

    for submatrix in data.findall("submatrix"):
        sub_id = submatrix.get("id")
        if sub_id is None:
            continue
        header.submatrices[sub_id] = int(submatrix.findtext("number_of_rows") or "0")

    for group in data.findall("tdm_channelgroup"):
        header.groups.append(
            Group(
                name=(group.findtext("name") or "").strip(),
                channel_ids=_ids(group.findtext("channels")),
                submatrix_ids=_ids(group.findtext("submatrices")),
            )
        )

    return header
