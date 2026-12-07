"""Decode one channel's samples.

The reader applies the header's ``sequence_representation`` so a channel stored
as generated (``implicit_linear``) or rescaled (``raw_linear``) numbers yields
its physical values, and it marks flagged samples (``flags`` == 0) invalid.

Structural inconsistencies that would otherwise yield silently wrong values
raise: ``number_of_rows`` against the block ``length``, and the channel
``datatype`` against the block ``valueType``. The one configurable behaviour is
:class:`FlagsPolicy`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from .data import read_block
from .errors import (
    UnsupportedRepresentationError,
    UnsupportedValueTypeError,
)
from .header import (
    DATATYPE_VALUE_TYPES,
    NOT_IMPLEMENTED_VALUE_TYPES,
    READ_AS_IS_REPRESENTATIONS,
)

if TYPE_CHECKING:
    from .header import Block, Channel, LocalColumn, TdmHeader

logger = logging.getLogger(__name__)

# A block of this length holds an implicit channel's two parameters instead of
# a value series.
_PARAMETER_BLOCK_LENGTH = 2

# What a policy does with a condition: say nothing, log one record, or abort.
Action = Literal["raise", "warn", "ignore"]

# What a policy does with a channel that has a name but no value column.
MissingDataAction = Literal["drop", "warn", "ignore", "raise"]

# The reading of a raw_linear channel's ``generation_parameters``. ``offset_factor``
# is "first value offset, second factor" (every implementation, and what our data
# needs); ``factor_offset`` swaps them.
RawLinearOrder = Literal["offset_factor", "factor_offset"]


# WARNING: ``"ignore"`` on ``size_mismatch``/``unsupported`` hides a real data
# problem: a flags block that does not line up with the samples, or flags on a
# generated series whose samples are never stored. ``"warn"`` (the default)
# keeps it visible in the logs without failing the read.
@dataclass(frozen=True)
class FlagsPolicy:
    """How the reader applies a channel's ``flags`` validity mask.

    An invalid sample (``flags`` == 0) always becomes ``NaN``. A real 0 would be
    indistinguishable from a measured 0 in a mean, a filter or a min/max
    envelope, and would silently corrupt the result.

    Attributes:
        size_mismatch: What to do when the flags block has a different number of
            values than the channel has samples.
        unsupported: What to do when a generated (``implicit_linear``) channel
            carries flags: its samples are never stored, so the mask cannot be
            aligned and is skipped.
    """

    size_mismatch: Action = "warn"
    unsupported: Action = "warn"


DEFAULT_FLAGS = FlagsPolicy()


@dataclass(frozen=True)
class MissingDataPolicy:
    """How to treat a channel that has a name but no value column.

    Some headers list channels that carry no data at all: a name, a datatype and
    nothing else. ``drop`` (the default) keeps them out of the label lists, so a
    listed label can always be read. The other actions list them and answer an
    empty array on read, so a caller can still see that they exist.

    Attributes:
        action: ``drop`` (not listed), ``warn`` (listed, empty, logged),
            ``ignore`` (listed, empty, silent) or ``raise`` (listed, raises).
    """

    action: MissingDataAction = "drop"


DEFAULT_MISSING_DATA = MissingDataPolicy()


def read_channel(
    header: TdmHeader,
    channel_id: str,
    *,
    flags: FlagsPolicy = DEFAULT_FLAGS,
    raw_order: RawLinearOrder = "offset_factor",
) -> np.ndarray:
    """Read and decode one channel's samples.

    Args:
        header: The parsed header.
        channel_id: The ``tdm_channel`` id.
        flags: How to apply a ``flags`` validity mask.
        raw_order: How to read ``raw_linear`` ``generation_parameters``.

    Returns:
        The channel's physical values.

    Raises:
        KeyError: If the channel or its value column/block is missing.
        FileNotFoundError: If the backing data file is missing.
        UnsupportedRepresentationError: If the representation is unknown / not supported.
        ValueError: On a structural inconsistency (rows vs length, datatype).
    """
    channel = header.channels.get(channel_id)
    if channel is None:
        raise KeyError(f"unknown channel: {channel_id!r}")
    localcolumn = header.localcolumn_for_channel(channel_id)
    if localcolumn is None:
        raise KeyError(f"no value column for channel: {channel_id!r}")
    if channel.waveform:
        raise UnsupportedValueTypeError(
            f"waveform channel {channel.name!r} is not supported yet"
        )

    representation = localcolumn.sequence_representation
    if representation in READ_AS_IS_REPRESENTATIONS:
        values = _explicit(header, channel, localcolumn)
    elif representation == "implicit_linear":
        values = _implicit_linear(header, channel, localcolumn)
    elif representation == "raw_linear":
        values = _raw_linear(header, channel, localcolumn, raw_order)
    else:
        raise UnsupportedRepresentationError(
            f"{channel.name!r} uses sequence_representation {representation!r}, "
            "which the reader does not apply"
        )

    return _apply_flags(header, channel, localcolumn, values, representation, flags)


def _explicit(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn
) -> np.ndarray:
    """Read a channel whose stored numbers are the values."""
    block = _required_block(header, channel, localcolumn)
    _check_decodable(block)
    _check_datatype(channel, block)
    _check_rows(header, channel, localcolumn, block)
    return read_block(header, block)


def _implicit_linear(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn
) -> np.ndarray:
    """Generate a linear series ``offset + i * factor``.

    The parameters come from ``generation_parameters`` on the value column, or,
    when that is absent, from a two-value parameter block (both forms occur in
    real exports).
    """
    _require_double(channel, "implicit_linear")
    rows = _required_rows(header, channel, localcolumn)
    offset, factor = _generation_parameters(header, channel, localcolumn)
    return offset + np.arange(rows, dtype=np.float64) * factor


def _raw_linear(
    header: TdmHeader,
    channel: Channel,
    localcolumn: LocalColumn,
    raw_order: RawLinearOrder,
) -> np.ndarray:
    """Rescale stored numbers: ``value = binary * factor + offset``."""
    _require_double(channel, "raw_linear")
    block = _required_block(header, channel, localcolumn)
    _check_decodable(block)
    _check_rows(header, channel, localcolumn, block)
    first, second = _generation_parameters(header, channel, localcolumn)
    offset, factor = (
        (first, second) if raw_order == "offset_factor" else (second, first)
    )
    stored = read_block(header, block)
    return stored.astype(np.float64) * factor + offset


def _required_block(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn
) -> Block:
    block = header.block_for_localcolumn(localcolumn)
    if block is None:
        raise KeyError(f"no storage block for channel: {channel.id!r}")
    return block


def _required_rows(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn
) -> int:
    rows = header.rows_for_localcolumn(localcolumn)
    if rows is None:
        raise KeyError(f"no submatrix row count for channel: {channel.id!r}")
    return rows


def _check_decodable(block: Block) -> None:
    """The bulk value type must be one the reader decodes."""
    if block.value_type in NOT_IMPLEMENTED_VALUE_TYPES:
        raise UnsupportedValueTypeError(
            f"value type {block.value_type!r} is not supported yet"
        )


def _check_datatype(channel: Channel, block: Block) -> None:
    """The channel datatype must correspond to the block value type."""
    expected = DATATYPE_VALUE_TYPES.get(channel.datatype)
    if expected is not None and block.value_type not in expected:
        raise ValueError(
            f"channel {channel.name!r}: datatype {channel.datatype!r} does not "
            f"match block value type {block.value_type!r}"
        )


def _check_rows(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn, block: Block
) -> None:
    """A value block's length must equal the submatrix row count."""
    rows = header.rows_for_localcolumn(localcolumn)
    if rows is not None and rows != block.length:
        raise ValueError(
            f"channel {channel.name!r}: submatrix {localcolumn.submatrix_id!r} "
            f"number_of_rows ({rows}) does not match block length ({block.length})"
        )


def _require_double(channel: Channel, representation: str) -> None:
    """Implicit/raw channels are ``DT_DOUBLE`` regardless of the raw block."""
    if channel.datatype and channel.datatype != "DT_DOUBLE":
        raise ValueError(
            f"channel {channel.name!r} is {representation} but its datatype is "
            f"{channel.datatype!r}, not 'DT_DOUBLE'"
        )


def _generation_parameters(
    header: TdmHeader, channel: Channel, localcolumn: LocalColumn
) -> tuple[float, float]:
    """The ``(first, second)`` pair of an implicit/raw channel."""
    if localcolumn.generation_parameters:
        parts = localcolumn.generation_parameters.split()
        if len(parts) == _PARAMETER_BLOCK_LENGTH:
            return float(parts[0]), float(parts[1])
        raise ValueError(
            f"channel {channel.name!r}: expected two generation parameters, "
            f"got {localcolumn.generation_parameters!r}"
        )
    block = header.block_for_localcolumn(localcolumn)
    if block is not None and block.length == _PARAMETER_BLOCK_LENGTH:
        stored = read_block(header, block)
        return float(stored[0]), float(stored[1])
    raise ValueError(
        f"channel {channel.name!r}: no generation parameters and no two-value "
        "parameter block"
    )


def _apply_flags(
    header: TdmHeader,
    channel: Channel,
    localcolumn: LocalColumn,
    values: np.ndarray,
    representation: str,
    policy: FlagsPolicy,
) -> np.ndarray:
    """Set invalid samples (``flags`` == 0) per ``policy``."""
    if localcolumn.flags_id is None:
        return values
    if (
        representation not in READ_AS_IS_REPRESENTATIONS
        and representation != "raw_linear"
    ):
        _handle(
            policy.unsupported,
            f"channel {channel.name!r}: flags on a {representation} channel are "
            "not applied",
            channel=channel.name,
            representation=representation,
        )
        return values
    block = header.blocks.get(localcolumn.flags_id)
    if block is None:
        _handle(
            policy.size_mismatch,
            f"channel {channel.name!r}: flags block {localcolumn.flags_id!r} is "
            "not defined",
            channel=channel.name,
        )
        return values
    flags = read_block(header, block)
    if flags.size != values.size:
        _handle(
            policy.size_mismatch,
            f"channel {channel.name!r}: flags block has {flags.size} values for "
            f"{values.size} samples",
            channel=channel.name,
            flags=flags.size,
            samples=values.size,
        )
        return values
    return _mask(values, flags)


def _mask(values: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Return a copy of ``values`` with invalid samples set to ``NaN``.

    Upcasts to float64 when needed, so an integer channel never returns an
    integer that cannot be told from a measured value.
    """
    invalid = flags == 0
    if np.issubdtype(values.dtype, np.floating):
        masked = values.copy()
    else:
        masked = values.astype(np.float64)
    masked[invalid] = np.nan
    return masked


def _handle(action: Action, message: str, **fields: object) -> None:
    """Apply a policy action: log at WARNING, raise, or stay silent."""
    if action == "warn":
        logger.warning(message, extra=fields)
    elif action == "raise":
        raise ValueError(message)
