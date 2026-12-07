"""Read samples from a TDM data file by block.

Channel-wise blocks (``block``) are contiguous. Block-wise blocks
(``block_bm``) interleave several channels with a fixed stride, so one channel
is a strided view of the file.
"""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .header import VALUE_TYPES

if TYPE_CHECKING:
    from .header import Block, TdmHeader


def sample_dtype(value_type: str, byte_order: str) -> np.dtype[np.generic]:
    """NumPy dtype for a TDM value type and byte order.

    Raises:
        ValueError: If the value type is unsupported.
    """
    endian = ">" if byte_order == "bigEndian" else "<"
    kind, _ = VALUE_TYPES.get(value_type, ("", 0))
    if not kind:
        raise ValueError(f"unsupported value type: {value_type}")
    return np.dtype(endian + kind)


def data_file(header: TdmHeader, file_index: int) -> Path:
    """Absolute path of the data file at ``file_index``, resolved from its url.

    Raises:
        FileNotFoundError: If the header links no file at that index.
    """
    if file_index >= len(header.files):
        raise FileNotFoundError(
            f"header links no data file at index {file_index} ({header.path})"
        )
    relative = Path(header.files[file_index].url)
    if relative.is_absolute():
        return relative
    return header.path.parent / relative


def read_block(header: TdmHeader, block: Block) -> np.ndarray:
    """Read one storage block from the data file that holds it.

    Raises:
        FileNotFoundError: If the data file is missing.
        ValueError: If the value type is unsupported.
    """
    path = data_file(header, block.file_index)
    byte_order = header.files[block.file_index].byte_order
    dtype = sample_dtype(block.value_type, byte_order)
    offset, stride = block.layout(dtype.itemsize)

    try:
        # A stride equal to the item size is contiguous; anything wider is
        # interleaved, one channel per row.
        if stride == dtype.itemsize:
            with path.open("rb") as file:
                file.seek(offset)
                values = np.fromfile(file, dtype=dtype, count=block.length)
        else:
            values = _read_strided(path, offset, stride, block.length, dtype)
    except FileNotFoundError as err:
        url = header.files[block.file_index].url
        raise FileNotFoundError(f"data file not found: {path} (url {url!r})") from err
    if values.size != block.length:
        raise ValueError(
            f"data file {path} is shorter than implied for block "
            f"({values.size} < {block.length} rows)"
        )
    return values


def _read_strided(
    path: Path, offset: int, stride: int, length: int, dtype: np.dtype[np.generic]
) -> np.ndarray:
    """Read one channel out of an interleaved block-wise file.

    Rows are separated by ``stride`` bytes and the channel starts at ``offset``,
    so the channel is a strided view. The file is memory-mapped: the alternative
    buffers the whole span from the first to the last sample (35x the channel for
    the bench layout), and the OS already pages in only what is touched.
    """
    if length == 0:
        return np.empty(0, dtype=dtype)
    span = offset + (length - 1) * stride + dtype.itemsize
    with path.open("rb") as file:
        # ``mmap`` refuses an empty file outright; report that as the short file
        # it is, so both read paths say the same thing.
        available = file.seek(0, 2)
        if available < span:
            raise ValueError(
                f"data file {path} is shorter than implied for block "
                f"({available} < {span} bytes)"
            )
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            view = np.ndarray(
                shape=(length,),
                dtype=dtype,
                buffer=mapped,
                offset=offset,
                strides=(stride,),
            )
            return view.copy()
