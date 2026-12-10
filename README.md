# tdm

*tdm* is a reader for National Instrument's TDM/TDX measurement format.
It uses NumPy and memory maps files for efficient access.
*tdm* is supported on Windows, macOS and Linux.

---

Currently unsupported features:

- [ ] waveform channels (e.g., LabVIEW attributes `wf_*`)
- [ ] `eTimeUsi` (16-byte datetime value `DT_DATE`)
- [ ] `eStringUsi` (variable-length text `DT_STRING`)
- [ ] custom and third-party representations[^1] (!)

[^1]: NI's spec for the TDM format (and DIAdem) names exactly three
representations: `explicit`, `implicit_linear`, `raw_linear`. However, other
exporters may use custom representations, for example `implicit_constant`
(observed in the wild). Those are not automatically supported and raise
[`UnsupportedRepresentationError`](https://github.com/KSG-RD/tdm/blob/58f0c9411d4244b2bedca3232269fe0dfeb24f77/tdm/errors.py#L10).

If one of these is encountered, the library will raise one of the exceptions
in [`errors.py`](https://github.com/KSG-RD/tdm/blob/855f3bca2115961a42fd9d83eb2d63b60a4e3f63/tdm/errors.py)
to notify the caller.

(Although implementation of these should be straightforward and was simply not
persued due to missing usage. Open an issue if you want one of these supported.)

## Install

*tdm* is not published on PyPI. You can install a wheel attached to any release,
or install directly from git, for example with `uv`:

```shell
uv add "tdm @ git+https://github.com/KSG-RD/tdm.git@v0.1.0"
```

> [!WARNING]
> Unless the package becomes stable at semver version >= v1.0, expect breaking
> changes below < v1.0 and a higher frequency of bugs. Breaking changes will be
> communicated through release notes.
>
> It's highly recommended to pin an exact version below < v1.0 instead of using
> floating tags ("latest").

## Usage

The API surface is fairly minimal. `tdm` exposes `.open(…)`, which reads the XML
header of a `.tdm` file and automatically opens linked data files (`.tdx`). It
returns a `TdmFile` class instance that provides access to data and metadata:

```python
import tdm

f = tdm.open("run.tdm")

# --- various metadata ---
f.groups()                  # group names, in header order
f.labels_in(f.groups()[0])  # channel names in one group
f.unit("Drehmoment")        # the header's unit string, verbatim

# --- actual data ---
f.read(f.groups()[0], "Drehmoment")  # numpy array



# structured summary, for debugging
f.describe()  
```

The library knows the format, not an application's conventions. The caller is
responsible for interpreting naming schemes, unit normalisation, etc.

## License

MIT. See [LICENSE](./LICENSE) for details.
