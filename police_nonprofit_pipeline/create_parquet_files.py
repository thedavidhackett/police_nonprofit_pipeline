import gc
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
import typer

from police_nonprofit_pipeline.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

_READERS = {
    ".csv": lambda p, kw: pd.read_csv(p, **kw),
    ".txt": lambda p, kw: pd.read_csv(p, **kw),
    ".dta": lambda p, kw: pd.read_stata(p, **kw),
}

_CHUNKED_READERS = {
    ".csv": lambda p, kw, n: pd.read_csv(p, chunksize=n, **kw),
    ".txt": lambda p, kw, n: pd.read_csv(p, chunksize=n, **kw),
    ".dta": lambda p, kw, n: pd.read_stata(p, chunksize=n, **kw),
}


def _fix_mixed_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce object/str columns to nullable string, preserving nulls."""
    for col in df.select_dtypes(include=["object", "str"]).columns:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    return df


def _stable_schema(schema: pa.Schema) -> pa.Schema:
    """Replace null-typed fields with string so the schema is stable across chunks."""
    return pa.schema(
        [f.with_type(pa.string()) if pa.types.is_null(f.type) else f for f in schema]
    )


def _write_chunks(make_chunks_fn, output_path: Path) -> int:
    """Write chunks to a single Parquet file, restarting with pandas dtype overrides
    on type conflicts.

    *make_chunks_fn* is called as ``make_chunks_fn(dtype_overrides)`` where
    ``dtype_overrides`` is a ``{col: str}`` dict that should be merged into the
    pandas ``dtype`` kwarg so that conflicting columns are read as strings from
    the very start — not fixed after the fact.
    """
    dtype_overrides: dict[str, type] = {}

    while True:
        writer = None
        schema = None
        total_rows = 0
        new_conflicts: set[str] = set()

        try:
            for chunk in make_chunks_fn(dtype_overrides):
                chunk = _fix_mixed_types(chunk)
                table = pa.Table.from_pandas(chunk, preserve_index=False)

                if writer is None:
                    schema = _stable_schema(table.schema)
                    writer = pq.ParquetWriter(output_path, schema)

                try:
                    writer.write_table(table.cast(schema, safe=False))
                    total_rows += len(chunk)
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                    for field in schema:
                        try:
                            table.column(field.name).cast(field.type, safe=False)
                        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                            new_conflicts.add(field.name)
                    break
        finally:
            if writer:
                writer.close()

        if not new_conflicts:
            break

        logger.debug(f"Schema conflict on column(s) {new_conflicts}, retrying with string dtype")
        dtype_overrides.update({col: str for col in new_conflicts})

    return total_rows


def to_parquet(
    input_path: Path | str,
    output_path: Path | str | None = None,
    sep: str | None = None,
    encoding: str | None = None,
    on_bad_lines: str = "error",
    chunksize: int | None = None,
    **read_kwargs,
) -> Path:
    """Convert a CSV, TXT, or DTA file to Parquet.

    Args:
        input_path: Path to the source file.
        output_path: Destination path. Defaults to the same location as
            *input_path* with a ``.parquet`` extension.
        sep: Column delimiter passed to ``pd.read_csv`` for ``.txt`` files only.
        encoding: File encoding forwarded to the pandas reader (e.g. ``'latin-1'``,
            ``'cp1252'``). Applies to CSV and TXT files.
        on_bad_lines: How to handle lines with too many fields (``'error'``,
            ``'warn'``, or ``'skip'``). Applies to CSV and TXT files.
        chunksize: Number of rows to read at a time. When set, the file is streamed
            through memory rather than loaded all at once.
        **read_kwargs: Extra keyword arguments forwarded to the underlying
            pandas reader (e.g. ``convert_categoricals``).

    Returns:
        Path to the written Parquet file.
    """
    input_path = Path(input_path)
    suffix = input_path.suffix.lower()

    if suffix not in _READERS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Expected one of: {list(_READERS)}"
        )

    if output_path is None:
        output_path = input_path.with_suffix(".parquet")
    output_path = Path(output_path)

    if suffix == ".txt" and sep is not None:
        read_kwargs["sep"] = sep
    if encoding is not None and suffix in (".csv", ".txt"):
        read_kwargs["encoding"] = encoding
    if suffix in (".csv", ".txt"):
        read_kwargs["on_bad_lines"] = on_bad_lines

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Reading {input_path} ...")

    if chunksize is not None and suffix in _CHUNKED_READERS:
        def make_chunks_fn(dtype_overrides):
            kw = dict(read_kwargs)
            if dtype_overrides:
                kw["dtype"] = {**kw.get("dtype", {}), **dtype_overrides}
            return _CHUNKED_READERS[suffix](input_path, kw, chunksize)
        total_rows = _write_chunks(make_chunks_fn, output_path)
        logger.success(f"Saved {output_path} ({total_rows:,} rows)")
    else:
        df = _READERS[suffix](input_path, read_kwargs)
        df = _fix_mixed_types(df)
        logger.info(f"Writing {output_path} ({len(df):,} rows, {len(df.columns)} columns) ...")
        df.to_parquet(output_path, index=False)
        logger.success(f"Saved {output_path}")

    return output_path


def convert_folder(
    source: Path | str,
    dest: Path | str,
    sep: str | None = None,
    encoding: str | None = None,
    on_bad_lines: str = "error",
    chunksize: int | None = None,
) -> list[Path]:
    """Recursively convert all CSV, TXT, and DTA files in *source* to Parquet,
    mirroring the folder structure under *dest*.

    Args:
        source: Root folder to search.
        dest: Root folder to write Parquet files into.
        sep: Column delimiter used when reading ``.txt`` files.
        encoding: File encoding for CSV and TXT files (e.g. ``'latin-1'``, ``'cp1252'``).
        on_bad_lines: How to handle lines with too many fields (``'error'``,
            ``'warn'``, or ``'skip'``). Applies to CSV and TXT files.
        chunksize: Rows per chunk for memory-efficient streaming. Recommended for
            large folders.

    Returns:
        List of Parquet files written.
    """
    source = Path(source).resolve()
    dest = Path(dest).resolve()

    candidates = [
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in _READERS
    ]

    if not candidates:
        logger.warning(f"No convertible files found in {source}")
        return []

    logger.info(f"Found {len(candidates)} file(s) to convert in {source}")

    written = []
    for src_file in candidates:
        rel = src_file.relative_to(source)
        out_file = (dest / rel).with_suffix(".parquet")
        try:
            to_parquet(
                src_file, out_file,
                sep=sep, encoding=encoding,
                on_bad_lines=on_bad_lines, chunksize=chunksize,
            )
            written.append(out_file)
        except Exception as e:
            logger.error(f"Failed to convert {src_file}: {e}")
        finally:
            gc.collect()

    logger.success(f"Converted {len(written)}/{len(candidates)} file(s) → {dest}")
    return written


@app.command()
def main(
    source: Path = typer.Argument(..., help="Folder to convert files from."),
    dest: Path = typer.Argument(..., help="Folder to write Parquet files into."),
    sep: str = typer.Option(None, help="Column delimiter for .txt files (e.g. '\\t', '|')."),
    encoding: str = typer.Option(None, help="File encoding for CSV/TXT files (e.g. 'latin-1', 'cp1252')."),
    on_bad_lines: str = typer.Option("error", help="How to handle rows with too many fields: 'error', 'warn', or 'skip'."),
    chunksize: int = typer.Option(None, help="Rows per chunk for memory-efficient streaming (e.g. 100000)."),
):
    convert_folder(source, dest, sep=sep, encoding=encoding, on_bad_lines=on_bad_lines, chunksize=chunksize)


if __name__ == "__main__":
    app()
