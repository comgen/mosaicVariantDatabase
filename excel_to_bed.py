#!/usr/bin/env python3
#script to create a bed formatted regions file to be used to filter out regions with known pathogenic variants. 
# The script takes an excel file as input and outputs a bed file with the required format. 
# The script also allows for some flexibility in the input format, such as specifying the sheet name, 
# skipping initial rows, and handling missing values.
#-> should have a number of sanity checks and summary stats with python (region total, genes etc.)
"""
excel_to_bed.py

Excel columns (defaults):
  Chr, Start, End, Name, Score, Strand

Input Start/End are 1-based inclusive.
Output BED is 0-based, half-open:
  bed_start = Start - 1
  bed_end   = End

Writes: chrom, start, end, [name], [score], [strand], [extra...]
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import pandas as pd

from functions_sanity_bed import run_bed_sanity_checks


def normalize_chrom(x: str, add_chr_prefix: bool) -> str:
    s = str(x).strip()
    if add_chr_prefix and not s.lower().startswith("chr"):
        s = "chr" + s
    return s


def chrom_sort_key(chrom: str) -> tuple[int, int, str]:
    s = str(chrom).strip()
    lower = s.lower()
    if lower.startswith("chr"):
        lower = lower[3:]

    special_map = {"x": 23, "y": 24, "m": 25, "mt": 25}
    if lower in special_map:
        return (0, special_map[lower], "")

    if lower.isdigit():
        return (0, int(lower), "")

    return (1, 0, lower)


def is_sorted_by_chrom_start(chrom_series: pd.Series, start_series: pd.Series) -> tuple[bool, Optional[int]]:
    chrom_keys = chrom_series.map(chrom_sort_key)
    prev_key: Optional[tuple[int, int, str, int]] = None
    for idx, (ckey, start_val) in enumerate(zip(chrom_keys, start_series.astype(int))):
        current_key = (ckey[0], ckey[1], ckey[2], int(start_val))
        if prev_key is not None and current_key < prev_key:
            return False, idx
        prev_key = current_key
    return True, None


def ensure_header_row(
    excel_path: str,
    sheet: str | int,
    skiprows: int,
    required_headers: Sequence[str],
) -> None:
    header_df = pd.read_excel(
        excel_path,
        sheet_name=sheet,
        skiprows=skiprows,
        nrows=1,
        header=None,
    )
    if header_df.empty:
        raise ValueError("Excel sheet appears empty after applying skiprows; expected header row.")

    header_values = [str(v).strip() for v in header_df.iloc[0].tolist() if pd.notna(v)]
    header_set = set(header_values)
    missing = [col for col in required_headers if col not in header_set]
    if missing:
        raise ValueError(
            "Excel first row after skiprows does not contain expected headers: "
            f"{missing}. Ensure the first row holds column names."
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--excel", required=True, help="Path to Excel workbook (.xlsx, .xls)")
    ap.add_argument("--sheet", required=True, help="Sheet name or 0-based sheet index (e.g., 0)")
    ap.add_argument("--skiprows", type=int, default=0, help="Number of initial rows to skip")
    ap.add_argument("--out", required=True, help="Output BED path")

    # Defaults match your actual headers
    ap.add_argument("--chrom-col", default="Chr")
    ap.add_argument("--start-col", default="Start")
    ap.add_argument("--end-col", default="End")
    ap.add_argument("--name-col", default="Name")
    ap.add_argument("--score-col", default="Score")
    ap.add_argument("--strand-col", default="Strand")

    # Let user skip standard optional fields
    ap.add_argument("--no-name", action="store_true", help="Do not output BED name (col 4)")
    ap.add_argument("--no-score", action="store_true", help="Do not output BED score (col 5)")
    ap.add_argument("--no-strand", action="store_true", help="Do not output BED strand (col 6)")

    # Add any extra columns after the standard BED columns
    ap.add_argument("--extra-cols", nargs="*", default=[], help="Extra Excel columns to append")

    ap.add_argument("--add-chr", action="store_true", help="Prefix chromosome values with 'chr' if missing")

    ap.add_argument(
        "--missing-policy",
        choices=["error", "drop", "fill_optional"],
        default="error",
        help=(
            "How to handle missing values. "
            "'error' = fail on missing; "
            "'drop' = drop rows missing Chr/Start/End; "
            "'fill_optional' = fill missing Name/Score/Strand with defaults."
        ),
    )
    ap.add_argument("--fill-name", default=".", help="Name fill value if fill_optional (default: .)")
    ap.add_argument("--fill-score", default="0", help="Score fill value if fill_optional (default: 0)")
    ap.add_argument("--fill-strand", default=".", help="Strand fill value if fill_optional (default: .)")
    args = ap.parse_args()

    # Sheet can be integer index or string name
    try:
        sheet: str | int = int(args.sheet)
    except ValueError:
        sheet = args.sheet

    input_df = pd.read_excel(args.excel, sheet_name=sheet, skiprows=args.skiprows)
    df = input_df.copy()

    # Required columns
    core = [args.chrom_col, args.start_col, args.end_col]
    ensure_header_row(args.excel, sheet, args.skiprows, core)
    for c in core:
        if c not in df.columns:
            raise KeyError(f"Missing required column '{c}'. Found columns: {list(df.columns)}")

    # Optional columns (if enabled)
    optional = []
    if not args.no_name:
        optional.append(args.name_col)
    if not args.no_score:
        optional.append(args.score_col)
    if not args.no_strand:
        optional.append(args.strand_col)

    # Extra columns
    for c in args.extra_cols:
        if c not in df.columns:
            raise KeyError(f"Extra column '{c}' not found. Found columns: {list(df.columns)}")

    keep_cols = core + optional + list(args.extra_cols)
    df = df[keep_cols].copy()

    # Default End to Start when missing so the BED interval collapses to a single base
    missing_end_mask = df[args.end_col].isna()
    if missing_end_mask.any():
        df.loc[missing_end_mask, args.end_col] = df.loc[missing_end_mask, args.start_col]

    # Missing policy
    if args.missing_policy == "drop":
        df = df.dropna(subset=core)
    else:
        if df[core].isna().any().any():
            raise ValueError("Found missing Chr/Start/End. Use --missing-policy drop to drop such rows.")

    # Coerce start/end to ints and validate 1-based inclusive
    df[args.start_col] = pd.to_numeric(df[args.start_col], errors="raise").astype(int)
    df[args.end_col] = pd.to_numeric(df[args.end_col], errors="raise").astype(int)

    if (df[args.start_col] < 1).any() or (df[args.end_col] < 1).any():
        bad = df[(df[args.start_col] < 1) | (df[args.end_col] < 1)].head(5)
        raise ValueError(f"Start/End must be 1-based (>=1). Examples of bad rows:\n{bad}")

    if (df[args.end_col] < df[args.start_col]).any():
        bad = df[df[args.end_col] < df[args.start_col]].head(5)
        raise ValueError(f"Found End < Start. Examples:\n{bad}")

    # Build BED output
    out = pd.DataFrame()
    out["chrom"] = df[args.chrom_col].map(lambda v: normalize_chrom(v, args.add_chr))
    out["start"] = df[args.start_col] - 1
    out["end"] = df[args.end_col]

    # Optional fields
    if not args.no_name:
        name_series = df[args.name_col].astype("string")
        if args.missing_policy == "fill_optional":
            name_series = name_series.fillna(args.fill_name)
        elif name_series.isna().any():
            raise ValueError(f"Missing values in '{args.name_col}'. Use --missing-policy fill_optional or --no-name.")
        out["name"] = name_series.astype(str)

    if not args.no_score:
        score_series = df[args.score_col]
        if args.missing_policy == "fill_optional":
            score_series = score_series.fillna(args.fill_score)
        elif score_series.isna().any():
            raise ValueError(f"Missing values in '{args.score_col}'. Use --missing-policy fill_optional or --no-score.")
        out["score"] = score_series

    if not args.no_strand:
        strand_series = df[args.strand_col].astype("string")
        if args.missing_policy == "fill_optional":
            strand_series = strand_series.fillna(args.fill_strand)
        elif strand_series.isna().any():
            raise ValueError(f"Missing values in '{args.strand_col}'. Use --missing-policy fill_optional or --no-strand.")
        # Normalize to +, -, . (anything else becomes .)
        out["strand"] = strand_series.astype(str).map(lambda s: s if s in {"+", "-", "."} else ".")

    # Extra columns appended at end
    for c in args.extra_cols:
        out[c] = df[c]

    out = out.sort_values(
        by=["chrom", "start", "end"],
        key=lambda col: col.map(chrom_sort_key) if col.name == "chrom" else col,
    ).reset_index(drop=True)

    total_bp = int((out["end"] - out["start"]).sum())
    sorted_ok, unsorted_idx = is_sorted_by_chrom_start(out["chrom"], out["start"])

    unique_gene_count: Optional[int] = None
    if "name" in out.columns:
        gene_roots = (
            out["name"]
            .astype(str)
            .str.split("_", n=1)
            .str[0]
            .str.strip()
        )
        gene_roots = gene_roots[(gene_roots != "") & (gene_roots != ".")]
        unique_gene_count = int(gene_roots.nunique())

    out.to_csv(args.out, sep="\t", header=False, index=False)
    print(f"Wrote {len(out)} BED records to: {args.out}")
    print(f"Columns written: {list(out.columns)}")
    print(f"Total bp covered (sum of interval lengths): {total_bp:,}")
    sort_msg = "YES" if sorted_ok else "NO"
    print(f"Sorted by chrom/start: {sort_msg}")
    if not sorted_ok and unsorted_idx is not None:
        print(f"  First out-of-order row (0-based index): {unsorted_idx}")
    if unique_gene_count is not None:
        print(
            "Unique genes (Name prefix before '_'): "
            f"{unique_gene_count}"
        )
    else:
        print("Unique genes: not computed (--no-name supplied)")

    aligned_input = input_df.loc[df.index].copy()
    sanity = run_bed_sanity_checks(
        out,
        name_col="name" if not args.no_name else None,
        score_col="score" if not args.no_score else None,
        strand_col="strand" if not args.no_strand else None,
        input_df=aligned_input,
        input_start_col=args.start_col,
        input_end_col=args.end_col,
        gene_delim="_",
    )
    if not sanity.ok:
        print("Sanity checks reported issues; see above for details.")


if __name__ == "__main__":
    main()
