from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Dict, Any, List, Tuple
import re
import pandas as pd


@dataclass
class BedSanityResult:
    ok: bool
    errors: List[str]
    warnings: List[str]
    stats: Dict[str, Any]


_CHR_ORDER = {str(i): i for i in range(1, 23)} | {"X": 23, "Y": 24, "M": 25, "MT": 25}


def _strip_chr_prefix(chrom: str) -> str:
    s = str(chrom).strip()
    return s[3:] if s.lower().startswith("chr") else s


def _chrom_sort_key(chrom: str) -> Tuple[int, str]:
    """
    Natural-ish ordering: 1..22, X, Y, MT/M, then everything else.
    """
    raw = _strip_chr_prefix(chrom).upper()
    rank = _CHR_ORDER.get(raw, 10_000)
    return (rank, str(chrom))


def _coerce_int_series(s: pd.Series, colname: str, errors: List[str]) -> pd.Series:
    try:
        out = pd.to_numeric(s, errors="raise").astype("int64")
        return out
    except Exception as e:
        errors.append(f"Column '{colname}' could not be coerced to integer: {e}")
        return s


def run_bed_sanity_checks(
    bed_df: pd.DataFrame,
    *,
    chrom_col: str = "chrom",
    start_col: str = "start",
    end_col: str = "end",
    name_col: Optional[str] = "name",
    score_col: Optional[str] = "score",
    strand_col: Optional[str] = "strand",
    # Optional original input for round-trip validation
    input_df: Optional[pd.DataFrame] = None,
    input_start_col: str = "Start",
    input_end_col: str = "End",
    # Name parsing
    gene_delim: str = "_",
    # Validation knobs
    enforce_chr_prefix: Optional[bool] = None,  # True -> require chr*, False -> require no chr*, None -> just warn on mixed
    chrom_whitelist: Optional[Sequence[str]] = None,  # e.g. ["1",...,"22","X","Y","MT"] (with or w/o chr)
    warn_score_outside_0_1000: bool = True,
    strict: bool = False,
    report_top_n: int = 10,
) -> BedSanityResult:
    """
    Runs a set of sanity checks and prints a compact report.
    Returns BedSanityResult; if strict=True, raises ValueError on any error/warning.

    Expects BED 0-based, half-open: start >= 0, end > start.
    If input_df is provided with 1-based inclusive Start/End, validates:
        (end - start + 1) == (input_end - input_start + 1)
        and round-trip: start+1 == input_start, end == input_end
      (assumes output bed_df rows correspond 1:1 to input_df rows in the same order).
    """
    errors: List[str] = []
    warnings: List[str] = []
    stats: Dict[str, Any] = {}

    # --- basic column presence ---
    for c in [chrom_col, start_col, end_col]:
        if c not in bed_df.columns:
            errors.append(f"Missing required BED column '{c}'. Present: {list(bed_df.columns)}")
    if errors:
        if strict:
            raise ValueError("\n".join(errors))
        return BedSanityResult(ok=False, errors=errors, warnings=warnings, stats=stats)

    df = bed_df.copy()

    # --- type checks ---
    df[start_col] = _coerce_int_series(df[start_col], start_col, errors)
    df[end_col] = _coerce_int_series(df[end_col], end_col, errors)

    # --- missing checks ---
    core = [chrom_col, start_col, end_col]
    if df[core].isna().any().any():
        n_missing = int(df[core].isna().any(axis=1).sum())
        errors.append(f"Found {n_missing} rows with missing chrom/start/end.")
        # keep going to surface more issues, unless strict at end

    # --- coordinate integrity ---
    if (df[start_col] < 0).any():
        n = int((df[start_col] < 0).sum())
        errors.append(f"Found {n} rows with negative start coordinates.")
    if (df[end_col] <= df[start_col]).any():
        n = int((df[end_col] <= df[start_col]).sum())
        errors.append(f"Found {n} rows with non-positive interval length (end <= start).")

    df["__len__"] = df[end_col] - df[start_col]
    stats["n_records"] = int(len(df))
    stats["bp_total"] = int(df["__len__"].sum()) if len(df) else 0
    stats["len_min"] = int(df["__len__"].min()) if len(df) else None
    stats["len_median"] = float(df["__len__"].median()) if len(df) else None
    stats["len_max"] = int(df["__len__"].max()) if len(df) else None

    # Red-flag length heuristics
    if len(df):
        if stats["len_max"] is not None and stats["len_max"] > 1_000_000:
            warnings.append(f"Very large max interval length: {stats['len_max']} bp (check units/coordinates).")
        frac_1bp = float((df["__len__"] == 1).mean())
        stats["frac_1bp"] = frac_1bp
        # Only warn if overwhelming majority are 1bp (common sign you accidentally used SNP logic)
        if frac_1bp > 0.90:
            warnings.append(f"{frac_1bp:.1%} of intervals are 1 bp. If you expected multi-bp intervals, verify conversion.")

    # --- chromosome normalization checks ---
    chroms = df[chrom_col].astype(str).str.strip()
    has_chr = chroms.str.lower().str.startswith("chr")
    stats["chr_prefix_frac"] = float(has_chr.mean()) if len(df) else 0.0

    if enforce_chr_prefix is True and (~has_chr).any():
        n = int((~has_chr).sum())
        errors.append(f"Expected all chromosomes to have 'chr' prefix, but {n} rows do not.")
    elif enforce_chr_prefix is False and has_chr.any():
        n = int(has_chr.sum())
        errors.append(f"Expected no chromosomes to have 'chr' prefix, but {n} rows do.")
    else:
        if has_chr.any() and (~has_chr).any():
            warnings.append("Mixed chromosome naming: some rows have 'chr' prefix and others do not.")

    # whitelist
    if chrom_whitelist is not None:
        # Normalize both sets by stripping chr and uppercasing
        allowed = {_strip_chr_prefix(x).upper() for x in chrom_whitelist}
        raw = chroms.map(_strip_chr_prefix).str.upper()
        bad_mask = ~raw.isin(allowed)
        if bad_mask.any():
            bad_vals = raw[bad_mask].value_counts().head(report_top_n)
            warnings.append(
                "Found chromosomes/contigs outside whitelist (top): "
                + ", ".join([f"{k}({v})" for k, v in bad_vals.items()])
            )

    # per-chrom counts
    stats["per_chrom_counts_top"] = (
        chroms.value_counts().head(report_top_n).to_dict()
    )

    # --- score & strand checks ---
    if score_col and score_col in df.columns:
        # numeric coercion (but don't force int)
        score = pd.to_numeric(df[score_col], errors="coerce")
        n_bad = int(score.isna().sum() - df[score_col].isna().sum())
        n_missing = int(df[score_col].isna().sum())
        if n_bad > 0:
            warnings.append(f"{n_bad} score values could not be parsed as numeric (coerced to NaN).")
        if n_missing > 0:
            warnings.append(f"{n_missing} score values are missing.")
        if warn_score_outside_0_1000:
            outside = score.dropna().loc[(score < 0) | (score > 1000)]
            if len(outside) > 0:
                warnings.append(f"{len(outside)} score values fall outside BED convention 0–1000 (may still be OK for your tools).")
        stats["score_min"] = float(score.min()) if score.notna().any() else None
        stats["score_max"] = float(score.max()) if score.notna().any() else None
    elif score_col:
        warnings.append(f"Score column '{score_col}' not found in BED output; skipping score checks.")

    if strand_col and strand_col in df.columns:
        strand = df[strand_col].astype(str).str.strip()
        valid = strand.isin(["+", "-", "."])
        n_invalid = int((~valid).sum())
        if n_invalid > 0:
            warnings.append(f"{n_invalid} strand values are not one of '+', '-', '.' (often indicates bad parsing).")
        stats["strand_counts"] = strand.value_counts().head(report_top_n).to_dict()
    elif strand_col:
        warnings.append(f"Strand column '{strand_col}' not found in BED output; skipping strand checks.")

    # --- duplicates ---
    dedup_cols = [chrom_col, start_col, end_col] + ([name_col] if name_col and name_col in df.columns else [])
    dup_mask = df.duplicated(subset=dedup_cols, keep=False)
    n_dup = int(dup_mask.sum())
    stats["n_exact_dups"] = n_dup
    if n_dup > 0:
        warnings.append(f"Found {n_dup} rows that are duplicates on {dedup_cols}.")

    # Same locus multiple names
    if name_col and name_col in df.columns:
        loci = df.groupby([chrom_col, start_col, end_col])[name_col].nunique(dropna=False)
        multi = loci[loci > 1]
        stats["n_loci_multi_name"] = int(len(multi))
        if len(multi) > 0:
            warnings.append(f"{len(multi)} loci (chrom/start/end) have multiple distinct names.")

    # --- overlap / containment checks (within chromosome) ---
    # Efficient overlap count using sorted intervals per chrom
    df_sorted = df.sort_values(by=[chrom_col, start_col, end_col], key=lambda s: s.map(_chrom_sort_key) if s.name == chrom_col else s)
    prev_end = df_sorted.groupby(chrom_col)[end_col].shift(1)
    prev_start = df_sorted.groupby(chrom_col)[start_col].shift(1)
    # overlap when current start < prev_end
    overlap_mask = df_sorted[start_col] < prev_end
    n_overlaps = int(overlap_mask.fillna(False).sum())
    stats["n_overlaps_adjacent_sorted"] = n_overlaps
    if n_overlaps > 0:
        warnings.append(f"{n_overlaps} intervals overlap the immediately previous interval on the same chromosome (after sorting).")

    # containment: current end <= prev_end AND current start >= prev_start (strict containment or equal)
    contain_mask = (df_sorted[end_col] <= prev_end) & (df_sorted[start_col] >= prev_start)
    n_contained = int(contain_mask.fillna(False).sum())
    stats["n_contained_adjacent_sorted"] = n_contained
    if n_contained > 0:
        warnings.append(f"{n_contained} intervals are contained within the previous interval on the same chromosome (after sorting).")

    # --- sortedness check ---
    # Detect if original bed_df is already sorted in natural chrom/start order
    idx_sorted = df_sorted.index.to_numpy()
    idx_orig = df.index.to_numpy()
    stats["is_sorted_natural"] = bool((idx_sorted == idx_orig).all()) if len(df) else True
    if not stats["is_sorted_natural"]:
        warnings.append("BED is not sorted by natural chrom order + start. (Many tools require sorted BED.)")

    # --- name/gene parsing checks ---
    if name_col and name_col in df.columns:
        names = df[name_col].astype(str)
        has_delim = names.str.contains(re.escape(gene_delim), regex=True)
        stats["name_missing_delim_frac"] = float((~has_delim).mean()) if len(df) else 0.0
        if (~has_delim).any():
            warnings.append(f"{int((~has_delim).sum())} name values lack delimiter '{gene_delim}' (gene prefix extraction may be incomplete).")

        genes = names.str.split(gene_delim, n=1, expand=False).str[0].str.strip()
        stats["n_unique_genes"] = int(genes.nunique(dropna=True))
        # empty gene prefixes
        n_empty = int((genes == "").sum())
        if n_empty > 0:
            warnings.append(f"{n_empty} extracted gene prefixes are empty after split on '{gene_delim}'.")
        stats["top_genes"] = genes.value_counts().head(report_top_n).to_dict()

    # --- round-trip consistency against input (optional) ---
    if input_df is not None:
        if len(input_df) != len(df):
            warnings.append(
                f"Input/output row counts differ (input={len(input_df)}, bed={len(df)}). "
                "Round-trip checks assume 1:1 row correspondence in the same order."
            )
        else:
            inp = input_df.copy()
            # coerce
            inp[input_start_col] = pd.to_numeric(inp[input_start_col], errors="coerce")
            inp[input_end_col] = pd.to_numeric(inp[input_end_col], errors="coerce")
            if inp[[input_start_col, input_end_col]].isna().any().any():
                warnings.append("Input Start/End contain non-numeric or missing values; skipping round-trip checks.")
            else:
                # Round-trip: start+1 == Start, end == End
                rt_start_ok = (df[start_col].astype(int) + 1).to_numpy() == inp[input_start_col].astype(int).to_numpy()
                rt_end_ok = df[end_col].astype(int).to_numpy() == inp[input_end_col].astype(int).to_numpy()
                n_bad_start = int((~rt_start_ok).sum())
                n_bad_end = int((~rt_end_ok).sum())
                if n_bad_start or n_bad_end:
                    warnings.append(
                        f"Round-trip mismatch vs input: "
                        f"{n_bad_start} rows differ on Start, {n_bad_end} rows differ on End."
                    )

                # Length consistency: (End-Start+1) == (bed_end-bed_start)
                inp_len = inp[input_end_col].astype(int) - inp[input_start_col].astype(int) + 1
                bed_len = (df[end_col].astype(int) - df[start_col].astype(int))
                n_bad_len = int((inp_len.to_numpy() != bed_len.to_numpy()).sum())
                if n_bad_len:
                    warnings.append(f"{n_bad_len} rows have length mismatch between input inclusive and BED half-open representation.")

    # --- compact report ---
    print("\n=== BED sanity report ===")
    print(f"Records: {stats.get('n_records')}")
    print(f"Total bp covered: {stats.get('bp_total')}")
    print(f"Interval length min/median/max: {stats.get('len_min')} / {stats.get('len_median')} / {stats.get('len_max')}")
    if "frac_1bp" in stats:
        print(f"Fraction 1bp intervals: {stats['frac_1bp']:.1%}")
    print(f"chr-prefix fraction: {stats.get('chr_prefix_frac', 0.0):.1%}")
    print(f"Sorted (natural chrom/start): {stats.get('is_sorted_natural')}")
    print(f"Exact duplicates: {stats.get('n_exact_dups')}")
    print(f"Overlaps (adjacent after sorting): {stats.get('n_overlaps_adjacent_sorted')}")
    print(f"Contained (adjacent after sorting): {stats.get('n_contained_adjacent_sorted')}")
    if "n_unique_genes" in stats:
        print(f"Unique genes (Name prefix before '{gene_delim}'): {stats['n_unique_genes']}")

    if stats.get("per_chrom_counts_top"):
        print("Top chromosomes by count:", stats["per_chrom_counts_top"])
    if stats.get("top_genes"):
        print("Top genes:", stats["top_genes"])
    if stats.get("strand_counts"):
        print("Strand counts:", stats["strand_counts"])
    if stats.get("score_min") is not None:
        print(f"Score min/max: {stats.get('score_min')} / {stats.get('score_max')}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(" -", e)
    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(" -", w)

    ok = (len(errors) == 0) and (len(warnings) == 0 or not strict)

    if strict and (errors or warnings):
        raise ValueError("Sanity checks failed.\n" + "\n".join(["ERROR: " + e for e in errors] + ["WARN: " + w for w in warnings]))

    return BedSanityResult(ok=(len(errors) == 0), errors=errors, warnings=warnings, stats=stats)
