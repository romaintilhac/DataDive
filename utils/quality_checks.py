"""Configurable, read-only checks for geochemical tables."""

import pandas as pd


def build_quality_flags(
    frame: pd.DataFrame,
    *,
    total_columns: list[str] | None = None,
    total_bounds: tuple[float, float] | None = None,
    negative_columns: list[str] | None = None,
    duplicate_column: str | None = None,
    unit_column: str | None = None,
    detection_tokens: list[str] | None = None,
) -> pd.DataFrame:
    """Return row-level flags without changing the input table."""
    flags = []

    def add(mask, rule, field="", values=None, detail=""):
        for position in range(len(frame)):
            flag = mask.iloc[position]
            if pd.notna(flag) and bool(flag):
                value = "" if values is None else str(values.iloc[position])
                flags.append({
                    "Row": position + 1,
                    "Rule": rule,
                    "Field": field,
                    "Value": value,
                    "Detail": detail,
                })

    if total_columns and total_bounds:
        numeric = frame[total_columns].apply(pd.to_numeric, errors="coerce")
        complete_rows = numeric.notna().all(axis=1)
        values = numeric.sum(axis=1, min_count=len(total_columns))
        add(~complete_rows, "Missing or non-numeric selected total input", ", ".join(total_columns), detail="The total check needs a numeric value in every selected field.")
        low, high = total_bounds
        add(complete_rows & ~values.between(low, high), "Selected-column total outside user range", ", ".join(total_columns), values,
            f"Total {low:g}–{high:g}; verify selected analytes, units, and expected total before interpretation.")
    for column in negative_columns or []:
        values = pd.to_numeric(frame[column], errors="coerce")
        add(values.lt(0), "Negative value in user-selected field", column, frame[column], "Review context; negative values can be valid for some variables.")
    if duplicate_column:
        duplicate = frame[duplicate_column].notna() & frame[duplicate_column].duplicated(keep=False)
        add(duplicate, "Repeated identifier", duplicate_column, frame[duplicate_column], "Repeated identifiers are flagged for review, not removed.")
    if unit_column:
        missing_unit = frame[unit_column].isna() | frame[unit_column].astype("string").str.strip().eq("")
        add(missing_unit.fillna(False), "Missing unit label", unit_column, frame[unit_column], "Confirm whether this field is required and add the correct unit.")
    tokens = [token.casefold() for token in (detection_tokens or []) if token.strip()]
    if tokens:
        for column in frame.columns:
            values = frame[column].astype("string")
            detected = values.str.strip().str.casefold().map(
                lambda value: any(token in value for token in tokens) if value is not pd.NA else False
            )
            add(detected.fillna(False), "Detection-limit token", str(column), frame[column], "Preserved as text; choose a project-specific handling method.")
    return pd.DataFrame(flags, columns=["Row", "Rule", "Field", "Value", "Detail"])
