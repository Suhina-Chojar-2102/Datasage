from core.profiling import profile_dataset
from core.diagnostics.missing import analyze_missing_data
from core.diagnostics.duplicates import analyze_duplicates
from core.diagnostics.outliers import analyze_outliers
from core.diagnostics.imbalance import analyze_imbalance
from core.diagnostics.leakage import analyze_leakage
from core.diagnostics.relationships import analyze_relationships
from core.diagnostics.associations import analyze_categorical_associations
from core.scoring import calculate_health_score
import pandas as pd

def build_diagnostic_context(df: pd.DataFrame) -> str:
    """Builds a compact, structured text summary of all diagnostics for the LLM."""
    lines = []
    lines.append("=== DATASAGE DIAGNOSTIC CONTEXT ===")
    lines.append("")

    # Profile
    profile = profile_dataset(df)
    lines.append(f"[DATASET SHAPE] {profile.n_rows} rows, {profile.n_cols} columns, {profile.memory_mb} MB")
    lines.append(f"[NUMERIC COLUMNS] {', '.join(profile.numeric_cols) if profile.numeric_cols else 'none'}")
    lines.append(f"[CATEGORICAL COLUMNS] {', '.join(profile.categorical_cols) if profile.categorical_cols else 'none'}")
    lines.append("")

    # Missing
    lines.append("[MISSING DATA]")
    missing = analyze_missing_data(df)
    if missing:
        for r in missing:
            lines.append(f"  - {r.column}: {r.missing_pct}% missing ({r.missing_count} cells) -> {r.recommendation}: {r.reason}")
    else:
        lines.append("  No missing values detected.")
    lines.append("")

    # Duplicates
    lines.append("[DUPLICATES]")
    dup = analyze_duplicates(df)
    lines.append(f"  Exact duplicate rows: {dup.exact_duplicate_count} ({dup.exact_duplicate_pct}%)")
    lines.append(f"  Recommendation: {dup.recommendation}")
    lines.append(f"  Reason: {dup.reason}")
    lines.append("")

    # Outliers
    lines.append("[OUTLIERS]")
    out = analyze_outliers(df)
    lines.append(f"  Recommendation: {out.recommendation}")
    lines.append(f"  Notes: {out.notes}")
    for r in out.per_column:
        lines.append(f"  - {r.column}: IQR outliers {r.iqr_outlier_count} ({r.iqr_outlier_pct}%), Z-score outliers {r.zscore_outlier_count} ({r.zscore_outlier_pct}%), IQR bounds [{r.lower_bound_iqr}, {r.upper_bound_iqr}]")
    lines.append("")

    # Imbalance
    lines.append("[CLASS IMBALANCE]")
    imb = analyze_imbalance(df)
    if imb.target_column is None:
        lines.append(f"  {imb.recommendation}. {imb.notes}")
    else:
        lines.append(f"  Candidate target columns: {imb.candidate_targets}")
        lines.append(f"  Analyzed target: {imb.target_column}")
        lines.append(f"  Severity: {imb.severity}, Imbalance ratio: {imb.imbalance_ratio}:1")
        lines.append(f"  Recommendation: {imb.recommendation}")
        lines.append(f"  Notes: {imb.notes}")
        for d in imb.distributions:
            lines.append(f"  - Class {d.class_value}: {d.count} ({d.pct}%)")
    lines.append("")

    # Leakage
    lines.append("[LEAKAGE FLAGS]")
    leak = analyze_leakage(df, target_column=imb.target_column)
    if leak.flags:
        for f in leak.flags:
            lines.append(f"  - [{f.severity}] {f.column}: {f.reason}")
    else:
        lines.append("  No heuristic leakage flags raised.")
    lines.append(f"  Notes: {leak.notes}")
    lines.append("")

    # Relationships
    lines.append("[NUMERIC CORRELATIONS]")
    rel = analyze_relationships(df, target_column=imb.target_column)
    if rel.high_correlation_pairs:
        for p in rel.high_correlation_pairs:
            lines.append(f"  - {p.feature_a} <-> {p.feature_b}: r = {p.correlation}")
    else:
        lines.append("  No numeric feature pairs with |r| >= 0.9.")
    if rel.leakage_suspects:
        lines.append("  Leakage suspects (|r| >= 0.95 with target):")
        for p in rel.leakage_suspects:
            lines.append(f"    - {p.feature_a} <-> {p.feature_b}: r = {p.correlation}")
    lines.append("")

    # Categorical Associations
    lines.append("[CATEGORICAL ASSOCIATIONS (Cramer's V)]")
    assoc = analyze_categorical_associations(df)
    if assoc.associations:
        for a in assoc.associations:
            lines.append(f"  - {a.feature_a} <-> {a.feature_b}: V = {a.cramers_v}")
    else:
        lines.append("  No categorical pairs with V >= 0.5.")
    lines.append("")

    # Health score
    lines.append("[DATASET HEALTH SCORE]")
    health = calculate_health_score(df)
    lines.append(f"  Overall: {health.overall}/100")
    for c in health.categories:
        if c.score is not None:
            lines.append(f"  - {c.name}: {c.score}/100 — {c.explanation}")
        else:
            lines.append(f"  - {c.name}: Not assessed — {c.explanation}")
    lines.append(f"  Notes: {health.notes}")
    lines.append("")
    lines.append("=== END CONTEXT ===")

    return "\n".join(lines)