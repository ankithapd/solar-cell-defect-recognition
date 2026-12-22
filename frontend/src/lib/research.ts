import type {BootstrapRow, Metric, SummaryRow} from "@/lib/api";

export const experiments = ["E1", "E2", "E3", "E4"] as const;
export const directions: Record<string, string> = {
  E1: "Mono → Poly", E2: "Poly → Mono", E3: "Mono → Mono", E4: "Poly → Poly",
};
export const metrics: Metric[] = ["accuracy", "precision", "recall", "f1", "auroc"];
export const metricNames: Record<Metric, string> = {
  accuracy: "Accuracy", precision: "Precision", recall: "Recall", f1: "F1-score", auroc: "AUROC",
};
export const comparisonOrder = ["mono_to_poly_gap", "poly_to_mono_gap", "gap_asymmetry", "cross_score_difference"] as const;
export const comparisonNames: Record<string, string> = {
  mono_to_poly_gap: "Mono → Poly transfer gap",
  poly_to_mono_gap: "Poly → Mono transfer gap",
  gap_asymmetry: "Difference between transfer gaps",
  cross_score_difference: "Difference between cross-type scores",
};
export const comparisonFormulas: Record<string, string> = {
  mono_to_poly_gap: "E4 − E1",
  poly_to_mono_gap: "E3 − E2",
  gap_asymmetry: "(E4 − E1) − (E3 − E2)",
  cross_score_difference: "E2 − E1",
};

export function orderedSummary(rows: SummaryRow[]) {
  return experiments.flatMap(experiment => {
    const row = rows.find(item => item.experiment === experiment);
    return row ? [row] : [];
  });
}

/** Compare identical target populations, not different target technologies. */
export function targetPairs(rows: SummaryRow[], metric: Metric) {
  const cases = [
    {target: "Polycrystalline", short: "Poly target", crossId: "E1", withinId: "E4"},
    {target: "Monocrystalline", short: "Mono target", crossId: "E2", withinId: "E3"},
  ];
  return cases.flatMap(pair => {
    const cross = rows.find(item => item.experiment === pair.crossId)?.[`${metric}_mean`];
    const within = rows.find(item => item.experiment === pair.withinId)?.[`${metric}_mean`];
    if (typeof cross !== "number" || typeof within !== "number" || !Number.isFinite(cross) || !Number.isFinite(within)) return [];
    return [{...pair, cross, within, gap: within - cross}];
  });
}

export function validInterval(row: BootstrapRow) {
  return [row.estimate, row.ci_lower, row.ci_upper].every(Number.isFinite) && row.ci_lower <= row.ci_upper;
}

export function includesZero(row: BootstrapRow) {
  return row.ci_lower <= 0 && row.ci_upper >= 0;
}

/** Symmetric plot domain, including the observed point estimates and all confidence limits. */
export function intervalBound(rows: BootstrapRow[]) {
  const absolute = rows.filter(validInterval).flatMap(row => [row.estimate, row.ci_lower, row.ci_upper].map(Math.abs));
  const maximum = Math.max(0.1, ...absolute);
  return Math.ceil(maximum * 10) / 10;
}

export function signedPP(value: number, precision = 2) {
  if (!Number.isFinite(value)) return "—";
  const rounded = (Math.abs(value) * 100).toFixed(precision);
  const sign = Number(rounded) === 0 ? "" : value > 0 ? "+" : "−";
  return `${sign}${rounded} pp`;
}
