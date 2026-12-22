import axios from "axios";

export type Technology = "mono" | "poly";
export type Variant = "main" | "matched" | "certain";
export type Source = Technology | "both";
export type Metric = "accuracy" | "precision" | "recall" | "f1" | "auroc";

export interface Sample {
  id: number;
  filename: string;
  cell_type: Technology;
  label: number;
  annotation_probability: number;
  is_uncertain: boolean;
  image_url: string;
}

export interface Prediction {
  source: Technology;
  model_run: string;
  seed: number;
  variant: Variant;
  defect_score: number;
  threshold: number;
  predicted_label: number;
  best_epoch: number;
  training_samples: number;
}

export interface PredictionResult {
  image: {width: number; height: number};
  sample?: Sample;
  predictions: Prediction[];
}

export type SummaryRow = {
  variant: Variant; experiment: string;
} & Record<`${Metric}_${"mean" | "std"}`, number>;

export interface BootstrapRow {
  variant: Variant; comparison: string; metric: Metric;
  estimate: number; ci_lower: number; ci_upper: number;
  bootstrap_iterations: number;
}

export interface ResearchData {
  summary: SummaryRow[];
  bootstrap: BootstrapRow[];
  runs: Array<Record<string, string | number>>;
}

export const techName = (tech: Technology) =>
  tech === "mono" ? "Monocrystalline" : "Polycrystalline";
export const conditionName = (label: number) => label === 1 ? "Defective" : "Functional";
export const percent = (value: number, precision = 1) => `${(value * 100).toFixed(precision)}%`;
export const pp = (value: number, precision = 2) => `${(value * 100).toFixed(precision)} pp`;
export const variantName: Record<Variant, string> = {
  main: "Main", matched: "Matched size", certain: "Certain labels",
};

const api = axios.create({baseURL: "/api", timeout: 60000});

export async function getSamples() {
  return (await api.get<Sample[]>("/samples")).data;
}

export async function getResearch() {
  return (await api.get<ResearchData>("/research")).data;
}

export async function predict(input: {file?: File; sample?: Sample}, variant: Variant, seed: number, source: Source) {
  if (input.sample) {
    return (await api.post<PredictionResult>("/predict/sample", {
      sample_id: input.sample.id, variant, seed, source,
    })).data;
  }
  if (!input.file) throw new Error("Choose a solar cell image.");
  const form = new FormData();
  form.append("image", input.file);
  form.append("variant", variant);
  form.append("seed", String(seed));
  form.append("source", source);
  return (await api.post<PredictionResult>("/predict", form)).data;
}

export function messageOf(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (error.response?.status === 502 || error.response?.status === 503 || !error.response)
      return "The local research API is unavailable. Start FastAPI on port 8000 and try again.";
    return "The request failed. Check the API terminal and try again.";
  }
  return error instanceof Error ? error.message : "Something went wrong.";
}
