import type {
  BenchmarkData,
  CaseEpisode,
  DpoDataset,
  EpisodeRow,
  PatchData,
  SummaryData,
  WorkbenchBundle,
} from '../types/data';
import { resolveAssetUrl } from './format';

async function fetchJson<T>(relativePath: string): Promise<T> {
  const url = resolveAssetUrl(relativePath);
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${relativePath} (HTTP ${res.status})`);
  }
  return (await res.json()) as T;
}

export async function loadWorkbenchBundle(): Promise<WorkbenchBundle> {
  const [summary, episodes, cases, benchmark, dpo, patch] = await Promise.all([
    fetchJson<SummaryData>('data/summary.json'),
    fetchJson<EpisodeRow[]>('data/episodes.json'),
    fetchJson<CaseEpisode[]>('data/cases.json'),
    fetchJson<BenchmarkData>('data/benchmark.json'),
    fetchJson<DpoDataset>('data/dpo_pairs.json'),
    fetchJson<PatchData>('data/patch.json'),
  ]);

  return { summary, episodes, cases, benchmark, dpo, patch };
}
