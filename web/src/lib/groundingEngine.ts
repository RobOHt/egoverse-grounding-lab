import type {
  AdjudicationItem,
  AdjudicationLabel,
  CaseEpisode,
  CaseSpan,
  DpoPair,
  RewardVector,
  VerifierSample,
  VlmPickLabel,
} from '../types/data';

export const SNAP_WINDOW_OPTIONS = [0, 0.25, 0.5, 0.75, 1.0, 1.5] as const;
export type SnapWindowOption = (typeof SNAP_WINDOW_OPTIONS)[number];

export interface SnappedCaseSpan {
  original: CaseSpan;
  liveSnappedStartSec: number;
  liveSnappedEndSec: number;
  liveSnappedStartIdx: number;
  liveSnappedEndIdx: number;
  origBoundarySpeedMs: number | null;
  liveSnappedBoundarySpeedMs: number | null;
  boundaryShiftSec: number;
  speedReductionMs: number | null;
  speedReductionPct: number | null;
  isContiguousEnd: boolean;
}

export interface SnappedEpisodeResult {
  windowSec: number;
  highVelThresholdMs: number;
  spans: SnappedCaseSpan[];
  transitionCount: number;
  meanBeforeSpeedMs: number;
  meanAfterSpeedMs: number;
  medianBeforeSpeedMs: number;
  medianAfterSpeedMs: number;
  meanSpeedReductionPct: number;
  medianAbsShiftSec: number;
  highVelBeforeCount: number;
  highVelAfterCount: number;
}

export interface WilsonCI {
  point: number;
  lower: number;
  upper: number;
  k: number;
  n: number;
}

export type VerifierMode = 'kinematics' | 'vlm' | 'fused';

export interface ScoredVerifierSample {
  sample: VerifierSample;
  score: number;
  predictedDefect: boolean;
  outcome: 'TP' | 'FP' | 'TN' | 'FN';
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface VerifierThresholdMetrics {
  mode: VerifierMode;
  threshold: number;
  total: number;
  positives: number;
  negatives: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  tpr: number;
  fpr: number;
  precision: number;
  f1: number;
  accuracy: number;
  specificity: number;
  auroc: number;
  rocPoints: RocPoint[];
  scoredSamples: ScoredVerifierSample[];
}

export interface AdjudicationStats {
  total: number;
  overrideCount: number;
  counts: Record<AdjudicationLabel, number>;
  vlmPickCounts: Record<VlmPickLabel, number>;
  decisiveCount: number;
  decisiveAgreed: number;
  agreementAccuracy: number;
  agreementWilsonCI: WilsonCI;
  overallExactMatches: number;
  cohensKappa: number;
  zarrHallucinationCount: number;
  dbHallucinationCount: number;
  confusionMatrix: Record<AdjudicationLabel, Record<VlmPickLabel, number>>;
}

export type RewardWeights = RewardVector;

export interface ScoredDpoPair {
  rank: number;
  pair: DpoPair;
  normalizedWeights: RewardVector;
  chosenReward: number;
  rejectedReward: number;
  margin: number;
  chosenWins: boolean;
  chosenContributions: RewardVector;
  rejectedContributions: RewardVector;
}

export interface DpoAggregateStats {
  totalPairs: number;
  chosenWinCount: number;
  chosenWinRate: number;
  meanChosenReward: number;
  meanRejectedReward: number;
  meanMargin: number;
  medianMargin: number;
}

const CONTIGUOUS_GAP_TOL_SEC = 0.15;
const CORRIDOR_MARGIN_SEC = 0.05;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

export function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function computeQuantile(values: number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const clampedQ = clamp(q, 0, 1);
  const pos = clampedQ * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * Linearly interpolates a signal curve sampled on sorted timestamps `timelineSec`.
 */
export function sampleCurveAtTime(
  timelineSec: number[],
  curve: number[],
  targetSec: number
): number {
  const n = Math.min(timelineSec.length, curve.length);
  if (n === 0) return 0;
  if (n === 1 || targetSec <= timelineSec[0]) return curve[0];
  if (targetSec >= timelineSec[n - 1]) return curve[n - 1];

  // Binary search for enclosing interval [lo, hi]
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (timelineSec[mid] <= targetSec) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const t0 = timelineSec[lo];
  const t1 = timelineSec[hi];
  if (t1 <= t0) return curve[lo];
  const alpha = (targetSec - t0) / (t1 - t0);
  return curve[lo] + alpha * (curve[hi] - curve[lo]);
}

function timeToFrameIdx(timeSec: number, durationSec: number, totalFrames: number): number {
  if (totalFrames <= 0 || durationSec <= 0) return 0;
  return clamp(Math.round((timeSec / durationSec) * totalFrames), 0, totalFrames);
}

/**
 * Live kinematics-anchored boundary snapper running directly on an episode's
 * maxSpeedCurveMs and timelineSec.
 *
 * Uses fixed non-overlapping mid-span corridors so:
 * 1) Adjacent spans never invert or overlap.
 * 2) Moving windowSec from 0.0s upward is guaranteed monotonic:
 *    snappedBoundarySpeed(w2) <= snappedBoundarySpeed(w1) <= origSpeed for w2 >= w1 >= 0.
 */
export function snapCaseSpans(
  caseEpisode: CaseEpisode,
  windowSec: number
): SnappedEpisodeResult {
  const safeWindow = Math.max(0, windowSec);
  const spans = caseEpisode.spans;
  const timeline = caseEpisode.timelineSec;
  const speedCurve = caseEpisode.maxSpeedCurveMs;

  const p75Speed = computeQuantile(speedCurve, 0.75);
  const highVelThresholdMs = Math.max(0.15, p75Speed);

  if (spans.length === 0) {
    return {
      windowSec: safeWindow,
      highVelThresholdMs,
      spans: [],
      transitionCount: 0,
      meanBeforeSpeedMs: 0,
      meanAfterSpeedMs: 0,
      medianBeforeSpeedMs: 0,
      medianAfterSpeedMs: 0,
      meanSpeedReductionPct: 0,
      medianAbsShiftSec: 0,
      highVelBeforeCount: 0,
      highVelAfterCount: 0,
    };
  }

  const liveStartsSec = spans.map((s) => s.startSec);
  const liveEndsSec = spans.map((s) => s.endSec);
  const liveStartsIdx = spans.map((s) => s.startIdx);
  const liveEndsIdx = spans.map((s) => s.endIdx);
  const isContiguousEnd = spans.map(() => false);
  const origBoundarySpeeds: Array<number | null> = spans.map(() => null);
  const snappedBoundarySpeeds: Array<number | null> = spans.map(() => null);
  const shiftsSec = spans.map(() => 0);

  const beforeSpeeds: number[] = [];
  const afterSpeeds: number[] = [];
  const absShifts: number[] = [];

  for (let i = 0; i < spans.length - 1; i++) {
    const curr = spans[i];
    const next = spans[i + 1];
    const gap = Math.abs(next.startSec - curr.endSec);
    if (gap > CONTIGUOUS_GAP_TOL_SEC) {
      continue;
    }

    isContiguousEnd[i] = true;
    const t0 = curr.endSec;
    const origSpeed = sampleCurveAtTime(timeline, speedCurve, t0);
    origBoundarySpeeds[i] = origSpeed;

    let bestT = t0;
    let bestSpeed = origSpeed;

    if (safeWindow > 0 && timeline.length > 0 && speedCurve.length > 0) {
      const prevMid = (curr.startSec + curr.endSec) / 2;
      const nextMid = (next.startSec + next.endSec) / 2;
      const corridorLo = Math.min(t0, prevMid + CORRIDOR_MARGIN_SEC);
      const corridorHi = Math.max(t0, nextMid - CORRIDOR_MARGIN_SEC);
      const searchLo = Math.max(t0 - safeWindow, corridorLo);
      const searchHi = Math.min(t0 + safeWindow, corridorHi);

      if (searchLo <= searchHi) {
        const candidates: number[] = [t0, searchLo, searchHi];
        for (let k = 0; k < timeline.length; k++) {
          const tk = timeline[k];
          if (tk > searchLo && tk < searchHi) {
            candidates.push(tk);
          }
        }

        for (const candT of candidates) {
          const candSpeed = sampleCurveAtTime(timeline, speedCurve, candT);
          const betterSpeed = candSpeed < bestSpeed - 1e-9;
          const tiedSpeedCloser =
            Math.abs(candSpeed - bestSpeed) <= 1e-9 &&
            Math.abs(candT - t0) < Math.abs(bestT - t0) - 1e-9;

          if (betterSpeed || tiedSpeedCloser) {
            bestSpeed = candSpeed;
            bestT = candT;
          }
        }
      }
    }

    const shift = bestT - t0;
    liveEndsSec[i] = bestT;
    liveStartsSec[i + 1] = bestT;
    shiftsSec[i] = shift;
    snappedBoundarySpeeds[i] = bestSpeed;

    if (Math.abs(shift) > 1e-9) {
      const snappedIdx = timeToFrameIdx(bestT, caseEpisode.durationSec, caseEpisode.totalFrames);
      liveEndsIdx[i] = snappedIdx;
      liveStartsIdx[i + 1] = snappedIdx;
    }

    beforeSpeeds.push(origSpeed);
    afterSpeeds.push(bestSpeed);
    absShifts.push(Math.abs(shift));
  }

  const snappedSpans: SnappedCaseSpan[] = spans.map((orig, i) => {
    const origV = origBoundarySpeeds[i];
    const snapV = snappedBoundarySpeeds[i];
    const reductionMs = origV !== null && snapV !== null ? origV - snapV : null;
    const reductionPct =
      origV !== null && snapV !== null && origV > 1e-9 ? (origV - snapV) / origV : null;

    return {
      original: orig,
      liveSnappedStartSec: liveStartsSec[i],
      liveSnappedEndSec: liveEndsSec[i],
      liveSnappedStartIdx: liveStartsIdx[i],
      liveSnappedEndIdx: liveEndsIdx[i],
      origBoundarySpeedMs: origV,
      liveSnappedBoundarySpeedMs: snapV,
      boundaryShiftSec: shiftsSec[i],
      speedReductionMs: reductionMs,
      speedReductionPct: reductionPct,
      isContiguousEnd: isContiguousEnd[i],
    };
  });

  const transitionCount = beforeSpeeds.length;
  const meanBeforeSpeedMs =
    transitionCount > 0 ? beforeSpeeds.reduce((a, b) => a + b, 0) / transitionCount : 0;
  const meanAfterSpeedMs =
    transitionCount > 0 ? afterSpeeds.reduce((a, b) => a + b, 0) / transitionCount : 0;
  const meanSpeedReductionPct =
    meanBeforeSpeedMs > 1e-9 ? (meanBeforeSpeedMs - meanAfterSpeedMs) / meanBeforeSpeedMs : 0;

  return {
    windowSec: safeWindow,
    highVelThresholdMs,
    spans: snappedSpans,
    transitionCount,
    meanBeforeSpeedMs,
    meanAfterSpeedMs,
    medianBeforeSpeedMs: computeMedian(beforeSpeeds),
    medianAfterSpeedMs: computeMedian(afterSpeeds),
    meanSpeedReductionPct,
    medianAbsShiftSec: computeMedian(absShifts),
    highVelBeforeCount: beforeSpeeds.filter((v) => v >= highVelThresholdMs).length,
    highVelAfterCount: afterSpeeds.filter((v) => v >= highVelThresholdMs).length,
  };
}

/**
 * Exact Wilson score confidence interval for a binomial proportion k / n.
 */
export function computeWilsonCI(k: number, n: number, z = 1.96): WilsonCI {
  if (n <= 0) {
    return { point: 0, lower: 0, upper: 0, k: 0, n: 0 };
  }
  const safeK = clamp(k, 0, n);
  const p = safeK / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;

  return {
    point: p,
    lower: clamp(center - margin, 0, 1),
    upper: clamp(center + margin, 0, 1),
    k: safeK,
    n,
  };
}

function getSampleScore(sample: VerifierSample, mode: VerifierMode): number {
  switch (mode) {
    case 'kinematics':
      return sample.kinScore;
    case 'vlm':
      return sample.vlmScore;
    case 'fused':
      return sample.fusedScore;
  }
}

/**
 * Computes empirical ROC curve points and exact trapezoidal AUROC.
 */
function computeRocAndAuroc(
  samples: VerifierSample[],
  mode: VerifierMode
): { auroc: number; rocPoints: RocPoint[] } {
  const positives = samples.filter((s) => s.isDefect).length;
  const negatives = samples.length - positives;

  if (positives === 0 || negatives === 0) {
    return {
      auroc: 0.5,
      rocPoints: [
        { fpr: 0, tpr: 0, threshold: 1 },
        { fpr: 1, tpr: 1, threshold: 0 },
      ],
    };
  }

  const uniqueThresholds = Array.from(
    new Set(samples.map((s) => getSampleScore(s, mode)))
  ).sort((a, b) => b - a);

  const rocPoints: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: uniqueThresholds[0] + 0.001 }];

  for (const thr of uniqueThresholds) {
    let tp = 0;
    let fp = 0;
    for (const s of samples) {
      const pred = getSampleScore(s, mode) >= thr;
      if (pred) {
        if (s.isDefect) tp++;
        else fp++;
      }
    }
    rocPoints.push({
      fpr: fp / negatives,
      tpr: tp / positives,
      threshold: thr,
    });
  }

  const last = rocPoints[rocPoints.length - 1];
  if (last.fpr < 1 || last.tpr < 1) {
    rocPoints.push({ fpr: 1, tpr: 1, threshold: 0 });
  }

  let auroc = 0;
  for (let i = 1; i < rocPoints.length; i++) {
    const dx = rocPoints[i].fpr - rocPoints[i - 1].fpr;
    const avgY = (rocPoints[i].tpr + rocPoints[i - 1].tpr) / 2;
    auroc += dx * avgY;
  }

  return { auroc: clamp(auroc, 0, 1), rocPoints };
}

/**
 * Computes live confusion matrix, TPR/Recall, FPR, Precision, F1, Accuracy,
 * Specificity, and empirical ROC/AUROC for a given modality and threshold.
 */
export function computeVerifierMetrics(
  samples: VerifierSample[],
  threshold: number,
  mode: VerifierMode
): VerifierThresholdMetrics {
  const safeThreshold = clamp(threshold, 0, 1);
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  const scoredSamples: ScoredVerifierSample[] = samples.map((sample) => {
    const score = getSampleScore(sample, mode);
    const predictedDefect = score >= safeThreshold;
    let outcome: 'TP' | 'FP' | 'TN' | 'FN';
    if (predictedDefect && sample.isDefect) {
      tp++;
      outcome = 'TP';
    } else if (predictedDefect && !sample.isDefect) {
      fp++;
      outcome = 'FP';
    } else if (!predictedDefect && !sample.isDefect) {
      tn++;
      outcome = 'TN';
    } else {
      fn++;
      outcome = 'FN';
    }
    return { sample, score, predictedDefect, outcome };
  });

  const positives = tp + fn;
  const negatives = tn + fp;
  const total = samples.length;

  const tpr = positives > 0 ? tp / positives : 0;
  const fpr = negatives > 0 ? fp / negatives : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const f1 = precision + tpr > 0 ? (2 * precision * tpr) / (precision + tpr) : 0;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const specificity = negatives > 0 ? tn / negatives : 0;

  const { auroc, rocPoints } = computeRocAndAuroc(samples, mode);

  return {
    mode,
    threshold: safeThreshold,
    total,
    positives,
    negatives,
    tp,
    fp,
    tn,
    fn,
    tpr,
    fpr,
    precision,
    f1,
    accuracy,
    specificity,
    auroc,
    rocPoints,
    scoredSamples,
  };
}

/**
 * Computes live adjudication agreement accuracy, Wilson 95% CI, Cohen's kappa,
 * and full 4x3 human-vs-SigLIP confusion matrix given interactive user overrides.
 */
export function computeAdjudicationStats(
  items: AdjudicationItem[],
  overrides: Record<string, AdjudicationLabel>
): AdjudicationStats {
  const counts: Record<AdjudicationLabel, number> = {
    db_right: 0,
    zarr_right: 0,
    both_ok: 0,
    both_wrong: 0,
  };

  const vlmPickCounts: Record<VlmPickLabel, number> = {
    db_right: 0,
    zarr_right: 0,
    tie: 0,
  };

  const confusionMatrix: Record<AdjudicationLabel, Record<VlmPickLabel, number>> = {
    db_right: { db_right: 0, zarr_right: 0, tie: 0 },
    zarr_right: { db_right: 0, zarr_right: 0, tie: 0 },
    both_ok: { db_right: 0, zarr_right: 0, tie: 0 },
    both_wrong: { db_right: 0, zarr_right: 0, tie: 0 },
  };

  let overrideCount = 0;
  let decisiveCount = 0;
  let decisiveAgreed = 0;
  let overallExactMatches = 0;

  // Track directional contingency counts on decisive items for Cohen's kappa
  const kappaLabels: VlmPickLabel[] = ['db_right', 'zarr_right', 'tie'];
  const rowTotals: Record<VlmPickLabel, number> = { db_right: 0, zarr_right: 0, tie: 0 };
  const colTotals: Record<VlmPickLabel, number> = { db_right: 0, zarr_right: 0, tie: 0 };

  for (const item of items) {
    const effective = overrides[item.id] ?? item.visualAuditLabel;
    if (overrides[item.id] !== undefined && overrides[item.id] !== item.visualAuditLabel) {
      overrideCount++;
    }

    counts[effective]++;
    vlmPickCounts[item.vlmPick]++;
    confusionMatrix[effective][item.vlmPick]++;

    if (effective === 'db_right' || effective === 'zarr_right') {
      decisiveCount++;
      rowTotals[effective]++;
      colTotals[item.vlmPick]++;
      if (item.vlmPick === effective) {
        decisiveAgreed++;
        overallExactMatches++;
      }
    }
  }

  const agreementAccuracy = decisiveCount > 0 ? decisiveAgreed / decisiveCount : 0;
  const agreementWilsonCI = computeWilsonCI(decisiveAgreed, decisiveCount);

  let cohensKappa = 0;
  if (decisiveCount > 0) {
    const po = decisiveAgreed / decisiveCount;
    let pe = 0;
    for (const lbl of kappaLabels) {
      pe += (rowTotals[lbl] / decisiveCount) * (colTotals[lbl] / decisiveCount);
    }
    if (Math.abs(1 - pe) < 1e-12) {
      cohensKappa = po >= 1 - 1e-12 ? 1 : 0;
    } else {
      cohensKappa = (po - pe) / (1 - pe);
    }
  }

  return {
    total: items.length,
    overrideCount,
    counts,
    vlmPickCounts,
    decisiveCount,
    decisiveAgreed,
    agreementAccuracy,
    agreementWilsonCI,
    overallExactMatches,
    cohensKappa,
    zarrHallucinationCount: counts.db_right,
    dbHallucinationCount: counts.zarr_right,
    confusionMatrix,
  };
}

function normalizeWeights(weights: RewardWeights): RewardVector {
  const b = Math.max(0, weights.boundary);
  const l = Math.max(0, weights.laterality);
  const v = Math.max(0, weights.visibility);
  const s = Math.max(0, weights.semantic);
  const c = Math.max(0, weights.contract);
  const total = b + l + v + s + c;

  if (total <= 1e-12) {
    return { boundary: 0, laterality: 0, visibility: 0, semantic: 0, contract: 0 };
  }

  return {
    boundary: b / total,
    laterality: l / total,
    visibility: v / total,
    semantic: s / total,
    contract: c / total,
  };
}

function multiplyRewards(rewards: RewardVector, normW: RewardVector): {
  total: number;
  contributions: RewardVector;
} {
  const contributions: RewardVector = {
    boundary: rewards.boundary * normW.boundary,
    laterality: rewards.laterality * normW.laterality,
    visibility: rewards.visibility * normW.visibility,
    semantic: rewards.semantic * normW.semantic,
    contract: rewards.contract * normW.contract,
  };
  const total =
    contributions.boundary +
    contributions.laterality +
    contributions.visibility +
    contributions.semantic +
    contributions.contract;
  return { total, contributions };
}

/**
 * Live recomputation of GRPO reward margins R(chosen) - R(rejected) and
 * descending preference ranking across all DPO pairs.
 */
export function scoreAndRankDpoPairs(
  pairs: DpoPair[],
  weights: RewardWeights
): ScoredDpoPair[] {
  const normalizedWeights = normalizeWeights(weights);

  const scored = pairs.map((pair) => {
    const chosen = multiplyRewards(pair.chosen.rewards, normalizedWeights);
    const rejected = multiplyRewards(pair.rejected.rewards, normalizedWeights);
    const margin = chosen.total - rejected.total;
    return {
      rank: 0,
      pair,
      normalizedWeights,
      chosenReward: chosen.total,
      rejectedReward: rejected.total,
      margin,
      chosenWins: margin > 1e-9,
      chosenContributions: chosen.contributions,
      rejectedContributions: rejected.contributions,
    };
  });

  scored.sort((a, b) => {
    const diff = b.margin - a.margin;
    if (Math.abs(diff) > 1e-12) return diff;
    return a.pair.pairId.localeCompare(b.pair.pairId);
  });

  return scored.map((item, idx) => ({
    ...item,
    rank: idx + 1,
  }));
}

export function computeDpoAggregateStats(scoredPairs: ScoredDpoPair[]): DpoAggregateStats {
  const totalPairs = scoredPairs.length;
  if (totalPairs === 0) {
    return {
      totalPairs: 0,
      chosenWinCount: 0,
      chosenWinRate: 0,
      meanChosenReward: 0,
      meanRejectedReward: 0,
      meanMargin: 0,
      medianMargin: 0,
    };
  }

  const chosenWinCount = scoredPairs.filter((p) => p.chosenWins).length;
  const meanChosenReward =
    scoredPairs.reduce((acc, p) => acc + p.chosenReward, 0) / totalPairs;
  const meanRejectedReward =
    scoredPairs.reduce((acc, p) => acc + p.rejectedReward, 0) / totalPairs;
  const margins = scoredPairs.map((p) => p.margin);
  const meanMargin = margins.reduce((acc, m) => acc + m, 0) / totalPairs;

  return {
    totalPairs,
    chosenWinCount,
    chosenWinRate: chosenWinCount / totalPairs,
    meanChosenReward,
    meanRejectedReward,
    meanMargin,
    medianMargin: computeMedian(margins),
  };
}

/**
 * Pure JSONL serializer for re-weighted DPO preference pairs.
 */
export function exportDpoJsonl(pairs: DpoPair[], weights: RewardWeights): string {
  const ranked = scoreAndRankDpoPairs(pairs, weights);
  return ranked
    .map((item) =>
      JSON.stringify({
        rank: item.rank,
        pair_id: item.pair.pairId,
        episode_hash: item.pair.episodeHash,
        short_hash: item.pair.shortHash,
        pair_type: item.pair.pairType,
        time_window_sec: item.pair.timeWindowSec,
        prompt_summary: item.pair.promptSummary,
        chosen: item.pair.chosen,
        rejected: item.pair.rejected,
        grpo_weights_normalized: item.normalizedWeights,
        chosen_reward: Number(item.chosenReward.toFixed(6)),
        rejected_reward: Number(item.rejectedReward.toFixed(6)),
        reward_margin: Number(item.margin.toFixed(6)),
        rationale: item.pair.rationale,
      })
    )
    .join('\n');
}

/**
 * Triggers a client-side file download in browser environments.
 */
export function triggerTextDownload(
  content: string,
  filename: string,
  mimeType = 'application/x-ndjson;charset=utf-8'
): void {
  if (typeof window === 'undefined' || typeof document === 'undefined') return;
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
