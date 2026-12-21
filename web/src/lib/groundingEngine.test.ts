import { describe, expect, it } from 'vitest';
import type {
  AdjudicationItem,
  AdjudicationLabel,
  CaseEpisode,
  DpoPair,
  VerifierSample,
} from '../types/data';
import {
  SNAP_WINDOW_OPTIONS,
  computeAdjudicationStats,
  computeDpoAggregateStats,
  computeMedian,
  computeQuantile,
  computeVerifierMetrics,
  computeWilsonCI,
  exportDpoJsonl,
  sampleCurveAtTime,
  scoreAndRankDpoPairs,
  snapCaseSpans,
} from './groundingEngine';

function buildFixtureCaseEpisode(): CaseEpisode {
  // 2 Hz curve over 0..10s with peak speeds right at t=3.0s (0.80 m/s) and t=6.5s (0.75 m/s)
  // and clean troughs nearby at t=2.5s (0.08 m/s), t=3.5s (0.12 m/s), t=7.0s (0.05 m/s)
  const timelineSec = [
    0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0,
    9.5, 10.0,
  ];
  const maxSpeedCurveMs = [
    0.1, 0.2, 0.35, 0.25, 0.14, 0.08, 0.8, 0.12, 0.28, 0.32, 0.18, 0.22, 0.45, 0.75, 0.05, 0.15,
    0.26, 0.19, 0.11, 0.09, 0.06,
  ];
  return {
    hash: '696ac8260000000000000000',
    shortHash: '696ac826',
    title: 'Fixture peak-velocity cut episode',
    primaryDefectTag: 'peak_velocity_cut',
    failureClass: 'temporal_boundary',
    generation: 'current',
    subset: 'sample49',
    activeInDb: true,
    totalFrames: 300,
    arrayLength: 300,
    durationSec: 10.0,
    meckaExplorerUrl: 'https://example.invalid/696ac826',
    meckaVideoUrl: null,
    summary: 'Synthetic fixture matching EgoVerse schema.',
    dbTask: 'scoop powder',
    dbDescription: 'Scoop powder into bag',
    dbObjects: ['scoop', 'bag'],
    zarrTaskDescription: 'Scoop powder into bag',
    visualGroundTruthVerdict: 'Verified fixture',
    adjudicationGroundTruth: 'both_ok',
    vlmAdjudication: {
      modelId: 'google/siglip-base-patch16-224',
      zarrMeanSim: 0.25,
      dbMeanSim: 0.26,
      zarrAttrMeanSim: 0.26,
      marginDbMinusZarr: 0.01,
      vlmPick: 'tie',
      vlmCorrectVsVisualTruth: true,
      directionTest: null,
    },
    eosProbe: {
      status: 'index_error_drop',
      terminalSpanIdx: 2,
      exclusiveEndIdx: 300,
      unpatchedReadIdx: 300,
      patchedReadIdx: 299,
      unpatchedResult: 'IndexError',
      patchedResult: 'Valid frame 299',
      interiorLeakExample: null,
    },
    timelineSec,
    leftSpeedCurveMs: maxSpeedCurveMs.map((v) => v * 0.4),
    rightSpeedCurveMs: maxSpeedCurveMs,
    maxSpeedCurveMs,
    oovCurve: timelineSec.map(() => 0),
    vlmTimesSec: [1.0, 5.0, 9.0],
    vlmZarrCurve: [0.22, 0.24, 0.28],
    vlmDbCurve: [0.25, 0.27, 0.26],
    spans: [
      {
        index: 0,
        text: 'pick up scoop',
        startIdx: 0,
        endIdx: 90,
        startSec: 0.0,
        endSec: 3.0,
        durationSec: 3.0,
        snappedStartIdx: 0,
        snappedEndIdx: 75,
        snappedStartSec: 0.0,
        snappedEndSec: 2.5,
        leftTipPathM: 0.12,
        rightTipPathM: 0.65,
        lateralityClass: 'right_dominant',
        lateralityRatio: 5.42,
        enrichedCaption: 'pick up scoop with right hand',
        leftOovFrac: 0.0,
        rightOovFrac: 0.0,
        strictIdleFrac: 0.1,
        p90SpeedMs: 0.45,
        boundarySpeedAtEndMs: 0.8,
        snappedSpeedAtEndMs: 0.08,
        flags: ['peak_velocity_cut'],
        vlmSpanMeanSim: 0.24,
      },
      {
        index: 1,
        text: 'scoop powder',
        startIdx: 90,
        endIdx: 195,
        startSec: 3.0,
        endSec: 6.5,
        durationSec: 3.5,
        snappedStartIdx: 75,
        snappedEndIdx: 210,
        snappedStartSec: 2.5,
        snappedEndSec: 7.0,
        leftTipPathM: 0.15,
        rightTipPathM: 0.72,
        lateralityClass: 'right_dominant',
        lateralityRatio: 4.8,
        enrichedCaption: 'scoop powder with right hand',
        leftOovFrac: 0.0,
        rightOovFrac: 0.0,
        strictIdleFrac: 0.05,
        p90SpeedMs: 0.55,
        boundarySpeedAtEndMs: 0.75,
        snappedSpeedAtEndMs: 0.05,
        flags: ['peak_velocity_cut'],
        vlmSpanMeanSim: 0.25,
      },
      {
        index: 2,
        text: 'pour into bag',
        startIdx: 195,
        endIdx: 300,
        startSec: 6.5,
        endSec: 10.0,
        durationSec: 3.5,
        snappedStartIdx: 210,
        snappedEndIdx: 300,
        snappedStartSec: 7.0,
        snappedEndSec: 10.0,
        leftTipPathM: 0.35,
        rightTipPathM: 0.42,
        lateralityClass: 'bimanual',
        lateralityRatio: 1.2,
        enrichedCaption: 'pour into bag with both hands',
        leftOovFrac: 0.0,
        rightOovFrac: 0.0,
        strictIdleFrac: 0.12,
        p90SpeedMs: 0.32,
        boundarySpeedAtEndMs: null,
        snappedSpeedAtEndMs: null,
        flags: [],
        vlmSpanMeanSim: 0.28,
      },
    ],
    frames: [],
  };
}

const FIXTURE_SAMPLES: VerifierSample[] = [
  { id: 's1', episodeHash: 'h1', isDefect: true, kinScore: 0.92, vlmScore: 0.35, fusedScore: 0.95, note: 'clear kin' },
  { id: 's2', episodeHash: 'h2', isDefect: true, kinScore: 0.81, vlmScore: 0.88, fusedScore: 0.91, note: 'both' },
  { id: 's3', episodeHash: 'h3', isDefect: true, kinScore: 0.20, vlmScore: 0.90, fusedScore: 0.85, note: 'clear vlm' },
  { id: 's4', episodeHash: 'h4', isDefect: true, kinScore: 0.62, vlmScore: 0.58, fusedScore: 0.72, note: 'moderate' },
  { id: 's5', episodeHash: 'h5', isDefect: false, kinScore: 0.15, vlmScore: 0.20, fusedScore: 0.12, note: 'clean 1' },
  { id: 's6', episodeHash: 'h6', isDefect: false, kinScore: 0.30, vlmScore: 0.40, fusedScore: 0.25, note: 'clean 2' },
  { id: 's7', episodeHash: 'h7', isDefect: false, kinScore: 0.55, vlmScore: 0.25, fusedScore: 0.38, note: 'clean 3' },
  { id: 's8', episodeHash: 'h8', isDefect: false, kinScore: 0.10, vlmScore: 0.75, fusedScore: 0.42, note: 'clean 4' },
];

const FIXTURE_ADJUDICATION: AdjudicationItem[] = [
  {
    id: 'a1',
    episodeHash: 'e1',
    shortHash: 'e1',
    dbTask: 'fold shirt',
    dbDescription: 'Fold shirt on table',
    zarrCaptionsPreview: 'pick up towel',
    zarrAttrDescription: 'Fold towel',
    tokenOverlap: 0.1,
    siglipDbSim: 0.31,
    siglipZarrSim: 0.18,
    siglipMargin: 0.13,
    vlmPick: 'db_right',
    visualAuditLabel: 'db_right',
    auditReason: 'Visual confirms shirt',
    frameUrl: null,
    hasDirectionTrap: false,
  },
  {
    id: 'a2',
    episodeHash: 'e2',
    shortHash: 'e2',
    dbTask: 'wash cup',
    dbDescription: 'Wash coffee cup',
    zarrCaptionsPreview: 'wipe cutting board',
    zarrAttrDescription: 'Wipe cutting board',
    tokenOverlap: 0.0,
    siglipDbSim: 0.14,
    siglipZarrSim: 0.29,
    siglipMargin: -0.15,
    vlmPick: 'zarr_right',
    visualAuditLabel: 'zarr_right',
    auditReason: 'Visual confirms cutting board',
    frameUrl: null,
    hasDirectionTrap: false,
  },
  {
    id: 'a3',
    episodeHash: 'e3',
    shortHash: 'e3',
    dbTask: 'pour beads',
    dbDescription: 'Pour beads onto mat',
    zarrCaptionsPreview: 'scoop beads into container',
    zarrAttrDescription: 'Scoop beads',
    tokenOverlap: 0.25,
    siglipDbSim: 0.26,
    siglipZarrSim: 0.22,
    siglipMargin: 0.04,
    vlmPick: 'db_right',
    visualAuditLabel: 'zarr_right',
    auditReason: 'Direction reversal mistake',
    frameUrl: null,
    hasDirectionTrap: true,
  },
  {
    id: 'a4',
    episodeHash: 'e4',
    shortHash: 'e4',
    dbTask: 'open drawer',
    dbDescription: 'Open kitchen drawer',
    zarrCaptionsPreview: 'pull open drawer',
    zarrAttrDescription: 'Open drawer',
    tokenOverlap: 0.65,
    siglipDbSim: 0.25,
    siglipZarrSim: 0.24,
    siglipMargin: 0.01,
    vlmPick: 'tie',
    visualAuditLabel: 'both_ok',
    auditReason: 'Both semantically accurate',
    frameUrl: null,
    hasDirectionTrap: false,
  },
];

const FIXTURE_DPO_PAIRS: DpoPair[] = [
  {
    pairId: 'pair-boundary',
    episodeHash: 'h1',
    shortHash: 'h1',
    pairType: 'boundary_snap',
    timeWindowSec: [2.5, 3.5],
    frameUrl: null,
    promptSummary: 'Snap peak-velocity cut',
    chosen: {
      text: 'pick up scoop [0.00s, 2.50s]',
      startIdx: 0,
      endIdx: 75,
      rewards: { boundary: 0.95, laterality: 0.5, visibility: 1.0, semantic: 0.8, contract: 1.0 },
    },
    rejected: {
      text: 'pick up scoop [0.00s, 3.00s]',
      startIdx: 0,
      endIdx: 90,
      rewards: { boundary: 0.1, laterality: 0.5, visibility: 1.0, semantic: 0.8, contract: 1.0 },
    },
    rationale: 'Snaps off 0.80 m/s peak velocity cut.',
  },
  {
    pairId: 'pair-laterality',
    episodeHash: 'h2',
    shortHash: 'h2',
    pairType: 'laterality_enrichment',
    timeWindowSec: [1.0, 4.0],
    frameUrl: null,
    promptSummary: 'Add explicit hand laterality',
    chosen: {
      text: 'pick up mug with right hand',
      startIdx: 30,
      endIdx: 120,
      rewards: { boundary: 0.7, laterality: 1.0, visibility: 0.9, semantic: 0.85, contract: 1.0 },
    },
    rejected: {
      text: 'pick up mug',
      startIdx: 30,
      endIdx: 120,
      rewards: { boundary: 0.7, laterality: 0.0, visibility: 0.9, semantic: 0.85, contract: 1.0 },
    },
    rationale: 'Right hand moves 5.4x farther than left hand.',
  },
  {
    pairId: 'pair-semantic',
    episodeHash: 'h3',
    shortHash: 'h3',
    pairType: 'hallucination_adjudication',
    timeWindowSec: [0.0, 5.0],
    frameUrl: null,
    promptSummary: 'Fix hallucinated object caption',
    chosen: {
      text: 'wipe cutting board',
      startIdx: 0,
      endIdx: 150,
      rewards: { boundary: 0.6, laterality: 0.4, visibility: 0.95, semantic: 0.98, contract: 1.0 },
    },
    rejected: {
      text: 'wash coffee cup',
      startIdx: 0,
      endIdx: 150,
      rewards: { boundary: 0.6, laterality: 0.4, visibility: 0.95, semantic: 0.12, contract: 1.0 },
    },
    rationale: 'Visual evidence confirms cutting board.',
  },
];

describe('groundingEngine helpers', () => {
  it('computes exact median for odd, even, and empty arrays', () => {
    expect(computeMedian([])).toBe(0);
    expect(computeMedian([3, 1, 2])).toBe(2);
    expect(computeMedian([10, 2, 4, 8])).toBe(6);
  });

  it('computes exact linear quantiles with clamped bounds', () => {
    expect(computeQuantile([], 0.5)).toBe(0);
    expect(computeQuantile([0, 10, 20, 30, 40], 0.75)).toBe(30);
    expect(computeQuantile([0, 10, 20, 30, 40], -1)).toBe(0);
    expect(computeQuantile([0, 10, 20, 30, 40], 2)).toBe(40);
  });

  it('linearly interpolates and clamps sampleCurveAtTime', () => {
    const t = [0, 1, 2];
    const y = [0.2, 0.8, 0.4];
    expect(sampleCurveAtTime([], [], 1)).toBe(0);
    expect(sampleCurveAtTime(t, y, -5)).toBeCloseTo(0.2);
    expect(sampleCurveAtTime(t, y, 0.5)).toBeCloseTo(0.5);
    expect(sampleCurveAtTime(t, y, 1.5)).toBeCloseTo(0.6);
    expect(sampleCurveAtTime(t, y, 10)).toBeCloseTo(0.4);
  });
});

describe('snapCaseSpans', () => {
  it('returns identity boundaries and zero shift when windowSec is 0', () => {
    const ep = buildFixtureCaseEpisode();
    const res = snapCaseSpans(ep, 0);
    expect(res.transitionCount).toBe(2);
    expect(res.medianAbsShiftSec).toBe(0);
    expect(res.meanBeforeSpeedMs).toBeCloseTo(0.775, 5);
    expect(res.meanAfterSpeedMs).toBeCloseTo(0.775, 5);
    expect(res.spans[0].liveSnappedEndSec).toBe(3.0);
    expect(res.spans[0].liveSnappedEndIdx).toBe(90);
    expect(res.spans[1].liveSnappedStartSec).toBe(3.0);
    expect(res.spans[1].liveSnappedEndSec).toBe(6.5);
  });

  it('snaps peak-velocity cuts to nearby troughs at 0.5s window', () => {
    const ep = buildFixtureCaseEpisode();
    const res = snapCaseSpans(ep, 0.5);
    expect(res.spans[0].liveSnappedEndSec).toBeCloseTo(2.5, 5);
    expect(res.spans[1].liveSnappedStartSec).toBeCloseTo(2.5, 5);
    expect(res.spans[1].liveSnappedEndSec).toBeCloseTo(7.0, 5);
    expect(res.spans[2].liveSnappedStartSec).toBeCloseTo(7.0, 5);
    expect(res.meanAfterSpeedMs).toBeCloseTo(0.065, 5);
    expect(res.meanSpeedReductionPct).toBeGreaterThan(0.9);
    expect(res.highVelBeforeCount).toBe(2);
    expect(res.highVelAfterCount).toBe(0);
  });

  it('maintains strict monotonicity of meanAfterSpeedMs across all SNAP_WINDOW_OPTIONS', () => {
    const ep = buildFixtureCaseEpisode();
    let prevSpeed = Number.POSITIVE_INFINITY;
    for (const w of SNAP_WINDOW_OPTIONS) {
      const res = snapCaseSpans(ep, w);
      expect(res.meanAfterSpeedMs).toBeLessThanOrEqual(prevSpeed + 1e-9);
      prevSpeed = res.meanAfterSpeedMs;
    }
  });

  it('never inverts or overlaps spans even with huge snap window', () => {
    const ep = buildFixtureCaseEpisode();
    const res = snapCaseSpans(ep, 50.0);
    for (let i = 0; i < res.spans.length; i++) {
      expect(res.spans[i].liveSnappedEndSec).toBeGreaterThan(res.spans[i].liveSnappedStartSec);
      if (i > 0) {
        expect(res.spans[i].liveSnappedStartSec).toBeGreaterThanOrEqual(
          res.spans[i - 1].liveSnappedEndSec - 1e-9
        );
      }
    }
  });

  it('handles empty span arrays and single-span episodes cleanly', () => {
    const emptyEp = { ...buildFixtureCaseEpisode(), spans: [] };
    const emptyRes = snapCaseSpans(emptyEp, 1.0);
    expect(emptyRes.spans).toHaveLength(0);
    expect(emptyRes.transitionCount).toBe(0);

    const singleEp = {
      ...buildFixtureCaseEpisode(),
      spans: [buildFixtureCaseEpisode().spans[0]],
    };
    const singleRes = snapCaseSpans(singleEp, 1.0);
    expect(singleRes.transitionCount).toBe(0);
    expect(singleRes.spans[0].liveSnappedEndSec).toBe(3.0);
  });

  it('leaves non-contiguous gap boundaries untouched', () => {
    const ep = buildFixtureCaseEpisode();
    ep.spans[1] = { ...ep.spans[1], startSec: 4.0, startIdx: 120 };
    const res = snapCaseSpans(ep, 1.0);
    expect(res.spans[0].isContiguousEnd).toBe(false);
    expect(res.spans[0].liveSnappedEndSec).toBe(3.0);
    expect(res.spans[1].liveSnappedStartSec).toBe(4.0);
    expect(res.transitionCount).toBe(1);
  });
});

describe('computeWilsonCI', () => {
  it('handles zero denominator safely', () => {
    const ci = computeWilsonCI(0, 0);
    expect(ci).toEqual({ point: 0, lower: 0, upper: 0, k: 0, n: 0 });
  });

  it('computes accurate 95% Wilson CI for 80/100', () => {
    const ci = computeWilsonCI(80, 100, 1.96);
    expect(ci.point).toBeCloseTo(0.8, 5);
    expect(ci.lower).toBeCloseTo(0.7112, 3);
    expect(ci.upper).toBeCloseTo(0.8666, 3);
  });

  it('produces non-degenerate intervals at boundaries k=0 and k=n', () => {
    const zeroCi = computeWilsonCI(0, 20);
    expect(zeroCi.lower).toBe(0);
    expect(zeroCi.upper).toBeGreaterThan(0.1);
    expect(zeroCi.upper).toBeLessThan(0.25);

    const fullCi = computeWilsonCI(20, 20);
    expect(fullCi.upper).toBe(1);
    expect(fullCi.lower).toBeGreaterThan(0.75);
    expect(fullCi.lower).toBeLessThan(1);
  });

  it('clamps out-of-range k cleanly', () => {
    expect(computeWilsonCI(-5, 10).point).toBe(0);
    expect(computeWilsonCI(25, 10).point).toBe(1);
  });
});

describe('computeVerifierMetrics', () => {
  it('computes exact confusion counts and rates for fused mode at threshold 0.50', () => {
    const m = computeVerifierMetrics(FIXTURE_SAMPLES, 0.5, 'fused');
    expect(m.tp).toBe(4);
    expect(m.fp).toBe(0);
    expect(m.tn).toBe(4);
    expect(m.fn).toBe(0);
    expect(m.tpr).toBe(1);
    expect(m.fpr).toBe(0);
    expect(m.precision).toBe(1);
    expect(m.f1).toBe(1);
    expect(m.auroc).toBe(1);
  });

  it('shows fused AUROC strictly exceeds kinematics-only and vlm-only on complementary samples', () => {
    const kin = computeVerifierMetrics(FIXTURE_SAMPLES, 0.5, 'kinematics');
    const vlm = computeVerifierMetrics(FIXTURE_SAMPLES, 0.5, 'vlm');
    const fused = computeVerifierMetrics(FIXTURE_SAMPLES, 0.5, 'fused');
    expect(fused.auroc).toBeGreaterThan(kin.auroc);
    expect(fused.auroc).toBeGreaterThan(vlm.auroc);
  });

  it('satisfies monotonic TPR and FPR decrease as threshold rises', () => {
    const thresholds = [0.05, 0.25, 0.5, 0.75, 0.95];
    let prevTpr = 1;
    let prevFpr = 1;
    for (const t of thresholds) {
      const m = computeVerifierMetrics(FIXTURE_SAMPLES, t, 'kinematics');
      expect(m.tpr).toBeLessThanOrEqual(prevTpr + 1e-9);
      expect(m.fpr).toBeLessThanOrEqual(prevFpr + 1e-9);
      prevTpr = m.tpr;
      prevFpr = m.fpr;
    }
  });

  it('handles empty samples safely without NaN', () => {
    const m = computeVerifierMetrics([], 0.5, 'fused');
    expect(m.total).toBe(0);
    expect(m.tpr).toBe(0);
    expect(m.fpr).toBe(0);
    expect(m.f1).toBe(0);
    expect(m.auroc).toBe(0.5);
  });
});

describe('computeAdjudicationStats', () => {
  it('computes default accuracy, kappa, and 4x3 confusion matrix without overrides', () => {
    const stats = computeAdjudicationStats(FIXTURE_ADJUDICATION, {});
    expect(stats.total).toBe(4);
    expect(stats.overrideCount).toBe(0);
    expect(stats.decisiveCount).toBe(3);
    expect(stats.decisiveAgreed).toBe(2);
    expect(stats.agreementAccuracy).toBeCloseTo(2 / 3, 5);
    expect(stats.zarrHallucinationCount).toBe(1);
    expect(stats.dbHallucinationCount).toBe(2);
    expect(stats.confusionMatrix.zarr_right.db_right).toBe(1);
    expect(stats.confusionMatrix.both_ok.tie).toBe(1);
    // Exact Cohen's kappa for 3 decisive items: po = 2/3, row=(1,2,0), col=(2,1,0), pe = (1*2 + 2*1)/9 = 4/9 -> kappa = (2/3 - 4/9)/(5/9) = 2/5 = 0.4
    expect(stats.cohensKappa).toBeCloseTo(0.4, 5);
  });

  it('recomputes accuracy and reaches kappa=1.0 when overrides align decisive items', () => {
    const overrides: Record<string, AdjudicationLabel> = { a3: 'db_right' };
    const stats = computeAdjudicationStats(FIXTURE_ADJUDICATION, overrides);
    expect(stats.overrideCount).toBe(1);
    expect(stats.decisiveAgreed).toBe(3);
    expect(stats.agreementAccuracy).toBe(1);
    expect(stats.cohensKappa).toBeCloseTo(1.0, 5);
  });

  it('handles negative kappa when predictions are inverted', () => {
    const overrides: Record<string, AdjudicationLabel> = {
      a1: 'zarr_right',
      a2: 'db_right',
      a3: 'zarr_right',
    };
    const stats = computeAdjudicationStats(FIXTURE_ADJUDICATION, overrides);
    expect(stats.agreementAccuracy).toBe(0);
    expect(stats.cohensKappa).toBeLessThan(0);
  });
});

describe('scoreAndRankDpoPairs and exportDpoJsonl', () => {
  it('re-ranks pairs dynamically when emphasizing a single reward component', () => {
    const lateralityHeavy = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 0,
      laterality: 1,
      visibility: 0,
      semantic: 0,
      contract: 0,
    });
    expect(lateralityHeavy[0].pair.pairId).toBe('pair-laterality');
    expect(lateralityHeavy[0].margin).toBeCloseTo(1.0, 5);
    expect(lateralityHeavy[0].rank).toBe(1);

    const semanticHeavy = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 0,
      laterality: 0,
      visibility: 0,
      semantic: 1,
      contract: 0,
    });
    expect(semanticHeavy[0].pair.pairId).toBe('pair-semantic');
    expect(semanticHeavy[0].margin).toBeCloseTo(0.86, 5);
  });

  it('normalizes arbitrary positive weights cleanly and handles all-zero weights', () => {
    const w1 = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 0.2,
      laterality: 0.2,
      visibility: 0.2,
      semantic: 0.2,
      contract: 0.2,
    });
    const w2 = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 2,
      laterality: 2,
      visibility: 2,
      semantic: 2,
      contract: 2,
    });
    expect(w1[0].margin).toBeCloseTo(w2[0].margin, 6);

    const zeroW = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 0,
      laterality: 0,
      visibility: 0,
      semantic: 0,
      contract: 0,
    });
    expect(zeroW.every((p) => p.chosenReward === 0 && p.margin === 0)).toBe(true);
  });

  it('computes aggregate DPO statistics accurately', () => {
    const scored = scoreAndRankDpoPairs(FIXTURE_DPO_PAIRS, {
      boundary: 0.25,
      laterality: 0.25,
      visibility: 0.15,
      semantic: 0.25,
      contract: 0.1,
    });
    const agg = computeDpoAggregateStats(scored);
    expect(agg.totalPairs).toBe(3);
    expect(agg.chosenWinCount).toBe(3);
    expect(agg.chosenWinRate).toBe(1);
    expect(agg.meanMargin).toBeGreaterThan(0.2);
  });

  it('serializes valid JSONL with normalized weights and exact rank order', () => {
    const weights = {
      boundary: 0.5,
      laterality: 0.2,
      visibility: 0.1,
      semantic: 0.1,
      contract: 0.1,
    };
    const jsonl = exportDpoJsonl(FIXTURE_DPO_PAIRS, weights);
    const lines = jsonl.split('\n');
    expect(lines).toHaveLength(3);
    const first = JSON.parse(lines[0]);
    expect(first.rank).toBe(1);
    expect(first.pair_id).toBe('pair-boundary');
    expect(first.reward_margin).toBeCloseTo(0.425, 4);
    expect(first.grpo_weights_normalized.boundary).toBeCloseTo(0.5, 5);
  });
});
