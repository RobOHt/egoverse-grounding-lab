// Strict 1:1 TypeScript definitions matching SCHEMA.md

export interface SnappedWindowMetrics {
  windowSec: number;
  afterMedianPct: number;
  afterBoundarySpeedMs: number;
  afterTroughShare: number;
  afterHighVelShare: number;
  afterPeakSplitShare: number;
  medianShiftSec: number;
  meanShiftSec: number;
  afterCurveRawMs: number[];
  afterCurveNorm: number[];
}

export interface LinterRuleSummary {
  ruleId: string;
  name: string;
  category: 'visible_omission' | 'silent_substitution' | 'temporal_boundary' | 'contract_schema';
  caughtByUpstreamValidate: boolean;
  failedEpisodes: number;
  totalCheckedEpisodes: number;
  failedSpans: number;
  description: string;
}

export interface ConceptCategoryMetric {
  label: string;
  meckaErrorFreePct: number;
  astraErrorFreePct: number;
  meckaErrorPct: number;
}

export interface SummaryData {
  generatedAt: string;
  corpus: {
    totalEpisodes: number;
    annotatedEpisodes: number;
    emptyEpisodes: number;
    totalSpans: number;
    contiguousTransitions: number;
    currentTransitions: number;
    localMp4Matched: number;
    localMp4Annotated: number;
    explorerMatchedAnnotated: number;
    meckaDbAnnotatedShare: string;
  };
  boundaryInversion: {
    nWindows: number;
    nTransitions: number;
    wilcoxonP: number;
    wilcoxonPDisplay: string;
    beforeMedianPct: number;
    beforePeakRatio: number;
    beforeBoundarySpeedMs: number;
    beforeBaselineSpeedMs: number;
    beforeTroughShare: number;
    beforeHighVelShare: number;
    beforePeakSplitShare: number;
    quantization: {
      pct01s: number;
      pct033s: number;
      pct05s: number;
      pct10s: number;
    };
    offsetsSec: number[];
    beforeCurveRawMs: number[];
    beforeCurveNorm: number[];
    beforeDiffTextNorm: number[];
    beforeSameTextNorm: number[];
    snappedByWindow: Record<string, SnappedWindowMetrics>;
  };
  laterality: {
    totalSpans: number;
    explicitHandMentions: number;
    explicitHandPct: number;
    activeCurrentSpans: number;
    dominant2xCount: number;
    dominant2xPct: number;
    dominant3xCount: number;
    dominant3xPct: number;
    dominant5xCount: number;
    dominant5xPct: number;
    leftDominant2x: number;
    rightDominant2x: number;
    bimanualCount: number;
    ghostOovSpans: number;
    nearStaticSpans: number;
  };
  eosBug: {
    affectedAnnotatedEps: number;
    totalAnnotatedEps: number;
    unpaddedAffectedEps: number;
    unpaddedTotalEps: number;
    droppedCurrentFrames: number;
    totalCurrentAnnotatedFrames: number;
    droppedCurrentPct: number;
    paddedMonoZeroEosEps: number;
    totalMonoEps: number;
    interiorCaptionLeaks: number;
  };
  noActionAudit: {
    totalSpans: number;
    zeroIdleCount: number;
    over20cmPathCount: number;
    medianTipPathM: number;
    medianP90SpeedMs: number;
  };
  linterSummary: LinterRuleSummary[];
  vlmModel: {
    modelId: string;
    episodesScored: number;
    framesScored: number;
    device: string;
  };
  conceptContext: {
    meckaOverallPct: number;
    astraMaxOverallPct: number;
    productionTargetPct: number;
    categories: ConceptCategoryMetric[];
  };
}

export type EpisodeGeneration = 'current' | 'legacy' | 'mono';
export type EpisodeSubset = 'sample49' | 'freeform' | 'flagship' | 'mono';
export type EosBugStatus =
  | 'ok'
  | 'index_error_drop'
  | 'zero_padded_eos'
  | 'oob_legacy'
  | 'no_annotations';

export interface EpisodeRow {
  hash: string;
  shortHash: string;
  generation: EpisodeGeneration;
  subset: EpisodeSubset;
  activeInDb: boolean;
  totalFrames: number;
  arrayLength: number;
  durationSec: number;
  spanCount: number;
  coverage: number;
  trailingGapSec: number;
  hasLocalMp4: boolean;
  hasCaseDetail: boolean;
  taskLabel: string;
  placeholderHeadPose: boolean;
  eosBugStatus: EosBugStatus;
  droppedFramesIfUnpatched: number;
  maxOovFrac: number;
  highVelCutCount: number;
  peakSplitCount: number;
  dominant2xSpans: number;
  noActionActiveSpans: number;
  compoundSpans: number;
  linterFlags: string[];
  vlmMeanSim: number | null;
  dbZarrOverlap: number | null;
}

export type LateralityClass =
  | 'left_dominant'
  | 'right_dominant'
  | 'bimanual'
  | 'ghost_oov'
  | 'near_static';

export interface CaseSpan {
  index: number;
  text: string;
  startIdx: number;
  endIdx: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  snappedStartIdx: number;
  snappedEndIdx: number;
  snappedStartSec: number;
  snappedEndSec: number;
  leftTipPathM: number;
  rightTipPathM: number;
  lateralityClass: LateralityClass;
  lateralityRatio: number;
  enrichedCaption: string;
  leftOovFrac: number;
  rightOovFrac: number;
  strictIdleFrac: number;
  p90SpeedMs: number;
  boundarySpeedAtEndMs: number | null;
  snappedSpeedAtEndMs: number | null;
  flags: string[];
  vlmSpanMeanSim: number | null;
}

export interface CaseFrame {
  frameIdx: number;
  timeSec: number;
  label: string;
  role: 'context' | 'boundary_before' | 'boundary_after' | 'defect' | 'eos_bug';
  imageUrl: string;
  leftSpeedMs: number;
  rightSpeedMs: number;
  leftInView: number;
  rightInView: number;
  siglipZarrSim: number | null;
  siglipDbSim: number | null;
}

export type PrimaryDefectTag =
  | 'peak_velocity_cut'
  | 'false_no_action'
  | 'ghost_oov_hand'
  | 'zarr_hallucination'
  | 'db_hallucination'
  | 'direction_reversal'
  | 'eos_zero_padding'
  | 'slam_jump_in_span'
  | 'micro_motion_caveat'
  | 'truncated_span';

export type FailureClass =
  | 'visible_omission'
  | 'silent_substitution'
  | 'temporal_boundary'
  | 'loader_corruption'
  | 'caveat';

export interface CaseEpisode {
  hash: string;
  shortHash: string;
  title: string;
  primaryDefectTag: PrimaryDefectTag;
  failureClass: FailureClass;
  generation: 'current' | 'mono';
  subset: string;
  activeInDb: boolean;
  totalFrames: number;
  arrayLength: number;
  durationSec: number;
  meckaExplorerUrl: string;
  meckaVideoUrl: string | null;
  summary: string;
  dbTask: string | null;
  dbDescription: string | null;
  dbObjects: string[];
  zarrTaskDescription: string | null;
  visualGroundTruthVerdict: string;
  adjudicationGroundTruth: 'zarr_right' | 'db_right' | 'both_wrong' | 'both_ok' | 'not_applicable';
  vlmAdjudication: {
    modelId: string;
    zarrMeanSim: number | null;
    dbMeanSim: number | null;
    zarrAttrMeanSim: number | null;
    marginDbMinusZarr: number | null;
    vlmPick: 'db_right' | 'zarr_right' | 'tie' | 'not_scored';
    vlmCorrectVsVisualTruth: boolean | null;
    directionTest: {
      forwardPrompt: string;
      reversePrompt: string;
      forwardSim: number;
      reverseSim: number;
      delta: number;
      staticVlmBlind: boolean;
    } | null;
  };
  eosProbe: {
    status: 'index_error_drop' | 'zero_padded_eos' | 'ok';
    terminalSpanIdx: number;
    exclusiveEndIdx: number;
    unpatchedReadIdx: number;
    patchedReadIdx: number;
    unpatchedResult: string;
    patchedResult: string;
    interiorLeakExample: {
      boundaryFrame: number;
      spanText: string;
      unpatchedEosText: string;
      patchedEosText: string;
    } | null;
  };
  timelineSec: number[];
  leftSpeedCurveMs: number[];
  rightSpeedCurveMs: number[];
  maxSpeedCurveMs: number[];
  oovCurve: number[];
  vlmTimesSec: number[];
  vlmZarrCurve: number[];
  vlmDbCurve: number[];
  spans: CaseSpan[];
  frames: CaseFrame[];
}

export type DefectId =
  | 'false_no_action'
  | 'ghost_oov'
  | 'span_collapse'
  | 'wrong_hand'
  | 'boundary_shift'
  | 'wrong_object';

export interface VerifierSample {
  id: string;
  episodeHash: string;
  isDefect: boolean;
  kinScore: number;
  vlmScore: number;
  fusedScore: number;
  note: string;
}

export interface VerifierDefectRow {
  defectId: DefectId;
  label: string;
  taxonomy: 'visible_omission' | 'silent_substitution' | 'temporal_boundary';
  nPositives: number;
  nNegatives: number;
  kinematicsAuroc: number;
  vlmAuroc: number;
  fusedAuroc: number;
  kinematicsRecallAt5Fpr: number;
  vlmRecallAt5Fpr: number;
  fusedRecallAt5Fpr: number;
  whyModalitiesComplement: string;
  samples: VerifierSample[];
}

export type AdjudicationLabel = 'db_right' | 'zarr_right' | 'both_ok' | 'both_wrong';
export type VlmPickLabel = 'db_right' | 'zarr_right' | 'tie';

export interface AdjudicationItem {
  id: string;
  episodeHash: string;
  shortHash: string;
  dbTask: string;
  dbDescription: string;
  zarrCaptionsPreview: string;
  zarrAttrDescription: string;
  tokenOverlap: number;
  siglipDbSim: number;
  siglipZarrSim: number;
  siglipMargin: number;
  vlmPick: VlmPickLabel;
  visualAuditLabel: AdjudicationLabel;
  auditReason: string;
  frameUrl: string | null;
  hasDirectionTrap: boolean;
}

export interface BenchmarkData {
  modelId: string;
  seed: number;
  cleanPoolEpisodes: number;
  scoredMp4Episodes: number;
  overall: {
    kinematicsMacroAuroc: number;
    vlmMacroAuroc: number;
    fusedMacroAuroc: number;
    omissionFusedAuroc: number;
    silentSubFusedAuroc: number;
  };
  defects: VerifierDefectRow[];
  adjudicationItems: AdjudicationItem[];
  directionTrapSummary: {
    testedEpisodes: number;
    meanAbsDelta: number;
    correctDirectionCount: number;
    conclusion: string;
  };
}

export type DpoPairType =
  | 'boundary_snap'
  | 'laterality_enrichment'
  | 'hallucination_adjudication'
  | 'false_no_action_repair'
  | 'eos_goal_repair'
  | 'mono_substep_flag';

export interface RewardVector {
  boundary: number;
  laterality: number;
  visibility: number;
  semantic: number;
  contract: number;
}

export interface DpoCandidate {
  text: string;
  startIdx: number;
  endIdx: number;
  rewards: RewardVector;
}

export interface DpoPair {
  pairId: string;
  episodeHash: string;
  shortHash: string;
  pairType: DpoPairType;
  timeWindowSec: [number, number];
  frameUrl: string | null;
  promptSummary: string;
  chosen: DpoCandidate;
  rejected: DpoCandidate;
  rationale: string;
}

export interface DpoDataset {
  totalPairs: number;
  defaultWeights: RewardVector;
  byType: Record<string, number>;
  jsonlUrl: string;
  pairs: DpoPair[];
}

export interface PatchLiveProbe {
  episodeHash: string;
  generation: string;
  totalFrames: number;
  arrayLength: number;
  spanCount: number;
  bugMode:
    | 'IndexError -> silent frame drop'
    | 'Silent all-zero padded EOS goal'
    | 'Next-span EOS caption leak';
  unpatchedBehavior: string;
  patchedBehavior: string;
  framesRecovered: number;
}

export interface PatchData {
  repo: string;
  baseCommit: string;
  targetFile: string;
  patchFile: string;
  unifiedDiff: string;
  pytestSummary: {
    passed: number;
    failed: number;
    cases: Array<{
      name: string;
      status: 'passed';
      detail: string;
    }>;
  };
  liveProbes: PatchLiveProbe[];
}

export interface WorkbenchBundle {
  summary: SummaryData;
  episodes: EpisodeRow[];
  cases: CaseEpisode[];
  benchmark: BenchmarkData;
  dpo: DpoDataset;
  patch: PatchData;
}
