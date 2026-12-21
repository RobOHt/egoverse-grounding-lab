import { useMemo, useState } from 'react';
import { ArrowUpRight, Download, RotateCcw, SlidersHorizontal } from 'lucide-react';
import type {
  BenchmarkData,
  CaseEpisode,
  DefectId,
  DpoDataset,
  DpoPairType,
  RewardVector,
  VerifierDefectRow,
} from '../types/data';
import {
  type VerifierMode,
  computeDpoAggregateStats,
  computeVerifierMetrics,
  exportDpoJsonl,
  scoreAndRankDpoPairs,
  triggerTextDownload,
} from '../lib/groundingEngine';
import { fmtNum, fmtPct, fmtSigned, humanizeTag, resolveAssetUrl } from '../lib/format';
import { Badge, KeyframeImage, KpiCard, SectionHeader, SegmentedControl, type Tone } from './ui';

interface VerifierPostTrainTabProps {
  benchmark: BenchmarkData;
  dpo: DpoDataset;
  cases: CaseEpisode[];
  onInspectCase: (episodeHash: string) => void;
}

const REWARD_COMPONENTS: Array<{
  key: keyof RewardVector;
  label: string;
  color: string;
  desc: string;
}> = [
  { key: 'boundary', label: 'Boundary', color: '#0F766E', desc: 'Trough alignment & velocity drop' },
  { key: 'laterality', label: 'Laterality', color: '#1D4ED8', desc: 'Explicit 3D hand dominance match' },
  { key: 'visibility', label: 'Visibility', color: '#B45309', desc: 'In-view keypoints & no OOV ghost' },
  { key: 'semantic', label: 'Semantic', color: '#6D28D9', desc: 'SigLIP & visual object agreement' },
  { key: 'contract', label: 'Contract', color: '#C84B31', desc: 'Exclusive end_idx & schema integrity' },
];

const PAIR_TYPE_ORDER: Array<'all' | DpoPairType> = [
  'all',
  'boundary_snap',
  'laterality_enrichment',
  'hallucination_adjudication',
  'false_no_action_repair',
  'eos_goal_repair',
  'mono_substep_flag',
];

function pairTypeTone(pt: DpoPairType): Tone {
  switch (pt) {
    case 'boundary_snap':
      return 'teal';
    case 'laterality_enrichment':
      return 'cobalt';
    case 'hallucination_adjudication':
      return 'violet';
    case 'false_no_action_repair':
      return 'amber';
    case 'eos_goal_repair':
      return 'terracotta';
    case 'mono_substep_flag':
      return 'neutral';
  }
}

export function VerifierPostTrainTab({
  benchmark,
  dpo,
  cases,
  onInspectCase,
}: VerifierPostTrainTabProps) {
  const [selectedDefectId, setSelectedDefectId] = useState<DefectId>(
    benchmark.defects[0]?.defectId ?? 'false_no_action'
  );
  const [modality, setModality] = useState<VerifierMode>('fused');
  const [threshold, setThreshold] = useState<number>(0.5);

  const [weights, setWeights] = useState<RewardVector>(() => ({ ...dpo.defaultWeights }));
  const [pairTypeFilter, setPairTypeFilter] = useState<'all' | DpoPairType>('all');
  const [showAllPairs, setShowAllPairs] = useState<boolean>(false);

  const caseHashSet = useMemo(() => new Set(cases.map((c) => c.hash)), [cases]);

  const activeDefect: VerifierDefectRow | null = useMemo(
    () =>
      benchmark.defects.find((d) => d.defectId === selectedDefectId) ??
      benchmark.defects[0] ??
      null,
    [benchmark.defects, selectedDefectId]
  );

  // Compute live threshold metrics for all 3 modalities so ROC curve plots all 3 cleanly
  const kinMetrics = useMemo(
    () =>
      activeDefect
        ? computeVerifierMetrics(activeDefect.samples, threshold, 'kinematics')
        : null,
    [activeDefect, threshold]
  );
  const vlmMetrics = useMemo(
    () =>
      activeDefect ? computeVerifierMetrics(activeDefect.samples, threshold, 'vlm') : null,
    [activeDefect, threshold]
  );
  const fusedMetrics = useMemo(
    () =>
      activeDefect ? computeVerifierMetrics(activeDefect.samples, threshold, 'fused') : null,
    [activeDefect, threshold]
  );

  const activeMetrics =
    modality === 'kinematics' ? kinMetrics : modality === 'vlm' ? vlmMetrics : fusedMetrics;

  const omissionDefects = useMemo(
    () => benchmark.defects.filter((d) => d.taxonomy === 'visible_omission'),
    [benchmark.defects]
  );
  const silentAndBoundaryDefects = useMemo(
    () => benchmark.defects.filter((d) => d.taxonomy !== 'visible_omission'),
    [benchmark.defects]
  );

  // DPO scoring & filtering
  const filteredDpoPairs = useMemo(() => {
    if (pairTypeFilter === 'all') return dpo.pairs;
    return dpo.pairs.filter((p) => p.pairType === pairTypeFilter);
  }, [dpo.pairs, pairTypeFilter]);

  const scoredDpoPairs = useMemo(
    () => scoreAndRankDpoPairs(filteredDpoPairs, weights),
    [filteredDpoPairs, weights]
  );

  const dpoStats = useMemo(() => computeDpoAggregateStats(scoredDpoPairs), [scoredDpoPairs]);
  const visiblePairs = showAllPairs ? scoredDpoPairs : scoredDpoPairs.slice(0, 12);

  function handleDownloadJsonl() {
    const content = exportDpoJsonl(filteredDpoPairs, weights);
    const suffix = pairTypeFilter === 'all' ? 'all' : pairTypeFilter;
    triggerTextDownload(content, `egoverse_dpo_reweighted_${suffix}.jsonl`);
  }

  function applyWeightPreset(preset: 'default' | 'boundary' | 'laterality' | 'semantic') {
    switch (preset) {
      case 'default':
        setWeights({ ...dpo.defaultWeights });
        break;
      case 'boundary':
        setWeights({ boundary: 0.6, laterality: 0.1, visibility: 0.1, semantic: 0.1, contract: 0.1 });
        break;
      case 'laterality':
        setWeights({ boundary: 0.1, laterality: 0.6, visibility: 0.15, semantic: 0.1, contract: 0.05 });
        break;
      case 'semantic':
        setWeights({ boundary: 0.1, laterality: 0.1, visibility: 0.1, semantic: 0.6, contract: 0.1 });
        break;
    }
  }

  // ROC SVG helper
  const rocSize = 260;
  const rPadL = 38;
  const rPadB = 34;
  const rPadT = 14;
  const rPadR = 14;
  const rPlot = rocSize - rPadL - rPadR;
  const rPlotH = rocSize - rPadT - rPadB;
  const rx = (fpr: number) => rPadL + fpr * rPlot;
  const ry = (tpr: number) => rPadT + rPlotH - tpr * rPlotH;

  function rocPath(points: Array<{ fpr: number; tpr: number }>): string {
    return points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${rx(p.fpr).toFixed(1)},${ry(p.tpr).toFixed(1)}`)
      .join(' ');
  }

  function renderDefectGroup(title: string, badgeTone: Tone, rows: VerifierDefectRow[]) {
    return (
      <>
        <tr className="bg-[#FAF9F6] border-y border-[#E5E2DC]">
          <td colSpan={9} className="px-3 py-1.5">
            <Badge tone={badgeTone}>{title}</Badge>
          </td>
        </tr>
        {rows.map((row) => {
          const isSelected = activeDefect?.defectId === row.defectId;
          return (
            <tr
              key={row.defectId}
              onClick={() => setSelectedDefectId(row.defectId)}
              className={`cursor-pointer transition-colors ${
                isSelected ? 'bg-[#0F766E]/10' : 'hover:bg-[#FAF9F6]'
              }`}
            >
              <td className="px-3 py-2.5 font-medium text-[#141923] whitespace-nowrap">
                <div className="flex items-center gap-1.5">
                  <span
                    className={`w-2 h-2 rounded-full ${
                      isSelected ? 'bg-[#0F766E]' : 'bg-[#D0CCC4]'
                    }`}
                  />
                  <span>{row.label}</span>
                </div>
                <div className="lab-mono text-[10px] text-[#5A6270] pl-3.5">{row.defectId}</div>
              </td>
              <td className="px-3 py-2.5 text-right lab-mono text-[#5A6270] whitespace-nowrap">
                {row.nPositives} / {row.nNegatives}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono text-[#1D4ED8]">
                {fmtNum(row.kinematicsAuroc, 3)}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono text-[#6D28D9]">
                {fmtNum(row.vlmAuroc, 3)}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono font-semibold text-[#0F766E]">
                {fmtNum(row.fusedAuroc, 3)}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono text-[#1D4ED8]">
                {fmtPct(row.kinematicsRecallAt5Fpr, 1)}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono text-[#6D28D9]">
                {fmtPct(row.vlmRecallAt5Fpr, 1)}
              </td>
              <td className="px-3 py-2.5 text-right lab-mono font-semibold text-[#0F766E]">
                {fmtPct(row.fusedRecallAt5Fpr, 1)}
              </td>
              <td className="px-3 py-2.5 text-[11px] text-[#374151] max-w-[280px]">
                {row.whyModalitiesComplement}
              </td>
            </tr>
          );
        })}
      </>
    );
  }

  return (
    <div className="space-y-6">
      {/* Macro Benchmark Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <KpiCard
          tone="cobalt"
          label="Kinematics-Only Macro"
          value={fmtNum(benchmark.overall.kinematicsMacroAuroc, 3)}
          detail="AUROC across 6 defect classes"
          subdetail="Strong on motion/OOV, blind to wrong_object"
        />
        <KpiCard
          tone="violet"
          label="SigLIP-Only Macro"
          value={fmtNum(benchmark.overall.vlmMacroAuroc, 3)}
          detail="AUROC across 6 defect classes"
          subdetail={`Model: ${benchmark.modelId}`}
        />
        <KpiCard
          tone="teal"
          label="Fused Multimodal Macro"
          value={fmtNum(benchmark.overall.fusedMacroAuroc, 3)}
          detail="Combined 3D kinematics + SigLIP verifier"
          subdetail={`Clean pool: ${benchmark.cleanPoolEpisodes} eps | Seed ${benchmark.seed}`}
        />
        <KpiCard
          tone="amber"
          label="Visible Omission (Fused)"
          value={fmtNum(benchmark.overall.omissionFusedAuroc, 3)}
          detail="false_no_action, ghost_oov, span_collapse"
          subdetail="High-signal structural omissions"
        />
        <KpiCard
          tone="terracotta"
          label="Silent Sub / Boundary"
          value={fmtNum(benchmark.overall.silentSubFusedAuroc, 3)}
          detail="wrong_object, wrong_hand, boundary_shift"
          subdetail="Requires cross-modal fusion"
        />
      </section>

      {/* Part A: 6-Defect Verifier Matrix */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="BENCHMARK 01 / CROSS-MODAL VERIFIER"
          title="6-Defect Verifier Matrix: Kinematics-Only vs. SigLIP-Only vs. Fused"
          subtitle="Click any defect row to inspect its empirical ROC curve, live threshold confusion matrix, and per-sample scores in the Threshold Lab below."
        />

        <div className="overflow-x-auto border border-[#E5E2DC] rounded">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-[#F4F2EC] border-b border-[#E5E2DC] text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
                <th className="px-3 py-2">Defect Class</th>
                <th className="px-3 py-2 text-right">Pos / Neg</th>
                <th className="px-3 py-2 text-right">Kin AUROC</th>
                <th className="px-3 py-2 text-right">SigLIP AUROC</th>
                <th className="px-3 py-2 text-right">Fused AUROC</th>
                <th className="px-3 py-2 text-right">Kin R@5%</th>
                <th className="px-3 py-2 text-right">VLM R@5%</th>
                <th className="px-3 py-2 text-right">Fused R@5%</th>
                <th className="px-3 py-2">Why Modalities Complement</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECE9E2]">
              {renderDefectGroup('Visible Omission Defects', 'amber', omissionDefects)}
              {renderDefectGroup(
                'Silent Substitution & Temporal Boundary Defects',
                'terracotta',
                silentAndBoundaryDefects
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Part B: Interactive Verifier Threshold Lab */}
      {activeDefect && activeMetrics && kinMetrics && vlmMetrics && fusedMetrics && (
        <section className="lab-card p-5">
          <SectionHeader
            kicker="INTERACTIVE THRESHOLD LAB"
            title={`Operating Point Inspector: ${activeDefect.label}`}
            subtitle={activeDefect.whyModalitiesComplement}
            rightSlot={
              <SegmentedControl
                ariaLabel="Verifier modality"
                value={modality}
                onChange={setModality}
                options={[
                  { value: 'kinematics', label: 'Kinematics-Only' },
                  { value: 'vlm', label: 'SigLIP-Only' },
                  { value: 'fused', label: 'Fused' },
                ]}
              />
            }
          />

          {/* Defect Class Selector Pills + Threshold Slider */}
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 mb-4 bg-[#FAF9F6] border border-[#E5E2DC] rounded p-3">
            <div className="flex flex-wrap gap-1.5">
              {benchmark.defects.map((d) => (
                <button
                  key={d.defectId}
                  type="button"
                  onClick={() => setSelectedDefectId(d.defectId)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                    d.defectId === activeDefect.defectId
                      ? 'bg-[#141923] text-white border-[#141923]'
                      : 'bg-white text-[#5A6270] border-[#E5E2DC] hover:text-[#141923]'
                  }`}
                >
                  {d.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-3 shrink-0">
              <span className="text-xs font-semibold text-[#141923]">Threshold:</span>
              <input
                aria-label="Verifier decision threshold"
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-40 cursor-pointer"
              />
              <span className="lab-mono text-sm font-semibold text-[#0F766E] w-11 text-right">
                {threshold.toFixed(2)}
              </span>
            </div>
          </div>

          {/* ROC SVG + Live Confusion Matrix + Live Sample Table */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* ROC Plot */}
            <div className="lab-subcard p-3 lg:col-span-4 flex flex-col items-center justify-between">
              <div className="w-full flex items-center justify-between text-xs mb-1">
                <span className="font-semibold text-[#141923]">Empirical ROC Curve</span>
                <span className="lab-mono text-[11px] text-[#0F766E]">
                  AUROC {fmtNum(activeMetrics.auroc, 3)}
                </span>
              </div>
              <svg viewBox={`0 0 ${rocSize} ${rocSize}`} className="w-full max-w-[260px] h-auto">
                {/* Grid & diagonal */}
                <rect x={rPadL} y={rPadT} width={rPlot} height={rPlotH} fill="#FFFFFF" stroke="#D8D4CC" />
                {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                  <g key={v}>
                    <line x1={rPadL} x2={rPadL + rPlot} y1={ry(v)} y2={ry(v)} stroke="#ECE9E2" />
                    <line x1={rx(v)} x2={rx(v)} y1={rPadT} y2={rPadT + rPlotH} stroke="#ECE9E2" />
                    {v % 0.5 === 0 && (
                      <>
                        <text x={rPadL - 6} y={ry(v) + 3} textAnchor="end" className="fill-[#5A6270] text-[9px] lab-mono">
                          {v.toFixed(1)}
                        </text>
                        <text x={rx(v)} y={rPadT + rPlotH + 14} textAnchor="middle" className="fill-[#5A6270] text-[9px] lab-mono">
                          {v.toFixed(1)}
                        </text>
                      </>
                    )}
                  </g>
                ))}
                {/* 5% FPR reference vertical line */}
                <line
                  x1={rx(0.05)}
                  x2={rx(0.05)}
                  y1={rPadT}
                  y2={rPadT + rPlotH}
                  stroke="#C84B31"
                  strokeOpacity="0.45"
                  strokeDasharray="2 2"
                />
                <line
                  x1={rx(0)}
                  y1={ry(0)}
                  x2={rx(1)}
                  y2={ry(1)}
                  stroke="#9CA3AF"
                  strokeDasharray="4 4"
                />

                {/* 3 Modality ROC Curves */}
                <path
                  d={rocPath(kinMetrics.rocPoints)}
                  fill="none"
                  stroke="#1D4ED8"
                  strokeWidth={modality === 'kinematics' ? 2.4 : 1.3}
                  opacity={modality === 'kinematics' ? 1 : 0.45}
                />
                <path
                  d={rocPath(vlmMetrics.rocPoints)}
                  fill="none"
                  stroke="#6D28D9"
                  strokeWidth={modality === 'vlm' ? 2.4 : 1.3}
                  opacity={modality === 'vlm' ? 1 : 0.45}
                />
                <path
                  d={rocPath(fusedMetrics.rocPoints)}
                  fill="none"
                  stroke="#0F766E"
                  strokeWidth={modality === 'fused' ? 2.6 : 1.3}
                  opacity={modality === 'fused' ? 1 : 0.45}
                />

                {/* Operating point crosshair */}
                <circle
                  cx={rx(activeMetrics.fpr)}
                  cy={ry(activeMetrics.tpr)}
                  r="5"
                  fill={
                    modality === 'kinematics'
                      ? '#1D4ED8'
                      : modality === 'vlm'
                      ? '#6D28D9'
                      : '#0F766E'
                  }
                  stroke="#FFFFFF"
                  strokeWidth="1.8"
                />

                <text x={rPadL + rPlot / 2} y={rocSize - 4} textAnchor="middle" className="fill-[#5A6270] text-[10px]">
                  False Positive Rate
                </text>
                <text
                  x={11}
                  y={rPadT + rPlotH / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 11 ${rPadT + rPlotH / 2})`}
                  className="fill-[#5A6270] text-[10px]"
                >
                  True Positive Rate
                </text>
              </svg>

              <div className="flex flex-wrap justify-center gap-3 text-[11px] text-[#5A6270] mt-1">
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-0.5 bg-[#1D4ED8]" /> Kin
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-0.5 bg-[#6D28D9]" /> SigLIP
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2.5 h-0.5 bg-[#0F766E]" /> Fused
                </span>
              </div>
            </div>

            {/* Live Metrics + Confusion Matrix */}
            <div className="lg:col-span-3 space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <div className="lab-subcard p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-[#5A6270]">Recall (TPR)</div>
                  <div className="lab-mono text-lg font-semibold text-[#0F766E]">
                    {fmtPct(activeMetrics.tpr)}
                  </div>
                </div>
                <div className="lab-subcard p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-[#5A6270]">FPR</div>
                  <div className="lab-mono text-lg font-semibold text-[#C84B31]">
                    {fmtPct(activeMetrics.fpr)}
                  </div>
                </div>
                <div className="lab-subcard p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-[#5A6270]">Precision</div>
                  <div className="lab-mono text-lg font-semibold text-[#141923]">
                    {fmtPct(activeMetrics.precision)}
                  </div>
                </div>
                <div className="lab-subcard p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-[#5A6270]">F1 Score</div>
                  <div className="lab-mono text-lg font-semibold text-[#1D4ED8]">
                    {fmtNum(activeMetrics.f1, 3)}
                  </div>
                </div>
              </div>

              {/* 2x2 Confusion Counts */}
              <div className="lab-subcard p-3">
                <div className="text-[11px] font-semibold text-[#141923] mb-2">
                  Confusion Matrix (n={activeMetrics.total})
                </div>
                <div className="grid grid-cols-2 gap-2 text-center lab-mono text-xs">
                  <div className="rounded bg-[#0F766E]/12 border border-[#0F766E]/30 py-2">
                    <div className="text-[10px] text-[#0F5E58]">TP</div>
                    <div className="text-base font-semibold text-[#0F5E58]">{activeMetrics.tp}</div>
                  </div>
                  <div className="rounded bg-[#C84B31]/12 border border-[#C84B31]/30 py-2">
                    <div className="text-[10px] text-[#9E3520]">FP</div>
                    <div className="text-base font-semibold text-[#9E3520]">{activeMetrics.fp}</div>
                  </div>
                  <div className="rounded bg-[#B45309]/12 border border-[#B45309]/30 py-2">
                    <div className="text-[10px] text-[#92400E]">FN</div>
                    <div className="text-base font-semibold text-[#92400E]">{activeMetrics.fn}</div>
                  </div>
                  <div className="rounded bg-[#F4F2EC] border border-[#E5E2DC] py-2">
                    <div className="text-[10px] text-[#5A6270]">TN</div>
                    <div className="text-base font-semibold text-[#141923]">{activeMetrics.tn}</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Per-sample Scored Table */}
            <div className="lg:col-span-5 border border-[#E5E2DC] rounded overflow-hidden flex flex-col">
              <div className="bg-[#F4F2EC] px-3 py-2 border-b border-[#E5E2DC] flex items-center justify-between text-xs">
                <span className="font-semibold text-[#141923]">
                  Scored Evaluation Samples ({activeMetrics.scoredSamples.length})
                </span>
                <span className="lab-mono text-[11px] text-[#5A6270]">
                  Active mode: {modality}
                </span>
              </div>
              <div className="overflow-y-auto max-h-[290px]">
                <table className="w-full text-left border-collapse text-[11px]">
                  <thead className="sticky top-0 bg-[#FAF9F6] border-b border-[#E5E2DC] text-[#5A6270]">
                    <tr>
                      <th className="px-2.5 py-1.5">Sample</th>
                      <th className="px-2 py-1.5">Truth</th>
                      <th className="px-2 py-1.5 text-right">Kin</th>
                      <th className="px-2 py-1.5 text-right">VLM</th>
                      <th className="px-2 py-1.5 text-right">Fused</th>
                      <th className="px-2 py-1.5 text-center">Call</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#ECE9E2]">
                    {activeMetrics.scoredSamples.map(({ sample, outcome }) => {
                      const outTone: Tone =
                        outcome === 'TP'
                          ? 'teal'
                          : outcome === 'TN'
                          ? 'neutral'
                          : outcome === 'FP'
                          ? 'terracotta'
                          : 'amber';
                      return (
                        <tr key={sample.id} className="hover:bg-[#FAF9F6]">
                          <td className="px-2.5 py-1.5">
                            <div className="lab-mono font-medium text-[#141923]">
                              {sample.episodeHash.slice(0, 8)}
                            </div>
                            <div className="text-[10px] text-[#5A6270] truncate max-w-[160px]" title={sample.note}>
                              {sample.note}
                            </div>
                          </td>
                          <td className="px-2 py-1.5">
                            <Badge tone={sample.isDefect ? 'terracotta' : 'neutral'} className="text-[10px]">
                              {sample.isDefect ? 'Defect' : 'Clean'}
                            </Badge>
                          </td>
                          <td className="px-2 py-1.5 text-right lab-mono text-[#1D4ED8]">
                            {fmtNum(sample.kinScore, 2)}
                          </td>
                          <td className="px-2 py-1.5 text-right lab-mono text-[#6D28D9]">
                            {fmtNum(sample.vlmScore, 2)}
                          </td>
                          <td className="px-2 py-1.5 text-right lab-mono font-semibold text-[#0F766E]">
                            {fmtNum(sample.fusedScore, 2)}
                          </td>
                          <td className="px-2 py-1.5 text-center">
                            <Badge tone={outTone} className="lab-mono text-[10px]">
                              {outcome}
                            </Badge>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Part C: Interactive Post-Training DPO & GRPO Reward Workbench */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="POST-TRAINING / GRPO REWARD TUNER & DPO BUILDER"
          title="Live GRPO Reward Weighting & Preference Pair Export"
          subtitle="Adjust the 5 normalized GRPO reward weights to recompute R(chosen), R(rejected), and preference margins across real EgoVerse repair pairs, then export the re-weighted JSONL."
          rightSlot={
            <div className="flex flex-wrap items-center gap-2">
              {dpo.jsonlUrl && (
                <a
                  href={resolveAssetUrl(dpo.jsonlUrl)}
                  download
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-[#E5E2DC] bg-[#FAF9F6] text-xs font-medium text-[#374151] hover:bg-[#F4F2EC]"
                >
                  Static JSONL
                </a>
              )}
              <button
                type="button"
                onClick={handleDownloadJsonl}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#0F766E] text-white text-xs font-medium hover:bg-[#0D625B] cursor-pointer transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                Download DPO JSONL ({scoredDpoPairs.length})
              </button>
            </div>
          }
        />

        {/* 5 GRPO Sliders */}
        <div className="bg-[#FAF9F6] border border-[#E5E2DC] rounded p-4 mb-4">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#141923]">
              <SlidersHorizontal className="w-3.5 h-3.5 text-[#0F766E]" />
              <span>GRPO Reward Component Weights (auto-normalized to sum = 1.00)</span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  { id: 'default', label: 'Default' },
                  { id: 'boundary', label: 'Boundary Focus' },
                  { id: 'laterality', label: 'Laterality Focus' },
                  { id: 'semantic', label: 'Semantic Focus' },
                ] as const
              ).map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyWeightPreset(preset.id)}
                  className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded border border-[#E5E2DC] bg-white text-[#374151] hover:bg-[#F4F2EC] cursor-pointer"
                >
                  {preset.id === 'default' && <RotateCcw className="w-3 h-3" />}
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {REWARD_COMPONENTS.map((comp) => {
              const rawVal = weights[comp.key];
              const normVal = scoredDpoPairs[0]?.normalizedWeights[comp.key] ?? 0;
              return (
                <div key={comp.key} className="bg-white border border-[#E5E2DC] rounded p-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold flex items-center gap-1.5" style={{ color: comp.color }}>
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{ backgroundColor: comp.color }}
                      />
                      {comp.label}
                    </span>
                    <span className="lab-mono text-[11px] font-semibold text-[#141923]">
                      {fmtPct(normVal, 0)}
                    </span>
                  </div>
                  <input
                    aria-label={`${comp.label} reward weight`}
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={rawVal}
                    onChange={(e) =>
                      setWeights((prev) => ({
                        ...prev,
                        [comp.key]: Number(e.target.value),
                      }))
                    }
                    className="w-full mt-2 cursor-pointer"
                  />
                  <div className="text-[10px] text-[#5A6270] mt-1">{comp.desc}</div>
                </div>
              );
            })}
          </div>

          {/* Live DPO Aggregate Metrics */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 mt-3 pt-3 border-t border-[#E5E2DC] lab-mono text-xs">
            <div>
              <span className="text-[#5A6270] block text-[10px]">Active Pairs</span>
              <strong className="text-[#141923]">{dpoStats.totalPairs}</strong>
            </div>
            <div>
              <span className="text-[#5A6270] block text-[10px]">Chosen Win Rate</span>
              <strong className="text-[#0F766E]">{fmtPct(dpoStats.chosenWinRate, 1)}</strong>
            </div>
            <div>
              <span className="text-[#5A6270] block text-[10px]">Mean R(chosen)</span>
              <strong className="text-[#0F766E]">{fmtNum(dpoStats.meanChosenReward, 3)}</strong>
            </div>
            <div>
              <span className="text-[#5A6270] block text-[10px]">Mean R(rejected)</span>
              <strong className="text-[#C84B31]">{fmtNum(dpoStats.meanRejectedReward, 3)}</strong>
            </div>
            <div>
              <span className="text-[#5A6270] block text-[10px]">Mean / Med Margin</span>
              <strong className="text-[#1D4ED8]">
                {fmtSigned(dpoStats.meanMargin, 3)} / {fmtSigned(dpoStats.medianMargin, 3)}
              </strong>
            </div>
          </div>
        </div>

        {/* Pair Type Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5 mb-4">
          {PAIR_TYPE_ORDER.map((pt) => {
            const count =
              pt === 'all'
                ? dpo.pairs.length
                : dpo.pairs.filter((p) => p.pairType === pt).length;
            if (pt !== 'all' && count === 0) return null;
            return (
              <button
                key={pt}
                type="button"
                onClick={() => {
                  setPairTypeFilter(pt);
                  setShowAllPairs(false);
                }}
                className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                  pairTypeFilter === pt
                    ? 'bg-[#141923] text-white border-[#141923]'
                    : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC] hover:text-[#141923]'
                }`}
              >
                {pt === 'all' ? 'All Pairs' : humanizeTag(pt)} ({count})
              </button>
            );
          })}
        </div>

        {/* Ranked Preference Pair Cards */}
        <div className="space-y-3">
          {visiblePairs.map((item) => {
            const { pair } = item;
            const hasCase = caseHashSet.has(pair.episodeHash);
            return (
              <article
                key={pair.pairId}
                className="rounded border border-[#E5E2DC] bg-white p-3.5 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="lab-mono text-xs font-semibold px-1.5 py-0.5 rounded bg-[#141923] text-white">
                      #{item.rank}
                    </span>
                    <span className="lab-mono text-xs font-semibold text-[#141923]">
                      {pair.shortHash}
                    </span>
                    <Badge tone={pairTypeTone(pair.pairType)}>{humanizeTag(pair.pairType)}</Badge>
                    <span className="lab-mono text-[11px] text-[#5A6270]">
                      [{pair.timeWindowSec[0].toFixed(1)}s, {pair.timeWindowSec[1].toFixed(1)}s]
                    </span>
                    <span className="text-xs text-[#374151] font-medium">{pair.promptSummary}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge tone={item.margin > 0 ? 'teal' : 'terracotta'} className="lab-mono">
                      Margin dR: {fmtSigned(item.margin, 3)}
                    </Badge>
                    {hasCase && (
                      <button
                        type="button"
                        onClick={() => onInspectCase(pair.episodeHash)}
                        className="inline-flex items-center gap-0.5 text-[11px] font-medium text-[#0F766E] hover:underline cursor-pointer"
                      >
                        Timeline
                        <ArrowUpRight className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch">
                  {pair.frameUrl && (
                    <div className="lg:col-span-2">
                      <KeyframeImage
                        src={pair.frameUrl}
                        alt={pair.pairId}
                        className="w-full h-24 object-cover rounded border border-[#E5E2DC]"
                      />
                    </div>
                  )}

                  {/* Chosen vs Rejected */}
                  <div
                    className={`${
                      pair.frameUrl ? 'lg:col-span-5' : 'lg:col-span-6'
                    } rounded border border-[#0F766E]/35 bg-[#0F766E]/[0.04] p-2.5 flex flex-col justify-between gap-2`}
                  >
                    <div>
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold uppercase tracking-wider text-[#0F5E58]">
                          Chosen
                        </span>
                        <span className="lab-mono font-semibold text-[#0F5E58]">
                          R = {fmtNum(item.chosenReward, 3)} | fr {pair.chosen.startIdx}..{pair.chosen.endIdx}
                        </span>
                      </div>
                      <div className="text-xs font-medium text-[#141923] mt-1">
                        {pair.chosen.text}
                      </div>
                    </div>
                    <div className="grid grid-cols-5 gap-1 pt-1 border-t border-[#0F766E]/15">
                      {REWARD_COMPONENTS.map((comp) => (
                        <div key={comp.key} className="text-[10px]">
                          <div className="flex justify-between lab-mono text-[#5A6270]">
                            <span>{comp.label.slice(0, 3)}</span>
                            <span>{pair.chosen.rewards[comp.key].toFixed(2)}</span>
                          </div>
                          <div className="h-1.5 bg-[#E5E2DC] rounded-sm overflow-hidden mt-0.5">
                            <div
                              className="h-full"
                              style={{
                                width: `${Math.min(100, pair.chosen.rewards[comp.key] * 100)}%`,
                                backgroundColor: comp.color,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div
                    className={`${
                      pair.frameUrl ? 'lg:col-span-5' : 'lg:col-span-6'
                    } rounded border border-[#C84B31]/35 bg-[#C84B31]/[0.04] p-2.5 flex flex-col justify-between gap-2`}
                  >
                    <div>
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold uppercase tracking-wider text-[#9E3520]">
                          Rejected
                        </span>
                        <span className="lab-mono font-semibold text-[#9E3520]">
                          R = {fmtNum(item.rejectedReward, 3)} | fr {pair.rejected.startIdx}..{pair.rejected.endIdx}
                        </span>
                      </div>
                      <div className="text-xs font-medium text-[#141923] mt-1">
                        {pair.rejected.text}
                      </div>
                    </div>
                    <div className="grid grid-cols-5 gap-1 pt-1 border-t border-[#C84B31]/15">
                      {REWARD_COMPONENTS.map((comp) => (
                        <div key={comp.key} className="text-[10px]">
                          <div className="flex justify-between lab-mono text-[#5A6270]">
                            <span>{comp.label.slice(0, 3)}</span>
                            <span>{pair.rejected.rewards[comp.key].toFixed(2)}</span>
                          </div>
                          <div className="h-1.5 bg-[#E5E2DC] rounded-sm overflow-hidden mt-0.5">
                            <div
                              className="h-full"
                              style={{
                                width: `${Math.min(100, pair.rejected.rewards[comp.key] * 100)}%`,
                                backgroundColor: comp.color,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="text-[11px] text-[#5A6270] pt-1 border-t border-[#ECE9E2]">
                  <strong className="text-[#374151]">Rationale:</strong> {pair.rationale}
                </div>
              </article>
            );
          })}
        </div>

        {scoredDpoPairs.length > 12 && (
          <div className="mt-4 text-center">
            <button
              type="button"
              onClick={() => setShowAllPairs((v) => !v)}
              className="px-4 py-1.5 rounded border border-[#E5E2DC] bg-[#FAF9F6] text-xs font-medium text-[#141923] hover:bg-[#F4F2EC] cursor-pointer"
            >
              {showAllPairs
                ? 'Collapse to Top 12 Pairs'
                : `Show All ${scoredDpoPairs.length} Ranked Pairs`}
            </button>
          </div>
        )}
      </section>
    </div>
  );
}
