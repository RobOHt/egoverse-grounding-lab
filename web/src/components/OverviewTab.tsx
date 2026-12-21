import { useMemo, useState } from 'react';
import { ArrowUpRight, ChevronLeft, ChevronRight, Search, SlidersHorizontal } from 'lucide-react';
import type {
  CaseEpisode,
  EosBugStatus,
  EpisodeGeneration,
  EpisodeRow,
  EpisodeSubset,
  SnappedWindowMetrics,
  SummaryData,
} from '../types/data';
import { fmtInt, fmtNum, fmtPct, fmtPctAlready, fmtSec, humanizeTag } from '../lib/format';
import { Badge, KpiCard, SectionHeader, SegmentedControl, type Tone } from './ui';

interface OverviewTabProps {
  summary: SummaryData;
  episodes: EpisodeRow[];
  cases: CaseEpisode[];
  onInspectCase: (episodeHash: string) => void;
}

type SortKey =
  | 'shortHash'
  | 'durationSec'
  | 'spanCount'
  | 'highVelCutCount'
  | 'droppedFramesIfUnpatched'
  | 'maxOovFrac'
  | 'vlmMeanSim';

const PAGE_SIZE = 25;

function eosTone(status: EosBugStatus): Tone {
  switch (status) {
    case 'index_error_drop':
      return 'terracotta';
    case 'zero_padded_eos':
      return 'amber';
    case 'oob_legacy':
      return 'violet';
    case 'ok':
      return 'teal';
    case 'no_annotations':
      return 'neutral';
  }
}

export function OverviewTab({ summary, episodes, cases, onInspectCase }: OverviewTabProps) {
  const { corpus, boundaryInversion, laterality, eosBug, noActionAudit, conceptContext } = summary;

  // Build sorted list of available snap window keys from summary.json
  const snapWindowEntries = useMemo(() => {
    const entries = Object.entries(boundaryInversion.snappedByWindow).map(([key, metrics]) => ({
      key,
      metrics,
    }));
    entries.sort((a, b) => a.metrics.windowSec - b.metrics.windowSec);
    return entries;
  }, [boundaryInversion.snappedByWindow]);

  const defaultSnapKey = useMemo(() => {
    const halfSec = snapWindowEntries.find((e) => Math.abs(e.metrics.windowSec - 0.5) < 1e-6);
    return halfSec?.key ?? snapWindowEntries[0]?.key ?? '';
  }, [snapWindowEntries]);

  const [selectedSnapKey, setSelectedSnapKey] = useState<string>(defaultSnapKey);
  const [curveMode, setCurveMode] = useState<'norm' | 'raw'>('norm');
  const [showDiffSame, setShowDiffSame] = useState<boolean>(true);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const activeSnap: SnappedWindowMetrics | null =
    boundaryInversion.snappedByWindow[selectedSnapKey] ?? snapWindowEntries[0]?.metrics ?? null;

  // Case hash lookup for jump-to-timeline
  const caseHashSet = useMemo(() => new Set(cases.map((c) => c.hash)), [cases]);

  // Audit table filter state
  const [searchQuery, setSearchQuery] = useState('');
  const [genFilter, setGenFilter] = useState<'all' | EpisodeGeneration>('all');
  const [subsetFilter, setSubsetFilter] = useState<'all' | EpisodeSubset>('all');
  const [dbFilter, setDbFilter] = useState<'all' | 'active' | 'inactive'>('all');
  const [eosFilter, setEosFilter] = useState<'all' | EosBugStatus>('all');
  const [flagFilter, setFlagFilter] = useState<string>('all');
  const [onlyFeatured, setOnlyFeatured] = useState<boolean>(false);
  const [sortKey, setSortKey] = useState<SortKey>('highVelCutCount');
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [page, setPage] = useState<number>(1);

  const allFlags = useMemo(() => {
    const set = new Set<string>();
    for (const ep of episodes) {
      for (const f of ep.linterFlags) set.add(f);
    }
    return Array.from(set).sort();
  }, [episodes]);

  const filteredEpisodes = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = episodes.filter((ep) => {
      if (genFilter !== 'all' && ep.generation !== genFilter) return false;
      if (subsetFilter !== 'all' && ep.subset !== subsetFilter) return false;
      if (dbFilter === 'active' && !ep.activeInDb) return false;
      if (dbFilter === 'inactive' && ep.activeInDb) return false;
      if (eosFilter !== 'all' && ep.eosBugStatus !== eosFilter) return false;
      if (flagFilter !== 'all' && !ep.linterFlags.includes(flagFilter)) return false;
      if (onlyFeatured && !ep.hasCaseDetail && !caseHashSet.has(ep.hash)) return false;
      if (q) {
        const hay = `${ep.hash} ${ep.shortHash} ${ep.taskLabel} ${ep.linterFlags.join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === 'string' && typeof bv === 'string') {
        return sortDesc ? bv.localeCompare(av) : av.localeCompare(bv);
      }
      const an = typeof av === 'number' ? av : -Infinity;
      const bn = typeof bv === 'number' ? bv : -Infinity;
      return sortDesc ? bn - an : an - bn;
    });

    return list;
  }, [
    episodes,
    searchQuery,
    genFilter,
    subsetFilter,
    dbFilter,
    eosFilter,
    flagFilter,
    onlyFeatured,
    caseHashSet,
    sortKey,
    sortDesc,
  ]);

  const totalPages = Math.max(1, Math.ceil(filteredEpisodes.length / PAGE_SIZE));
  const clampedPage = Math.min(page, totalPages);
  const pageRows = filteredEpisodes.slice((clampedPage - 1) * PAGE_SIZE, clampedPage * PAGE_SIZE);

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDesc((d) => !d);
    } else {
      setSortKey(key);
      setSortDesc(true);
    }
    setPage(1);
  }

  // Event-triggered velocity inversion chart geometry
  const chartW = 760;
  const chartH = 300;
  const padL = 56;
  const padR = 24;
  const padT = 20;
  const padB = 42;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const offsets = boundaryInversion.offsetsSec;
  const beforeVals =
    curveMode === 'norm' ? boundaryInversion.beforeCurveNorm : boundaryInversion.beforeCurveRawMs;
  const afterVals = activeSnap
    ? curveMode === 'norm'
      ? activeSnap.afterCurveNorm
      : activeSnap.afterCurveRawMs
    : [];
  const diffVals = curveMode === 'norm' ? boundaryInversion.beforeDiffTextNorm : [];
  const sameVals = curveMode === 'norm' ? boundaryInversion.beforeSameTextNorm : [];

  const minX = offsets.length > 0 ? offsets[0] : -3;
  const maxX = offsets.length > 0 ? offsets[offsets.length - 1] : 3;

  const allY = [
    ...beforeVals,
    ...afterVals,
    ...(showDiffSame && curveMode === 'norm' ? [...diffVals, ...sameVals] : []),
  ];
  const minY = curveMode === 'norm' ? Math.min(0.4, ...allY) : 0;
  const maxY = Math.max(curveMode === 'norm' ? 1.55 : 0.22, ...allY) * 1.06;

  const xScale = (t: number) =>
    padL + ((t - minX) / Math.max(1e-6, maxX - minX)) * plotW;
  const yScale = (v: number) =>
    padT + plotH - ((v - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  function makePath(xs: number[], ys: number[]): string {
    const n = Math.min(xs.length, ys.length);
    if (n === 0) return '';
    return Array.from({ length: n }, (_, i) => {
      const cmd = i === 0 ? 'M' : 'L';
      return `${cmd}${xScale(xs[i]).toFixed(1)},${yScale(ys[i]).toFixed(1)}`;
    }).join(' ');
  }

  const yTicks = useMemo(() => {
    const count = 5;
    return Array.from({ length: count }, (_, i) => minY + ((maxY - minY) * i) / (count - 1));
  }, [minY, maxY]);

  const xTicks = [-3, -2, -1, 0, 1, 2, 3];

  // Laterality distribution bars
  const latTotal = Math.max(1, laterality.activeCurrentSpans);
  const lateralitySlices = [
    {
      label: 'Right-hand dominant (>=2x)',
      count: laterality.rightDominant2x,
      pct: laterality.rightDominant2x / latTotal,
      color: '#B45309',
    },
    {
      label: 'Left-hand dominant (>=2x)',
      count: laterality.leftDominant2x,
      pct: laterality.leftDominant2x / latTotal,
      color: '#1D4ED8',
    },
    {
      label: 'Bimanual (<2x ratio)',
      count: laterality.bimanualCount,
      pct: laterality.bimanualCount / latTotal,
      color: '#0F766E',
    },
    {
      label: 'Ghost OOV hand spans',
      count: laterality.ghostOovSpans,
      pct: laterality.ghostOovSpans / latTotal,
      color: '#C84B31',
    },
    {
      label: 'Near-static spans',
      count: laterality.nearStaticSpans,
      pct: laterality.nearStaticSpans / latTotal,
      color: '#6B7280',
    },
  ];

  const zeroIndex = offsets.findIndex((t) => Math.abs(t) < 1e-6);
  const inspectIdx = hoverIdx ?? (zeroIndex >= 0 ? zeroIndex : null);

  return (
    <div className="space-y-6">
      {/* 4-KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        <KpiCard
          tone="cobalt"
          label="Mecka Corpus Audited"
          value={`${fmtInt(corpus.totalEpisodes)} episodes`}
          detail={`${fmtInt(corpus.totalSpans)} spans across ${fmtInt(corpus.annotatedEpisodes)} annotated episodes (${fmtInt(corpus.emptyEpisodes)} empty)`}
          subdetail={`${fmtInt(corpus.currentTransitions)} current cuts | Mecka DB: ${corpus.meckaDbAnnotatedShare}`}
        />
        <KpiCard
          tone="terracotta"
          label="Peak-Velocity Cut Inversion"
          value={`${fmtNum(boundaryInversion.beforePeakRatio, 2)}x spike`}
          detail={`Boundary speed peaks at dt = 0.0s (Wilcoxon p = ${boundaryInversion.wilcoxonPDisplay})`}
          subdetail={`Median pct: ${fmtPct(boundaryInversion.beforeMedianPct)} | High-vel cuts: ${fmtPct(boundaryInversion.beforeHighVelShare)}`}
        />
        <KpiCard
          tone="amber"
          label="Bimanual Laterality Vacuum"
          value={`${fmtPct(laterality.explicitHandPct, 2)} labeled`}
          detail={`${fmtInt(laterality.explicitHandMentions)}/${fmtInt(laterality.totalSpans)} spans name a hand vs ${fmtPct(laterality.dominant2xPct)} >=2x single-hand`}
          subdetail={`${fmtInt(laterality.leftDominant2x)} L / ${fmtInt(laterality.rightDominant2x)} R dominant | ${fmtInt(laterality.ghostOovSpans)} ghost OOV`}
        />
        <KpiCard
          tone="teal"
          label="Zarr EOS Loader Corruption"
          value={`${fmtPct(eosBug.droppedCurrentPct)} dropped`}
          detail={`${fmtInt(eosBug.droppedCurrentFrames)}/${fmtInt(eosBug.totalCurrentAnnotatedFrames)} current frames lost to off-by-one IndexError`}
          subdetail={`${fmtInt(eosBug.paddedMonoZeroEosEps)}/${fmtInt(eosBug.totalMonoEps)} zero-padded mono EOS | ${fmtInt(eosBug.interiorCaptionLeaks)} caption leaks`}
        />
      </section>

      {/* Chart 1: Event-Triggered Boundary Velocity Inversion */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="FINDING 01 / KINEMATIC BOUNDARY ALIGNMENT"
          title="Event-Triggered Boundary Velocity Inversion (-3.0s to +3.0s)"
          subtitle={`Aligned across ${fmtInt(boundaryInversion.nWindows)} contiguous transition windows (${fmtInt(boundaryInversion.nTransitions)} current transitions). Human cuts sit at peak 3D wrist velocity instead of motion troughs; local kinematic snapping restores trough alignment.`}
          rightSlot={
            <div className="flex flex-wrap items-center gap-2">
              <SegmentedControl
                ariaLabel="Velocity normalization mode"
                value={curveMode}
                onChange={setCurveMode}
                options={[
                  { value: 'norm', label: 'Normalized (x baseline)' },
                  { value: 'raw', label: 'Raw Speed (m/s)' },
                ]}
              />
              {curveMode === 'norm' && (
                <button
                  type="button"
                  onClick={() => setShowDiffSame((v) => !v)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                    showDiffSame
                      ? 'bg-[#1D4ED8]/10 text-[#1E40AF] border-[#1D4ED8]/30'
                      : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC]'
                  }`}
                >
                  {showDiffSame ? 'Hide Diff/Same Split' : 'Show Diff/Same Split'}
                </button>
              )}
            </div>
          }
        />

        {/* Snap Window Selector + Hover Readout */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4 bg-[#FAF9F6] border border-[#E5E2DC] rounded px-3.5 py-2.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="text-xs font-semibold text-[#141923]">Snap Window:</span>
            <SegmentedControl
              ariaLabel="Kinematic snap window"
              value={selectedSnapKey}
              onChange={setSelectedSnapKey}
              options={snapWindowEntries.map((e) => ({
                value: e.key,
                label: `${e.metrics.windowSec}s`,
              }))}
            />
          </div>
          {inspectIdx !== null && offsets[inspectIdx] !== undefined && (
            <div className="flex flex-wrap items-center gap-3 lab-mono text-xs">
              <span className="text-[#5A6270]">
                dt = <strong className="text-[#141923]">{offsets[inspectIdx] >= 0 ? '+' : ''}{offsets[inspectIdx].toFixed(1)}s</strong>
              </span>
              <span className="text-[#C84B31]">
                Before: <strong>{curveMode === 'norm' ? `${fmtNum(beforeVals[inspectIdx], 2)}x` : `${fmtNum(beforeVals[inspectIdx], 3)} m/s`}</strong>
              </span>
              {afterVals[inspectIdx] !== undefined && (
                <span className="text-[#0F766E]">
                  After ({activeSnap?.windowSec}s):{' '}
                  <strong>
                    {curveMode === 'norm'
                      ? `${fmtNum(afterVals[inspectIdx], 2)}x`
                      : `${fmtNum(afterVals[inspectIdx], 3)} m/s`}
                  </strong>
                </span>
              )}
            </div>
          )}
        </div>

        {/* SVG Plot */}
        <div className="w-full overflow-x-auto">
          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full h-auto min-w-[540px] select-none"
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              if (offsets.length === 0) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * chartW;
              const t = minX + ((relX - padL) / plotW) * (maxX - minX);
              let best = 0;
              let bestDist = Infinity;
              for (let i = 0; i < offsets.length; i++) {
                const d = Math.abs(offsets[i] - t);
                if (d < bestDist) {
                  bestDist = d;
                  best = i;
                }
              }
              setHoverIdx(best);
            }}
          >
            {/* Horizontal grid lines */}
            {yTicks.map((val, i) => {
              const y = yScale(val);
              return (
                <g key={i}>
                  <line x1={padL} x2={chartW - padR} y1={y} y2={y} stroke="#ECE9E2" strokeWidth="1" />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-[#5A6270] text-[10px] lab-mono"
                  >
                    {curveMode === 'norm' ? `${val.toFixed(2)}x` : `${val.toFixed(2)}`}
                  </text>
                </g>
              );
            })}

            {/* Reference 1.0x baseline in normalized mode */}
            {curveMode === 'norm' && minY <= 1.0 && maxY >= 1.0 && (
              <line
                x1={padL}
                x2={chartW - padR}
                y1={yScale(1.0)}
                y2={yScale(1.0)}
                stroke="#9CA3AF"
                strokeWidth="1"
                strokeDasharray="4 4"
              />
            )}

            {/* Vertical dt = 0.0s cut line */}
            <line
              x1={xScale(0)}
              x2={xScale(0)}
              y1={padT}
              y2={padT + plotH}
              stroke="#141923"
              strokeOpacity="0.35"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />
            <text
              x={xScale(0) + 5}
              y={padT + 12}
              className="fill-[#141923] text-[10px] lab-mono font-medium"
            >
              dt = 0.0s (cut)
            </text>

            {/* X-axis ticks */}
            {xTicks.map((t) => (
              <g key={t}>
                <line
                  x1={xScale(t)}
                  x2={xScale(t)}
                  y1={padT + plotH}
                  y2={padT + plotH + 5}
                  stroke="#9CA3AF"
                />
                <text
                  x={xScale(t)}
                  y={padT + plotH + 18}
                  textAnchor="middle"
                  className="fill-[#5A6270] text-[10px] lab-mono"
                >
                  {t > 0 ? `+${t.toFixed(1)}s` : `${t.toFixed(1)}s`}
                </text>
              </g>
            ))}

            {/* Axis borders */}
            <line x1={padL} x2={chartW - padR} y1={padT + plotH} y2={padT + plotH} stroke="#CFCBC2" />
            <line x1={padL} x2={padL} y1={padT} y2={padT + plotH} stroke="#CFCBC2" />

            {/* Y-axis label */}
            <text
              x={15}
              y={padT + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 15 ${padT + plotH / 2})`}
              className="fill-[#5A6270] text-[10px] font-medium"
            >
              {curveMode === 'norm' ? 'Relative Speed (x baseline)' : 'Max 3D Wrist Speed (m/s)'}
            </text>
            <text
              x={padL + plotW / 2}
              y={chartH - 6}
              textAnchor="middle"
              className="fill-[#5A6270] text-[10px] font-medium"
            >
              Offset from Annotation Span Boundary (seconds)
            </text>

            {/* Optional Diff-text / Same-text curves */}
            {curveMode === 'norm' && showDiffSame && diffVals.length > 0 && (
              <path
                d={makePath(offsets, diffVals)}
                fill="none"
                stroke="#1D4ED8"
                strokeWidth="1.5"
                strokeDasharray="5 3"
                opacity="0.7"
              />
            )}
            {curveMode === 'norm' && showDiffSame && sameVals.length > 0 && (
              <path
                d={makePath(offsets, sameVals)}
                fill="none"
                stroke="#B45309"
                strokeWidth="1.5"
                strokeDasharray="2 3"
                opacity="0.75"
              />
            )}

            {/* BEFORE curve (Terracotta) */}
            {beforeVals.length > 0 && (
              <path
                d={makePath(offsets, beforeVals)}
                fill="none"
                stroke="#C84B31"
                strokeWidth="2.4"
              />
            )}

            {/* AFTER snapped curve (Teal) */}
            {afterVals.length > 0 && (
              <path
                d={makePath(offsets, afterVals)}
                fill="none"
                stroke="#0F766E"
                strokeWidth="2.4"
              />
            )}

            {/* Hover crosshair and dots */}
            {inspectIdx !== null && offsets[inspectIdx] !== undefined && (
              <g>
                <line
                  x1={xScale(offsets[inspectIdx])}
                  x2={xScale(offsets[inspectIdx])}
                  y1={padT}
                  y2={padT + plotH}
                  stroke="#141923"
                  strokeOpacity="0.2"
                  strokeWidth="1"
                />
                {beforeVals[inspectIdx] !== undefined && (
                  <circle
                    cx={xScale(offsets[inspectIdx])}
                    cy={yScale(beforeVals[inspectIdx])}
                    r="4"
                    fill="#C84B31"
                    stroke="#FFFFFF"
                    strokeWidth="1.5"
                  />
                )}
                {afterVals[inspectIdx] !== undefined && (
                  <circle
                    cx={xScale(offsets[inspectIdx])}
                    cy={yScale(afterVals[inspectIdx])}
                    r="4"
                    fill="#0F766E"
                    stroke="#FFFFFF"
                    strokeWidth="1.5"
                  />
                )}
              </g>
            )}
          </svg>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs text-[#5A6270] mt-2 pb-3 border-b border-[#E5E2DC]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 bg-[#C84B31] inline-block" />
            Original Zarr boundaries (BEFORE)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-4 h-0.5 bg-[#0F766E] inline-block" />
            Snapped boundaries (AFTER, +/-{activeSnap?.windowSec ?? 0.5}s)
          </span>
          {curveMode === 'norm' && showDiffSame && (
            <>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-4 h-0.5 border-t-2 border-dashed border-[#1D4ED8] inline-block" />
                Different-text transition
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-4 h-0.5 border-t-2 border-dotted border-[#B45309] inline-block" />
                Same-text transition
              </span>
            </>
          )}
        </div>

        {/* Live Before -> After Metrics Strip */}
        {activeSnap && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 mt-3.5">
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">Median Boundary Speed</div>
              <div className="lab-mono text-xs font-semibold mt-0.5">
                <span className="text-[#C84B31]">{fmtNum(boundaryInversion.beforeBoundarySpeedMs, 3)}</span>
                <span className="text-[#5A6270] mx-1">-&gt;</span>
                <span className="text-[#0F766E]">{fmtNum(activeSnap.afterBoundarySpeedMs, 3)} m/s</span>
              </div>
            </div>
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">Speed Percentile</div>
              <div className="lab-mono text-xs font-semibold mt-0.5">
                <span className="text-[#C84B31]">{fmtPct(boundaryInversion.beforeMedianPct)}</span>
                <span className="text-[#5A6270] mx-1">-&gt;</span>
                <span className="text-[#0F766E]">{fmtPct(activeSnap.afterMedianPct)}</span>
              </div>
            </div>
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">Trough Share (&lt;=p25)</div>
              <div className="lab-mono text-xs font-semibold mt-0.5">
                <span className="text-[#C84B31]">{fmtPct(boundaryInversion.beforeTroughShare)}</span>
                <span className="text-[#5A6270] mx-1">-&gt;</span>
                <span className="text-[#0F766E]">{fmtPct(activeSnap.afterTroughShare)}</span>
              </div>
            </div>
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">High-Vel Cut Share</div>
              <div className="lab-mono text-xs font-semibold mt-0.5">
                <span className="text-[#C84B31]">{fmtPct(boundaryInversion.beforeHighVelShare)}</span>
                <span className="text-[#5A6270] mx-1">-&gt;</span>
                <span className="text-[#0F766E]">{fmtPct(activeSnap.afterHighVelShare)}</span>
              </div>
            </div>
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">Peak-Split Share</div>
              <div className="lab-mono text-xs font-semibold mt-0.5">
                <span className="text-[#C84B31]">{fmtPct(boundaryInversion.beforePeakSplitShare)}</span>
                <span className="text-[#5A6270] mx-1">-&gt;</span>
                <span className="text-[#0F766E]">{fmtPct(activeSnap.afterPeakSplitShare)}</span>
              </div>
            </div>
            <div className="lab-subcard px-3 py-2">
              <div className="text-[11px] text-[#5A6270]">Shift / UI Quantization</div>
              <div className="lab-mono text-xs font-semibold text-[#141923] mt-0.5">
                med {fmtSec(activeSnap.medianShiftSec, 2)} (mean {fmtSec(activeSnap.meanShiftSec, 2)})
              </div>
              <div className="lab-mono text-[10px] text-[#5A6270]">
                0.1s grid: {fmtPct(boundaryInversion.quantization.pct01s, 0)} | 1.0s: {fmtPct(boundaryInversion.quantization.pct10s, 0)}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Chart 2: Concept x Mecka Error Profile + Bimanual Laterality Vacuum */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Left: Concept x Mecka Benchmark */}
        <div className="lab-card p-5">
          <SectionHeader
            kicker="FINDING 02 / EXTERNAL BENCHMARK CONTEXT"
            title="Concept x Mecka Error-Free Rate vs. Production Target"
            subtitle={`Mecka reaches ${fmtPctAlready(conceptContext.meckaOverallPct)} overall vs GPT-6 Astra ${fmtPctAlready(conceptContext.astraMaxOverallPct)}, still below the ${fmtPctAlready(conceptContext.productionTargetPct)} production bar.`}
          />

          <div className="space-y-3 mt-2">
            {conceptContext.categories.map((cat) => {
              const targetLeft = `${Math.min(100, conceptContext.productionTargetPct)}%`;
              return (
                <div key={cat.label} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[#141923]">{cat.label}</span>
                    <span className="lab-mono text-[11px] text-[#5A6270]">
                      Mecka <strong className="text-[#1D4ED8]">{fmtPctAlready(cat.meckaErrorFreePct)}</strong> | Astra{' '}
                      <strong className="text-[#B45309]">{fmtPctAlready(cat.astraErrorFreePct)}</strong> | Err{' '}
                      <span className="text-[#C84B31]">{fmtPctAlready(cat.meckaErrorPct)}</span>
                    </span>
                  </div>
                  <div className="relative h-5 bg-[#F4F2EC] rounded border border-[#E5E2DC] overflow-hidden">
                    <div
                      className="absolute top-0 left-0 h-2.5 bg-[#1D4ED8]"
                      style={{ width: `${Math.min(100, Math.max(0, cat.meckaErrorFreePct))}%` }}
                    />
                    <div
                      className="absolute bottom-0 left-0 h-2 bg-[#B45309]/80"
                      style={{ width: `${Math.min(100, Math.max(0, cat.astraErrorFreePct))}%` }}
                    />
                    <div
                      className="absolute top-0 bottom-0 w-px border-l border-dashed border-[#0F766E]"
                      style={{ left: targetLeft }}
                      title={`Production target: ${conceptContext.productionTargetPct}%`}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-4 mt-4 pt-3 border-t border-[#E5E2DC] text-[11px] text-[#5A6270]">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#1D4ED8]" />
              Mecka human-verified ({fmtPctAlready(conceptContext.meckaOverallPct)})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#B45309]/80" />
              GPT-6 Astra baseline ({fmtPctAlready(conceptContext.astraMaxOverallPct)})
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0 border-t border-dashed border-[#0F766E]" />
              Production target ({fmtPctAlready(conceptContext.productionTargetPct)})
            </span>
          </div>
        </div>

        {/* Right: Bimanual Laterality Vacuum & no_action Audit */}
        <div className="lab-card p-5 flex flex-col justify-between">
          <div>
            <SectionHeader
              kicker="FINDING 03 / HANDEDNESS & OMISSION DEFICIT"
              title="Bimanual Laterality Vacuum & False no_action Spans"
              subtitle={`Only ${fmtInt(laterality.explicitHandMentions)} of ${fmtInt(laterality.totalSpans)} spans (${fmtPct(laterality.explicitHandPct, 2)}) state left or right hand, yet ${fmtPct(laterality.dominant2xPct)} of active spans exhibit >=2x single-hand 3D motion dominance.`}
            />

            {/* Dominance escalation pills */}
            <div className="grid grid-cols-3 gap-2 mb-4">
              <div className="lab-subcard px-3 py-2">
                <div className="text-[11px] text-[#5A6270]">&gt;=2x Dominance</div>
                <div className="lab-mono text-base font-semibold text-[#141923]">
                  {fmtPct(laterality.dominant2xPct)}
                </div>
                <div className="lab-mono text-[11px] text-[#5A6270]">
                  {fmtInt(laterality.dominant2xCount)} spans
                </div>
              </div>
              <div className="lab-subcard px-3 py-2">
                <div className="text-[11px] text-[#5A6270]">&gt;=3x Dominance</div>
                <div className="lab-mono text-base font-semibold text-[#141923]">
                  {fmtPct(laterality.dominant3xPct)}
                </div>
                <div className="lab-mono text-[11px] text-[#5A6270]">
                  {fmtInt(laterality.dominant3xCount)} spans
                </div>
              </div>
              <div className="lab-subcard px-3 py-2">
                <div className="text-[11px] text-[#5A6270]">&gt;=5x Dominance</div>
                <div className="lab-mono text-base font-semibold text-[#141923]">
                  {fmtPct(laterality.dominant5xPct)}
                </div>
                <div className="lab-mono text-[11px] text-[#5A6270]">
                  {fmtInt(laterality.dominant5xCount)} spans
                </div>
              </div>
            </div>

            {/* Kinematic class breakdown bars */}
            <div className="space-y-2.5">
              {lateralitySlices.map((sl) => (
                <div key={sl.label} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#141923] font-medium">{sl.label}</span>
                    <span className="lab-mono text-[11px] text-[#5A6270]">
                      {fmtInt(sl.count)} ({fmtPct(sl.pct)})
                    </span>
                  </div>
                  <div className="h-2.5 w-full bg-[#F4F2EC] rounded-sm overflow-hidden border border-[#E5E2DC]">
                    <div
                      className="h-full"
                      style={{
                        width: `${Math.max(1.5, Math.min(100, sl.pct * 100))}%`,
                        backgroundColor: sl.color,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* False no_action summary footer */}
          <div className="mt-4 pt-3 border-t border-[#E5E2DC] bg-[#C84B31]/5 border border-[#C84B31]/20 rounded px-3 py-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#9E3520]">
                False no_action Audit ({fmtInt(noActionAudit.totalSpans)} labeled spans)
              </span>
              <span className="lab-mono text-[11px] text-[#9E3520]">
                {fmtInt(noActionAudit.over20cmPathCount)}/{fmtInt(noActionAudit.totalSpans)} exceed 20cm hand path
              </span>
            </div>
            <p className="text-xs text-[#374151] mt-1">
              {fmtInt(noActionAudit.zeroIdleCount)}/{fmtInt(noActionAudit.totalSpans)} spans have 0% strict idle frames.
              Median tip path is <span className="lab-mono font-medium">{fmtNum(noActionAudit.medianTipPathM, 3)} m</span> and
              median p90 wrist speed is <span className="lab-mono font-medium">{fmtNum(noActionAudit.medianP90SpeedMs, 3)} m/s</span>.
            </p>
          </div>
        </div>
      </section>

      {/* Searchable / Filterable 493-Episode Audit Table */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="CORPUS REGISTRY / 493 EPISODES"
          title="Searchable Episode Audit Ledger"
          subtitle="Filter by generation, subset, Mecka Explorer DB activity, EOS loader status, or multimodal linter flags. Featured deep-dive episodes jump directly into the Timeline Workbench."
          rightSlot={
            <div className="flex items-center gap-2">
              <Badge tone="neutral" className="lab-mono">
                Showing {fmtInt(filteredEpisodes.length)} / {fmtInt(episodes.length)}
              </Badge>
              <button
                type="button"
                onClick={() => {
                  setOnlyFeatured((v) => !v);
                  setPage(1);
                }}
                className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                  onlyFeatured
                    ? 'bg-[#0F766E] text-white border-[#0F766E]'
                    : 'bg-[#FAF9F6] text-[#141923] border-[#E5E2DC] hover:bg-[#F4F2EC]'
                }`}
              >
                Featured Cases ({cases.length})
              </button>
            </div>
          }
        />

        {/* Filter Controls */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-2.5 mb-4">
          <div className="relative lg:col-span-2">
            <Search className="w-3.5 h-3.5 text-[#5A6270] absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Search hash, task label, or flag..."
              className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded focus:outline-none focus:border-[#1D4ED8]"
            />
          </div>

          <select
            aria-label="Filter by generation"
            value={genFilter}
            onChange={(e) => {
              setGenFilter(e.target.value as 'all' | EpisodeGeneration);
              setPage(1);
            }}
            className="px-2.5 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded"
          >
            <option value="all">Generation: All</option>
            <option value="current">Current</option>
            <option value="legacy">Legacy</option>
            <option value="mono">Mono</option>
          </select>

          <select
            aria-label="Filter by subset"
            value={subsetFilter}
            onChange={(e) => {
              setSubsetFilter(e.target.value as 'all' | EpisodeSubset);
              setPage(1);
            }}
            className="px-2.5 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded"
          >
            <option value="all">Subset: All</option>
            <option value="sample49">sample49</option>
            <option value="freeform">freeform</option>
            <option value="flagship">flagship</option>
            <option value="mono">mono</option>
          </select>

          <select
            aria-label="Filter by EOS bug status"
            value={eosFilter}
            onChange={(e) => {
              setEosFilter(e.target.value as 'all' | EosBugStatus);
              setPage(1);
            }}
            className="px-2.5 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded"
          >
            <option value="all">EOS Status: All</option>
            <option value="index_error_drop">IndexError Drop</option>
            <option value="zero_padded_eos">Zero-Padded EOS</option>
            <option value="oob_legacy">OOB Legacy</option>
            <option value="ok">OK</option>
            <option value="no_annotations">No Annotations</option>
          </select>

          <div className="flex gap-1.5">
            <select
              aria-label="Filter by linter flag"
              value={flagFilter}
              onChange={(e) => {
                setFlagFilter(e.target.value);
                setPage(1);
              }}
              className="w-full px-2 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded"
            >
              <option value="all">Flag: Any</option>
              {allFlags.map((flag) => (
                <option key={flag} value={flag}>
                  {flag}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter by DB status"
              value={dbFilter}
              onChange={(e) => {
                setDbFilter(e.target.value as 'all' | 'active' | 'inactive');
                setPage(1);
              }}
              className="w-24 shrink-0 px-1.5 py-1.5 text-xs bg-[#FAF9F6] border border-[#E5E2DC] rounded"
            >
              <option value="all">DB: All</option>
              <option value="active">In DB</option>
              <option value="inactive">No DB</option>
            </select>
          </div>
        </div>

        {/* Table */}
        <div className="overflow-x-auto border border-[#E5E2DC] rounded">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-[#F4F2EC] border-b border-[#E5E2DC] text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
                <th className="px-3 py-2">
                  <button
                    type="button"
                    onClick={() => toggleSort('shortHash')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    Episode {sortKey === 'shortHash' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2">Gen / Subset</th>
                <th className="px-3 py-2">Task Label</th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('durationSec')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    Dur {sortKey === 'durationSec' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('spanCount')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    Spans {sortKey === 'spanCount' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2">EOS Status</th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('droppedFramesIfUnpatched')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    Drop Fr {sortKey === 'droppedFramesIfUnpatched' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('highVelCutCount')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    HV Cuts {sortKey === 'highVelCutCount' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('maxOovFrac')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    Max OOV {sortKey === 'maxOovFrac' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2 text-right">
                  <button
                    type="button"
                    onClick={() => toggleSort('vlmMeanSim')}
                    className="cursor-pointer hover:text-[#141923]"
                  >
                    SigLIP {sortKey === 'vlmMeanSim' ? (sortDesc ? 'v' : '^') : ''}
                  </button>
                </th>
                <th className="px-3 py-2">Flags</th>
                <th className="px-3 py-2 text-right">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECE9E2]">
              {pageRows.length === 0 ? (
                <tr>
                  <td colSpan={12} className="px-4 py-8 text-center text-[#5A6270]">
                    No episodes match the active filter criteria.
                  </td>
                </tr>
              ) : (
                pageRows.map((ep) => {
                  const hasCase = ep.hasCaseDetail || caseHashSet.has(ep.hash);
                  return (
                    <tr
                      key={ep.hash}
                      className={`hover:bg-[#FAF9F6] transition-colors ${hasCase ? 'bg-[#0F766E]/[0.025]' : ''}`}
                    >
                      <td className="px-3 py-2 lab-mono font-medium text-[#141923] whitespace-nowrap">
                        <div className="flex items-center gap-1.5">
                          <span>{ep.shortHash}</span>
                          {ep.activeInDb && <Badge tone="cobalt">DB</Badge>}
                        </div>
                      </td>
                      <td className="px-3 py-2 whitespace-nowrap">
                        <span className="lab-mono text-[11px] text-[#374151]">
                          {ep.generation}/{ep.subset}
                        </span>
                      </td>
                      <td className="px-3 py-2 max-w-[200px] truncate text-[#141923]" title={ep.taskLabel}>
                        {ep.taskLabel || <span className="text-[#5A6270] italic">unlabeled</span>}
                      </td>
                      <td className="px-3 py-2 text-right lab-mono text-[#374151]">
                        {fmtSec(ep.durationSec, 1)}
                      </td>
                      <td className="px-3 py-2 text-right lab-mono text-[#141923]">{ep.spanCount}</td>
                      <td className="px-3 py-2 whitespace-nowrap">
                        <Badge tone={eosTone(ep.eosBugStatus)}>{humanizeTag(ep.eosBugStatus)}</Badge>
                      </td>
                      <td className="px-3 py-2 text-right lab-mono">
                        {ep.droppedFramesIfUnpatched > 0 ? (
                          <span className="text-[#C84B31] font-medium">
                            {fmtInt(ep.droppedFramesIfUnpatched)}
                          </span>
                        ) : (
                          <span className="text-[#5A6270]">0</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right lab-mono">
                        {ep.highVelCutCount > 0 ? (
                          <span className="text-[#C84B31] font-medium">{ep.highVelCutCount}</span>
                        ) : (
                          <span className="text-[#5A6270]">0</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right lab-mono">
                        {ep.maxOovFrac > 0.2 ? (
                          <span className="text-[#B45309] font-medium">{fmtPct(ep.maxOovFrac, 0)}</span>
                        ) : (
                          <span className="text-[#5A6270]">{fmtPct(ep.maxOovFrac, 0)}</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right lab-mono text-[#374151]">
                        {ep.vlmMeanSim !== null ? fmtNum(ep.vlmMeanSim, 3) : 'n/a'}
                      </td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap gap-1 max-w-[220px]">
                          {ep.linterFlags.length === 0 ? (
                            <span className="text-[11px] text-[#0F766E]">clean</span>
                          ) : (
                            ep.linterFlags.slice(0, 3).map((fl) => (
                              <Badge key={fl} tone="neutral" className="text-[10px]">
                                {fl}
                              </Badge>
                            ))
                          )}
                          {ep.linterFlags.length > 3 && (
                            <span className="lab-mono text-[10px] text-[#5A6270]">
                              +{ep.linterFlags.length - 3}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-right whitespace-nowrap">
                        {hasCase ? (
                          <button
                            type="button"
                            onClick={() => onInspectCase(ep.hash)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium bg-[#0F766E] text-white hover:bg-[#0D625B] cursor-pointer transition-colors"
                          >
                            Timeline
                            <ArrowUpRight className="w-3 h-3" />
                          </button>
                        ) : (
                          <span className="text-[11px] text-[#9CA3AF]">summary</span>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-2 mt-3 text-xs text-[#5A6270]">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>
              Page <strong className="text-[#141923] lab-mono">{clampedPage}</strong> of{' '}
              <strong className="text-[#141923] lab-mono">{totalPages}</strong> ({fmtInt(filteredEpisodes.length)} matching episodes)
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={clampedPage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[#E5E2DC] bg-[#FAF9F6] disabled:opacity-40 cursor-pointer hover:bg-[#F4F2EC]"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              Prev
            </button>
            <button
              type="button"
              disabled={clampedPage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[#E5E2DC] bg-[#FAF9F6] disabled:opacity-40 cursor-pointer hover:bg-[#F4F2EC]"
            >
              Next
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
