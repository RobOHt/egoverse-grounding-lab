import { useEffect, useMemo, useRef, useState } from 'react';
import { ExternalLink, Film, Layers, Play, SlidersHorizontal } from 'lucide-react';
import type { CaseEpisode, FailureClass, LateralityClass } from '../types/data';
import { SNAP_WINDOW_OPTIONS, sampleCurveAtTime, snapCaseSpans } from '../lib/groundingEngine';
import { fmtInt, fmtNum, fmtPct, fmtSec, fmtSigned, humanizeTag } from '../lib/format';
import { Badge, KeyframeImage, SectionHeader, type Tone } from './ui';

interface TimelineWorkbenchTabProps {
  cases: CaseEpisode[];
  selectedCaseHash: string;
  onSelectCase: (hash: string) => void;
}

const FAILURE_CLASS_LABELS: Record<FailureClass, string> = {
  temporal_boundary: 'Temporal Boundary',
  visible_omission: 'Visible Omission',
  silent_substitution: 'Silent Substitution',
  loader_corruption: 'Loader Corruption',
  caveat: 'Kinematic Caveat',
};

function failureTone(fc: FailureClass): Tone {
  switch (fc) {
    case 'temporal_boundary':
      return 'terracotta';
    case 'visible_omission':
      return 'amber';
    case 'silent_substitution':
      return 'violet';
    case 'loader_corruption':
      return 'cobalt';
    case 'caveat':
      return 'neutral';
  }
}

function lateralityColor(cls: LateralityClass): { fill: string; stroke: string; badge: Tone } {
  switch (cls) {
    case 'left_dominant':
      return { fill: '#1D4ED8', stroke: '#1E40AF', badge: 'cobalt' };
    case 'right_dominant':
      return { fill: '#B45309', stroke: '#92400E', badge: 'amber' };
    case 'bimanual':
      return { fill: '#0F766E', stroke: '#115E59', badge: 'teal' };
    case 'ghost_oov':
      return { fill: '#C84B31', stroke: '#9E3520', badge: 'terracotta' };
    case 'near_static':
      return { fill: '#64748B', stroke: '#475569', badge: 'neutral' };
  }
}

function frameRoleTone(role: string): Tone {
  switch (role) {
    case 'defect':
    case 'boundary_before':
      return 'terracotta';
    case 'boundary_after':
      return 'teal';
    case 'eos_bug':
      return 'amber';
    default:
      return 'neutral';
  }
}

export function TimelineWorkbenchTab({
  cases,
  selectedCaseHash,
  onSelectCase,
}: TimelineWorkbenchTabProps) {
  const activeCase = useMemo(
    () => cases.find((c) => c.hash === selectedCaseHash) ?? cases[0] ?? null,
    [cases, selectedCaseHash]
  );

  const [classFilter, setClassFilter] = useState<'all' | FailureClass>('all');
  const [snapWindowSec, setSnapWindowSec] = useState<number>(0.5);
  const [showSiglip, setShowSiglip] = useState<boolean>(true);
  const [showOovZones, setShowOovZones] = useState<boolean>(true);
  const [playheadSec, setPlayheadSec] = useState<number>(0);
  const [selectedSpanIdx, setSelectedSpanIdx] = useState<number | null>(null);
  const [videoLoadedForHash, setVideoLoadedForHash] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Reset playhead and video when switching episodes
  useEffect(() => {
    if (!activeCase) return;
    const firstDefectFrame =
      activeCase.frames.find((f) => f.role === 'defect' || f.role === 'boundary_before') ??
      activeCase.frames[0];
    setPlayheadSec(firstDefectFrame ? firstDefectFrame.timeSec : 0);
    setSelectedSpanIdx(null);
  }, [activeCase?.hash]);

  const filteredCases = useMemo(() => {
    if (classFilter === 'all') return cases;
    return cases.filter((c) => c.failureClass === classFilter);
  }, [cases, classFilter]);

  const snappedResult = useMemo(() => {
    if (!activeCase) return null;
    return snapCaseSpans(activeCase, snapWindowSec);
  }, [activeCase, snapWindowSec]);

  const isVideoActive = activeCase !== null && videoLoadedForHash === activeCase.hash;

  function seekToTime(t: number) {
    if (!activeCase) return;
    const clamped = Math.max(0, Math.min(activeCase.durationSec, t));
    setPlayheadSec(clamped);
    if (videoRef.current && isVideoActive) {
      try {
        videoRef.current.currentTime = clamped;
      } catch {
        // Ignore seek error while video metadata is still loading
      }
    }
  }

  const nearestFrame = useMemo(() => {
    if (!activeCase || activeCase.frames.length === 0) return null;
    let best = activeCase.frames[0];
    let bestDist = Math.abs(best.timeSec - playheadSec);
    for (const fr of activeCase.frames) {
      const d = Math.abs(fr.timeSec - playheadSec);
      if (d < bestDist) {
        bestDist = d;
        best = fr;
      }
    }
    return best;
  }, [activeCase, playheadSec]);

  // Build OOV shaded intervals from oovCurve (kept before early return per Rules of Hooks)
  const oovIntervals = useMemo(() => {
    if (!activeCase) return [];
    const intervals: Array<{ startSec: number; endSec: number; level: number }> = [];
    const ts = activeCase.timelineSec;
    const oov = activeCase.oovCurve;
    const dur = Math.max(0.1, activeCase.durationSec);
    const n = Math.min(ts.length, oov.length);
    if (n === 0) return intervals;
    const step = n > 1 ? ts[1] - ts[0] : 0.5;
    let curLevel = 0;
    let curStart = 0;
    for (let i = 0; i < n; i++) {
      const lvl = oov[i];
      if (lvl > 0 && curLevel === 0) {
        curLevel = lvl;
        curStart = Math.max(0, ts[i] - step / 2);
      } else if (lvl !== curLevel && curLevel > 0) {
        intervals.push({ startSec: curStart, endSec: ts[i], level: curLevel });
        if (lvl > 0) {
          curLevel = lvl;
          curStart = ts[i];
        } else {
          curLevel = 0;
        }
      }
    }
    if (curLevel > 0) {
      intervals.push({
        startSec: curStart,
        endSec: Math.min(dur, ts[n - 1] + step / 2),
        level: curLevel,
      });
    }
    return intervals;
  }, [activeCase]);

  if (!activeCase || !snappedResult) {
    return (
      <div className="lab-card p-6 text-sm text-[#5A6270]">
        No featured cases loaded yet. Waiting for cases.json data bundle.
      </div>
    );
  }

  // Live velocity readout at playhead
  const liveLeftSpeed = sampleCurveAtTime(
    activeCase.timelineSec,
    activeCase.leftSpeedCurveMs,
    playheadSec
  );
  const liveRightSpeed = sampleCurveAtTime(
    activeCase.timelineSec,
    activeCase.rightSpeedCurveMs,
    playheadSec
  );
  const liveMaxSpeed = sampleCurveAtTime(
    activeCase.timelineSec,
    activeCase.maxSpeedCurveMs,
    playheadSec
  );

  // SVG Timeline geometry
  const svgW = 960;
  const svgH = 356;
  const padL = 62;
  const padR = 54;
  const plotW = svgW - padL - padR;

  const origTrackY = 22;
  const trackH = 26;
  const snapTrackY = 66;
  const signalTopY = 114;
  const signalH = 196;
  const signalBottomY = signalTopY + signalH;

  const duration = Math.max(0.1, activeCase.durationSec);
  const xOf = (t: number) => padL + (Math.max(0, Math.min(duration, t)) / duration) * plotW;

  const maxCurveSpeed = Math.max(
    0.4,
    ...activeCase.leftSpeedCurveMs,
    ...activeCase.rightSpeedCurveMs,
    ...activeCase.maxSpeedCurveMs
  );
  const ySpeedMax = maxCurveSpeed * 1.1;
  const yOfSpeed = (v: number) =>
    signalBottomY - (Math.max(0, Math.min(ySpeedMax, v)) / ySpeedMax) * signalH;

  // SigLIP secondary axis
  const hasVlmCurve =
    activeCase.vlmTimesSec.length > 0 &&
    (activeCase.vlmZarrCurve.length > 0 || activeCase.vlmDbCurve.length > 0);
  const allVlmVals = [...activeCase.vlmZarrCurve, ...activeCase.vlmDbCurve];
  const vlmMin = allVlmVals.length > 0 ? Math.min(0.05, ...allVlmVals) : 0;
  const vlmMax = allVlmVals.length > 0 ? Math.max(0.35, ...allVlmVals) * 1.05 : 0.4;
  const yOfVlm = (v: number) =>
    signalBottomY -
    ((Math.max(vlmMin, Math.min(vlmMax, v)) - vlmMin) / Math.max(1e-6, vlmMax - vlmMin)) * signalH;

  function curvePath(xs: number[], ys: number[], yFn: (v: number) => number): string {
    const n = Math.min(xs.length, ys.length);
    if (n === 0) return '';
    return Array.from({ length: n }, (_, i) => {
      const cmd = i === 0 ? 'M' : 'L';
      return `${cmd}${xOf(xs[i]).toFixed(1)},${yFn(ys[i]).toFixed(1)}`;
    }).join(' ');
  }

  const timeTickStep = duration > 45 ? 10 : duration > 20 ? 5 : duration > 8 ? 2 : 1;
  const timeTicks: number[] = [];
  for (let t = 0; t <= duration + 1e-6; t += timeTickStep) {
    timeTicks.push(Number(t.toFixed(1)));
  }

  return (
    <div className="space-y-5">
      {/* Episode Selector Strip grouped by failure class */}
      <section className="lab-card p-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
          <div>
            <div className="lab-mono text-[11px] uppercase tracking-widest text-[#5A6270]">
              FEATURED DEEP-DIVE CASES ({cases.length})
            </div>
            <div className="text-xs text-[#5A6270]">
              Select a visually verified Mecka episode to scrub 3D hand velocities, OOV zones, and live boundary snapping.
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(['all', 'temporal_boundary', 'visible_omission', 'silent_substitution', 'loader_corruption', 'caveat'] as const).map(
              (fc) => (
                <button
                  key={fc}
                  type="button"
                  onClick={() => setClassFilter(fc)}
                  className={`px-2 py-1 text-[11px] font-medium rounded border cursor-pointer transition-colors ${
                    classFilter === fc
                      ? 'bg-[#141923] text-white border-[#141923]'
                      : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC] hover:text-[#141923]'
                  }`}
                >
                  {fc === 'all' ? `All (${cases.length})` : FAILURE_CLASS_LABELS[fc]}
                </button>
              )
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
          {filteredCases.map((ep) => {
            const isSelected = ep.hash === activeCase.hash;
            return (
              <button
                key={ep.hash}
                type="button"
                onClick={() => onSelectCase(ep.hash)}
                className={`text-left p-2.5 rounded border transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-[#FFFFFF] border-[#0F766E] ring-1 ring-[#0F766E]'
                    : 'bg-[#FAF9F6] border-[#E5E2DC] hover:bg-[#FFFFFF]'
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="lab-mono text-xs font-semibold text-[#141923]">
                    {ep.shortHash}
                  </span>
                  <div className="flex items-center gap-1">
                    {ep.activeInDb ? (
                      <Badge tone="cobalt" className="text-[10px]">DB</Badge>
                    ) : (
                      <Badge tone="neutral" className="text-[10px]">No DB</Badge>
                    )}
                    <Badge tone={failureTone(ep.failureClass)} className="text-[10px]">
                      {humanizeTag(ep.primaryDefectTag)}
                    </Badge>
                  </div>
                </div>
                <div className="text-xs text-[#374151] font-medium truncate mt-1" title={ep.title}>
                  {ep.title}
                </div>
                <div className="lab-mono text-[10px] text-[#5A6270] mt-0.5">
                  {ep.generation}/{ep.subset} | {fmtSec(ep.durationSec, 1)} | {ep.spans.length} spans
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Selected Case Metadata Header */}
      <section className="lab-card p-5">
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-3 border-b border-[#E5E2DC] pb-3.5">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="lab-mono text-sm font-semibold text-[#141923]">
                {activeCase.shortHash}
              </span>
              <Badge tone={failureTone(activeCase.failureClass)}>
                {humanizeTag(activeCase.primaryDefectTag)}
              </Badge>
              <Badge tone={activeCase.activeInDb ? 'cobalt' : 'neutral'}>
                {activeCase.activeInDb ? 'Active in Mecka Explorer DB' : 'Not in Active DB'}
              </Badge>
              <Badge tone="neutral" className="lab-mono">
                {activeCase.generation} / {activeCase.subset}
              </Badge>
              <Badge tone={activeCase.eosProbe.status === 'ok' ? 'teal' : 'terracotta'}>
                EOS: {humanizeTag(activeCase.eosProbe.status)}
              </Badge>
            </div>
            <h2 className="text-lg font-semibold text-[#141923] tracking-tight">
              {activeCase.title}
            </h2>
            <p className="text-xs sm:text-[13px] text-[#374151] max-w-4xl leading-relaxed">
              {activeCase.summary}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {activeCase.meckaExplorerUrl && (
              <a
                href={activeCase.meckaExplorerUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-[#E5E2DC] bg-[#FAF9F6] text-xs font-medium text-[#141923] hover:bg-[#F4F2EC]"
              >
                Mecka Explorer
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            )}
          </div>
        </div>

        {/* Visual Ground Truth & Source Metadata Strip */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-3.5 text-xs">
          <div className="lab-subcard p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
              Visual Ground Truth Audit
            </div>
            <div className="text-[#141923] mt-1 leading-snug">
              {activeCase.visualGroundTruthVerdict}
            </div>
            <div className="lab-mono text-[11px] text-[#5A6270] mt-1.5">
              Frames: {fmtInt(activeCase.totalFrames)} (arr len {fmtInt(activeCase.arrayLength)}) | Dur:{' '}
              {fmtSec(activeCase.durationSec, 2)}
            </div>
          </div>
          <div className="lab-subcard p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#1D4ED8]">
              Mecka Explorer DB Record
            </div>
            <div className="font-medium text-[#141923] mt-1">
              {activeCase.dbTask ?? 'No active DB task record'}
            </div>
            <div className="text-[#5A6270] mt-0.5 line-clamp-2">
              {activeCase.dbDescription ?? 'Episode is absent from Explorer DB index.'}
            </div>
            {activeCase.dbObjects.length > 0 && (
              <div className="flex flex-wrap gap-1 mt-1.5">
                {activeCase.dbObjects.slice(0, 6).map((obj) => (
                  <Badge key={obj} tone="neutral" className="text-[10px]">
                    {obj}
                  </Badge>
                ))}
              </div>
            )}
          </div>
          <div className="lab-subcard p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[#0F766E]">
              Zarr Task Attr &amp; SigLIP Score
            </div>
            <div className="text-[#141923] mt-1 line-clamp-2">
              {activeCase.zarrTaskDescription ?? 'No zarr task_description attribute'}
            </div>
            <div className="lab-mono text-[11px] text-[#5A6270] mt-1.5">
              SigLIP Zarr: {fmtNum(activeCase.vlmAdjudication.zarrMeanSim, 3)} | DB:{' '}
              {fmtNum(activeCase.vlmAdjudication.dbMeanSim, 3)} | Pick:{' '}
              <strong className="text-[#141923]">{humanizeTag(activeCase.vlmAdjudication.vlmPick)}</strong>
            </div>
          </div>
        </div>
      </section>

      {/* Synchronized Multimodal Timeline & Live Boundary Snapper */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="MULTIMODAL TIMELINE & LIVE KINEMATIC SNAPPER"
          title="3D Hand Velocity, OOV Ghost Zones & Live Snapped Span Boundaries"
          subtitle="Drag the Snap Window slider to run client-side kinematic trough snapping directly on the episode speed curve. Click anywhere on the timeline or spans to scrub frames and video."
          rightSlot={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowOovZones((v) => !v)}
                className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer ${
                  showOovZones
                    ? 'bg-[#C84B31]/10 text-[#9E3520] border-[#C84B31]/30'
                    : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC]'
                }`}
              >
                OOV Zones
              </button>
              <button
                type="button"
                disabled={!hasVlmCurve}
                onClick={() => setShowSiglip((v) => !v)}
                className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer disabled:opacity-40 ${
                  showSiglip && hasVlmCurve
                    ? 'bg-[#6D28D9]/10 text-[#5B21B6] border-[#6D28D9]/30'
                    : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC]'
                }`}
              >
                SigLIP Curve
              </button>
            </div>
          }
        />

        {/* Snap Window Interactive Slider Bar */}
        <div className="bg-[#FAF9F6] border border-[#E5E2DC] rounded p-3.5 mb-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex flex-col sm:flex-row sm:items-center gap-3">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-[#0F766E]" />
              <span className="text-xs font-semibold text-[#141923]">Snap Window:</span>
              <span className="lab-mono text-sm font-semibold text-[#0F766E] w-12">
                {snapWindowSec.toFixed(2)}s
              </span>
            </div>
            <input
              aria-label="Snap window seconds"
              type="range"
              min={0}
              max={SNAP_WINDOW_OPTIONS.length - 1}
              step={1}
              value={SNAP_WINDOW_OPTIONS.indexOf(snapWindowSec as (typeof SNAP_WINDOW_OPTIONS)[number])}
              onChange={(e) => {
                const idx = Number(e.target.value);
                setSnapWindowSec(SNAP_WINDOW_OPTIONS[idx] ?? 0.5);
              }}
              className="w-44 cursor-pointer"
            />
            <div className="flex flex-wrap gap-1">
              {SNAP_WINDOW_OPTIONS.map((w) => (
                <button
                  key={w}
                  type="button"
                  onClick={() => setSnapWindowSec(w)}
                  className={`lab-mono px-2 py-0.5 text-[11px] rounded border cursor-pointer ${
                    snapWindowSec === w
                      ? 'bg-[#0F766E] text-white border-[#0F766E]'
                      : 'bg-white text-[#5A6270] border-[#E5E2DC] hover:text-[#141923]'
                  }`}
                >
                  {w}s
                </button>
              ))}
            </div>
          </div>

          {/* Live recomputed metrics */}
          <div className="flex flex-wrap items-center gap-3 lab-mono text-xs">
            <span className="text-[#5A6270]">
              Cuts: <strong className="text-[#141923]">{snappedResult.transitionCount}</strong>
            </span>
            <span>
              Mean Cut:{' '}
              <strong className="text-[#C84B31]">{fmtNum(snappedResult.meanBeforeSpeedMs, 3)}</strong>
              <span className="text-[#5A6270] mx-1">-&gt;</span>
              <strong className="text-[#0F766E]">{fmtNum(snappedResult.meanAfterSpeedMs, 3)} m/s</strong>
              {snappedResult.meanSpeedReductionPct > 0.005 && (
                <span className="text-[#0F766E] ml-1">
                  (-{fmtPct(snappedResult.meanSpeedReductionPct, 0)})
                </span>
              )}
            </span>
            <span>
              HV Cuts:{' '}
              <strong className="text-[#C84B31]">{snappedResult.highVelBeforeCount}</strong>
              <span className="text-[#5A6270] mx-1">-&gt;</span>
              <strong className="text-[#0F766E]">{snappedResult.highVelAfterCount}</strong>
            </span>
            <span className="text-[#5A6270]">
              Med Shift: <strong className="text-[#141923]">{fmtSec(snappedResult.medianAbsShiftSec, 2)}</strong>
            </span>
          </div>
        </div>

        {/* Synchronized Timeline SVG */}
        <div className="w-full overflow-x-auto">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full h-auto min-w-[680px] select-none cursor-crosshair"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * svgW;
              const t = ((relX - padL) / plotW) * duration;
              if (t >= 0 && t <= duration) {
                seekToTime(t);
              }
            }}
          >
            {/* Track Labels */}
            <text x={padL - 8} y={origTrackY + 16} textAnchor="end" className="fill-[#5A6270] text-[10px] font-semibold">
              ORIG ZARR
            </text>
            <text x={padL - 8} y={snapTrackY + 16} textAnchor="end" className="fill-[#0F766E] text-[10px] font-semibold">
              SNAPPED
            </text>

            {/* Track backgrounds */}
            <rect
              x={padL}
              y={origTrackY}
              width={plotW}
              height={trackH}
              rx={3}
              fill="#F4F2EC"
              stroke="#E5E2DC"
            />
            <rect
              x={padL}
              y={snapTrackY}
              width={plotW}
              height={trackH}
              rx={3}
              fill="#F4F2EC"
              stroke="#E5E2DC"
            />

            {/* Original Spans */}
            {snappedResult.spans.map((sp) => {
              const x1 = xOf(sp.original.startSec);
              const x2 = xOf(sp.original.endSec);
              const w = Math.max(2, x2 - x1);
              const palette = lateralityColor(sp.original.lateralityClass);
              const isSelected = selectedSpanIdx === sp.original.index;
              return (
                <g
                  key={`orig-${sp.original.index}`}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedSpanIdx(sp.original.index);
                    seekToTime(
                      sp.isContiguousEnd
                        ? sp.original.endSec
                        : (sp.original.startSec + sp.original.endSec) / 2
                    );
                  }}
                >
                  <rect
                    x={x1}
                    y={origTrackY + 2}
                    width={Math.max(1, w - 1)}
                    height={trackH - 4}
                    rx={2}
                    fill={palette.fill}
                    fillOpacity={isSelected ? 0.34 : 0.18}
                    stroke={palette.stroke}
                    strokeWidth={isSelected ? 1.8 : 1}
                  />
                  {w > 34 && (
                    <text
                      x={x1 + 5}
                      y={origTrackY + 17}
                      className="fill-[#141923] text-[10px] font-medium"
                    >
                      {sp.original.text.length > Math.floor(w / 6.2)
                        ? `${sp.original.text.slice(0, Math.max(4, Math.floor(w / 6.2) - 2))}..`
                        : sp.original.text}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Live Snapped Spans */}
            {snappedResult.spans.map((sp) => {
              const x1 = xOf(sp.liveSnappedStartSec);
              const x2 = xOf(sp.liveSnappedEndSec);
              const w = Math.max(2, x2 - x1);
              const isSelected = selectedSpanIdx === sp.original.index;
              return (
                <g
                  key={`snap-${sp.original.index}`}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedSpanIdx(sp.original.index);
                    seekToTime(
                      sp.isContiguousEnd
                        ? sp.liveSnappedEndSec
                        : (sp.liveSnappedStartSec + sp.liveSnappedEndSec) / 2
                    );
                  }}
                >
                  <rect
                    x={x1}
                    y={snapTrackY + 2}
                    width={Math.max(1, w - 1)}
                    height={trackH - 4}
                    rx={2}
                    fill="#0F766E"
                    fillOpacity={isSelected ? 0.3 : 0.14}
                    stroke="#0F766E"
                    strokeWidth={isSelected ? 1.8 : 1}
                  />
                  {w > 34 && (
                    <text
                      x={x1 + 5}
                      y={snapTrackY + 17}
                      className="fill-[#141923] text-[10px] font-medium"
                    >
                      {sp.original.text.length > Math.floor(w / 6.2)
                        ? `${sp.original.text.slice(0, Math.max(4, Math.floor(w / 6.2) - 2))}..`
                        : sp.original.text}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Boundary shift connectors from Original Track to Snapped Track */}
            {snappedResult.spans.map((sp) => {
              if (!sp.isContiguousEnd) return null;
              const origX = xOf(sp.original.endSec);
              const snapX = xOf(sp.liveSnappedEndSec);
              const isHighVel =
                sp.origBoundarySpeedMs !== null &&
                sp.origBoundarySpeedMs >= snappedResult.highVelThresholdMs;
              return (
                <g key={`cut-${sp.original.index}`}>
                  <line
                    x1={origX}
                    y1={origTrackY + trackH}
                    x2={snapX}
                    y2={snapTrackY}
                    stroke={Math.abs(sp.boundaryShiftSec) > 1e-4 ? '#0F766E' : '#9CA3AF'}
                    strokeWidth="1.3"
                    strokeDasharray="3 2"
                  />
                  {/* Original cut vertical drop into velocity plot */}
                  <line
                    x1={origX}
                    y1={signalTopY}
                    x2={origX}
                    y2={signalBottomY}
                    stroke={isHighVel ? '#C84B31' : '#9CA3AF'}
                    strokeOpacity={isHighVel ? 0.55 : 0.3}
                    strokeWidth={isHighVel ? 1.3 : 1}
                    strokeDasharray="3 3"
                  />
                  {/* Snapped cut vertical drop into velocity plot */}
                  {Math.abs(sp.boundaryShiftSec) > 1e-4 && (
                    <line
                      x1={snapX}
                      y1={signalTopY}
                      x2={snapX}
                      y2={signalBottomY}
                      stroke="#0F766E"
                      strokeOpacity="0.65"
                      strokeWidth="1.5"
                    />
                  )}
                </g>
              );
            })}

            {/* Main Signal Plot Area */}
            <rect
              x={padL}
              y={signalTopY}
              width={plotW}
              height={signalH}
              fill="#FFFFFF"
              stroke="#D8D4CC"
            />

            {/* Shaded OOV Ghost Zones */}
            {showOovZones &&
              oovIntervals.map((iv, idx) => (
                <rect
                  key={`oov-${idx}`}
                  x={xOf(iv.startSec)}
                  y={signalTopY}
                  width={Math.max(2, xOf(iv.endSec) - xOf(iv.startSec))}
                  height={signalH}
                  fill="#C84B31"
                  fillOpacity={iv.level >= 2 ? 0.2 : 0.1}
                />
              ))}

            {/* Horizontal speed gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
              const val = ySpeedMax * frac;
              const y = yOfSpeed(val);
              return (
                <g key={frac}>
                  <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke="#ECE9E2" strokeWidth="1" />
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-[#5A6270] text-[10px] lab-mono"
                  >
                    {val.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* High-vel threshold dashed line */}
            <line
              x1={padL}
              x2={padL + plotW}
              y1={yOfSpeed(snappedResult.highVelThresholdMs)}
              y2={yOfSpeed(snappedResult.highVelThresholdMs)}
              stroke="#C84B31"
              strokeOpacity="0.45"
              strokeWidth="1"
              strokeDasharray="4 4"
            />

            {/* Y-axis left title */}
            <text
              x={14}
              y={signalTopY + signalH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${signalTopY + signalH / 2})`}
              className="fill-[#5A6270] text-[10px] font-medium"
            >
              3D Wrist Speed (m/s)
            </text>

            {/* Right secondary axis for SigLIP */}
            {showSiglip && hasVlmCurve && (
              <g>
                {[0, 0.5, 1].map((frac) => {
                  const val = vlmMin + (vlmMax - vlmMin) * frac;
                  const y = yOfVlm(val);
                  return (
                    <text
                      key={frac}
                      x={padL + plotW + 8}
                      y={y + 3.5}
                      textAnchor="start"
                      className="fill-[#6D28D9] text-[10px] lab-mono"
                    >
                      {val.toFixed(2)}
                    </text>
                  );
                })}
                <text
                  x={svgW - 10}
                  y={signalTopY + signalH / 2}
                  textAnchor="middle"
                  transform={`rotate(90 ${svgW - 10} ${signalTopY + signalH / 2})`}
                  className="fill-[#6D28D9] text-[10px] font-medium"
                >
                  SigLIP Sim
                </text>
              </g>
            )}

            {/* Left hand speed curve (Cobalt) */}
            <path
              d={curvePath(activeCase.timelineSec, activeCase.leftSpeedCurveMs, yOfSpeed)}
              fill="none"
              stroke="#1D4ED8"
              strokeWidth="1.9"
            />

            {/* Right hand speed curve (Amber) */}
            <path
              d={curvePath(activeCase.timelineSec, activeCase.rightSpeedCurveMs, yOfSpeed)}
              fill="none"
              stroke="#B45309"
              strokeWidth="1.9"
            />

            {/* SigLIP curves (Dashed Violet & Teal) */}
            {showSiglip && activeCase.vlmZarrCurve.length > 0 && (
              <path
                d={curvePath(activeCase.vlmTimesSec, activeCase.vlmZarrCurve, yOfVlm)}
                fill="none"
                stroke="#6D28D9"
                strokeWidth="1.6"
                strokeDasharray="5 3"
              />
            )}
            {showSiglip && activeCase.vlmDbCurve.length > 0 && (
              <path
                d={curvePath(activeCase.vlmTimesSec, activeCase.vlmDbCurve, yOfVlm)}
                fill="none"
                stroke="#0F766E"
                strokeWidth="1.4"
                strokeDasharray="2 3"
              />
            )}

            {/* Keyframe diamonds on bottom axis */}
            {activeCase.frames.map((fr) => {
              const fx = xOf(fr.timeSec);
              const isNear = nearestFrame?.frameIdx === fr.frameIdx;
              return (
                <g
                  key={`kf-${fr.frameIdx}`}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    seekToTime(fr.timeSec);
                  }}
                >
                  <polygon
                    points={`${fx},${signalBottomY - 5} ${fx + 5},${signalBottomY} ${fx},${signalBottomY + 5} ${fx - 5},${signalBottomY}`}
                    fill={isNear ? '#C84B31' : '#141923'}
                    stroke="#FFFFFF"
                    strokeWidth="1"
                  />
                </g>
              );
            })}

            {/* Time axis ticks */}
            {timeTicks.map((t) => (
              <g key={t}>
                <line
                  x1={xOf(t)}
                  x2={xOf(t)}
                  y1={signalBottomY}
                  y2={signalBottomY + 5}
                  stroke="#9CA3AF"
                />
                <text
                  x={xOf(t)}
                  y={signalBottomY + 18}
                  textAnchor="middle"
                  className="fill-[#5A6270] text-[10px] lab-mono"
                >
                  {t.toFixed(0)}s
                </text>
              </g>
            ))}

            {/* Active Playhead Vertical Hairline */}
            <line
              x1={xOf(playheadSec)}
              x2={xOf(playheadSec)}
              y1={origTrackY - 6}
              y2={signalBottomY + 4}
              stroke="#141923"
              strokeWidth="1.6"
            />
            <rect
              x={Math.min(padL + plotW - 56, Math.max(padL, xOf(playheadSec) - 28))}
              y={origTrackY - 19}
              width={56}
              height={16}
              rx={3}
              fill="#141923"
            />
            <text
              x={Math.min(padL + plotW - 28, Math.max(padL + 28, xOf(playheadSec)))}
              y={origTrackY - 8}
              textAnchor="middle"
              className="fill-white text-[10px] lab-mono"
            >
              {playheadSec.toFixed(2)}s
            </text>
          </svg>
        </div>

        {/* Signal Legend & Playhead Telemetry */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 mt-2 pt-3 border-t border-[#E5E2DC] text-xs">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#5A6270]">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3.5 h-0.5 bg-[#1D4ED8]" /> Left Hand Speed
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3.5 h-0.5 bg-[#B45309]" /> Right Hand Speed
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2.5 bg-[#C84B31]/20 border border-[#C84B31]/40" /> OOV Ghost Zone
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3.5 h-0.5 border-t-2 border-dashed border-[#6D28D9]" /> SigLIP Zarr
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3.5 h-0.5 border-t-2 border-dotted border-[#0F766E]" /> SigLIP DB
            </span>
          </div>
          <div className="lab-mono text-xs text-[#141923]">
            t={fmtSec(playheadSec, 2)} | L: <strong className="text-[#1D4ED8]">{fmtNum(liveLeftSpeed, 2)}</strong> m/s | R:{' '}
            <strong className="text-[#B45309]">{fmtNum(liveRightSpeed, 2)}</strong> m/s | Max:{' '}
            <strong>{fmtNum(liveMaxSpeed, 2)}</strong> m/s
          </div>
        </div>
      </section>

      {/* Media & Skeleton-Overlaid Keyframe Inspector */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: Active Frame / Lazy R2 Video */}
        <div className="lab-card p-4 lg:col-span-5 flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center justify-between gap-2 mb-2.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#141923]">
                <Film className="w-4 h-4 text-[#0F766E]" />
                <span>Synchronized Visual Evidence</span>
              </div>
              {activeCase.meckaVideoUrl ? (
                <button
                  type="button"
                  onClick={() =>
                    setVideoLoadedForHash(isVideoActive ? null : activeCase.hash)
                  }
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-medium border cursor-pointer transition-colors ${
                    isVideoActive
                      ? 'bg-[#141923] text-white border-[#141923]'
                      : 'bg-[#0F766E] text-white border-[#0F766E] hover:bg-[#0D625B]'
                  }`}
                >
                  <Play className="w-3 h-3" />
                  {isVideoActive ? 'Show Keyframe View' : 'Load Mecka R2 preview video'}
                </button>
              ) : (
                <Badge tone="neutral">No RGB Video (Mono / Unmatched)</Badge>
              )}
            </div>

            {isVideoActive && activeCase.meckaVideoUrl ? (
              <div className="space-y-2">
                <video
                  ref={videoRef}
                  src={activeCase.meckaVideoUrl}
                  controls
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={(e) => {
                    e.currentTarget.currentTime = playheadSec;
                  }}
                  onTimeUpdate={(e) => setPlayheadSec(e.currentTarget.currentTime)}
                  className="w-full rounded border border-[#E5E2DC] bg-black max-h-64"
                />
                <div className="lab-mono text-[11px] text-[#5A6270]">
                  Live R2 stream synchronized to timeline playhead ({fmtSec(playheadSec, 2)}).
                </div>
              </div>
            ) : nearestFrame ? (
              <div className="space-y-2">
                <KeyframeImage
                  src={nearestFrame.imageUrl}
                  alt={`${activeCase.shortHash} frame ${nearestFrame.frameIdx}`}
                  className="w-full h-56 object-contain rounded border border-[#E5E2DC] bg-[#141923]"
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <Badge tone={frameRoleTone(nearestFrame.role)}>
                      {humanizeTag(nearestFrame.role)}
                    </Badge>
                    <span className="lab-mono text-xs font-semibold text-[#141923]">
                      fr {nearestFrame.frameIdx} ({fmtSec(nearestFrame.timeSec, 2)})
                    </span>
                  </div>
                  <span className="text-xs text-[#374151]">{nearestFrame.label}</span>
                </div>
              </div>
            ) : (
              <div className="h-56 bg-[#F4F2EC] border border-dashed border-[#D5D1C8] rounded flex flex-col items-center justify-center p-4 text-center">
                <Layers className="w-5 h-5 text-[#5A6270] mb-1.5" />
                <div className="text-xs font-medium text-[#141923]">
                  No RGB video frames for this episode
                </div>
                <div className="text-[11px] text-[#5A6270] mt-1 max-w-xs">
                  This {activeCase.generation} episode is audited via 3D kinematic traces and Zarr EOS loader probes.
                </div>
              </div>
            )}
          </div>

          {/* Active Frame Telemetry Strip */}
          {nearestFrame && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-[#E5E2DC]">
              <div className="lab-subcard px-2.5 py-1.5">
                <div className="text-[10px] text-[#5A6270]">L / R Speed</div>
                <div className="lab-mono text-xs font-semibold">
                  <span className="text-[#1D4ED8]">{fmtNum(nearestFrame.leftSpeedMs, 2)}</span> /{' '}
                  <span className="text-[#B45309]">{fmtNum(nearestFrame.rightSpeedMs, 2)}</span>
                </div>
              </div>
              <div className="lab-subcard px-2.5 py-1.5">
                <div className="text-[10px] text-[#5A6270]">L Keypoints</div>
                <div
                  className={`lab-mono text-xs font-semibold ${
                    nearestFrame.leftInView === 0 ? 'text-[#C84B31]' : 'text-[#141923]'
                  }`}
                >
                  {nearestFrame.leftInView}/21 {nearestFrame.leftInView === 0 ? 'OOV' : ''}
                </div>
              </div>
              <div className="lab-subcard px-2.5 py-1.5">
                <div className="text-[10px] text-[#5A6270]">R Keypoints</div>
                <div
                  className={`lab-mono text-xs font-semibold ${
                    nearestFrame.rightInView === 0 ? 'text-[#C84B31]' : 'text-[#141923]'
                  }`}
                >
                  {nearestFrame.rightInView}/21 {nearestFrame.rightInView === 0 ? 'OOV' : ''}
                </div>
              </div>
              <div className="lab-subcard px-2.5 py-1.5">
                <div className="text-[10px] text-[#5A6270]">SigLIP Z / DB</div>
                <div className="lab-mono text-xs font-semibold text-[#141923]">
                  {nearestFrame.siglipZarrSim !== null ? fmtNum(nearestFrame.siglipZarrSim, 2) : 'n/a'} /{' '}
                  {nearestFrame.siglipDbSim !== null ? fmtNum(nearestFrame.siglipDbSim, 2) : 'n/a'}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right: Before vs After Keyframe Strip */}
        <div className="lab-card p-4 lg:col-span-7">
          <div className="flex items-center justify-between mb-2.5">
            <div>
              <div className="text-xs font-semibold text-[#141923]">
                Extracted Skeleton-Overlaid Keyframes ({activeCase.frames.length})
              </div>
              <div className="text-[11px] text-[#5A6270]">
                Click any keyframe to jump timeline playhead and R2 video stream.
              </div>
            </div>
          </div>

          {activeCase.frames.length === 0 ? (
            <div className="h-56 bg-[#FAF9F6] border border-dashed border-[#D5D1C8] rounded flex items-center justify-center text-xs text-[#5A6270] px-4 text-center">
              No extracted RGB keyframes for this episode (mono or unmatched local MP4). Inspect the EOS probe and span velocity diff table below.
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2.5 max-h-[340px] overflow-y-auto pr-1">
              {activeCase.frames.map((fr) => {
                const isSelected = nearestFrame?.frameIdx === fr.frameIdx;
                const hasOov = fr.leftInView === 0 || fr.rightInView === 0;
                return (
                  <button
                    key={fr.frameIdx}
                    type="button"
                    onClick={() => seekToTime(fr.timeSec)}
                    className={`text-left rounded border overflow-hidden transition-colors cursor-pointer ${
                      isSelected
                        ? 'border-[#0F766E] ring-1 ring-[#0F766E] bg-[#FFFFFF]'
                        : 'border-[#E5E2DC] bg-[#FAF9F6] hover:bg-[#FFFFFF]'
                    }`}
                  >
                    <KeyframeImage
                      src={fr.imageUrl}
                      alt={fr.label}
                      className="w-full h-24 object-cover"
                    />
                    <div className="p-2 space-y-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="lab-mono text-[11px] font-semibold text-[#141923]">
                          fr {fr.frameIdx} ({fmtSec(fr.timeSec, 1)})
                        </span>
                        <Badge tone={frameRoleTone(fr.role)} className="text-[9px]">
                          {humanizeTag(fr.role)}
                        </Badge>
                      </div>
                      <div className="text-[11px] text-[#374151] truncate" title={fr.label}>
                        {fr.label}
                      </div>
                      <div className="flex items-center justify-between lab-mono text-[10px] text-[#5A6270]">
                        <span>
                          L:{fmtNum(fr.leftSpeedMs, 2)} R:{fmtNum(fr.rightSpeedMs, 2)}
                        </span>
                        <span className={hasOov ? 'text-[#C84B31] font-semibold' : ''}>
                          {fr.leftInView}/{fr.rightInView} kp{hasOov ? ' OOV' : ''}
                        </span>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Enriched hand-action-object Span Diff Table */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="SPAN ENRICHMENT & BOUNDARY DIFF"
          title="Original Zarr Spans vs. Live Snapped & Laterality-Enriched Captions"
          subtitle="Each row compares raw Zarr annotation intervals against client-side snapped bounds, 3D fingertip path laterality, and proposed hand-action-object phrasing."
        />

        <div className="overflow-x-auto border border-[#E5E2DC] rounded">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-[#F4F2EC] border-b border-[#E5E2DC] text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
                <th className="px-3 py-2">#</th>
                <th className="px-3 py-2">Original Caption / Enriched Proposal</th>
                <th className="px-3 py-2">3D Laterality (L / R Path)</th>
                <th className="px-3 py-2">Original [s]</th>
                <th className="px-3 py-2">Live Snapped [s]</th>
                <th className="px-3 py-2 text-right">End Cut Speed (m/s)</th>
                <th className="px-3 py-2 text-right">OOV (L/R)</th>
                <th className="px-3 py-2 text-right">Idle / SigLIP</th>
                <th className="px-3 py-2">Flags</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECE9E2]">
              {snappedResult.spans.map((sp) => {
                const orig = sp.original;
                const latStyle = lateralityColor(orig.lateralityClass);
                const isSelected = selectedSpanIdx === orig.index;
                const shifted = Math.abs(sp.boundaryShiftSec) > 1e-4;
                return (
                  <tr
                    key={orig.index}
                    onClick={() => {
                      setSelectedSpanIdx(orig.index);
                      seekToTime(
                        sp.isContiguousEnd ? sp.liveSnappedEndSec : (orig.startSec + orig.endSec) / 2
                      );
                    }}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-[#0F766E]/8' : 'hover:bg-[#FAF9F6]'
                    }`}
                  >
                    <td className="px-3 py-2.5 lab-mono font-semibold text-[#5A6270]">
                      {orig.index}
                    </td>
                    <td className="px-3 py-2.5 max-w-[300px]">
                      <div className="font-medium text-[#141923]">{orig.text}</div>
                      {orig.enrichedCaption && orig.enrichedCaption !== orig.text && (
                        <div className="text-[11px] text-[#0F766E] mt-0.5">
                          Proposal: {orig.enrichedCaption}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 whitespace-nowrap">
                      <Badge tone={latStyle.badge}>{humanizeTag(orig.lateralityClass)}</Badge>
                      <div className="lab-mono text-[10px] text-[#5A6270] mt-1">
                        L {fmtNum(orig.leftTipPathM, 2)}m / R {fmtNum(orig.rightTipPathM, 2)}m ({fmtNum(orig.lateralityRatio, 1)}x)
                      </div>
                    </td>
                    <td className="px-3 py-2.5 lab-mono text-[#5A6270] whitespace-nowrap">
                      [{orig.startSec.toFixed(2)}, {orig.endSec.toFixed(2)}]
                      <div className="text-[10px]">
                        fr {orig.startIdx}..{orig.endIdx}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 lab-mono whitespace-nowrap">
                      <span className={shifted ? 'text-[#0F766E] font-semibold' : 'text-[#141923]'}>
                        [{sp.liveSnappedStartSec.toFixed(2)}, {sp.liveSnappedEndSec.toFixed(2)}]
                      </span>
                      <div className="text-[10px] text-[#5A6270]">
                        {sp.isContiguousEnd
                          ? `dt ${fmtSigned(sp.boundaryShiftSec, 2)}s`
                          : 'terminal / gap'}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-right lab-mono whitespace-nowrap">
                      {sp.origBoundarySpeedMs !== null && sp.liveSnappedBoundarySpeedMs !== null ? (
                        <div>
                          <span className="text-[#C84B31]">{fmtNum(sp.origBoundarySpeedMs, 2)}</span>
                          <span className="text-[#5A6270] mx-1">-&gt;</span>
                          <span className="text-[#0F766E] font-semibold">
                            {fmtNum(sp.liveSnappedBoundarySpeedMs, 2)}
                          </span>
                          {sp.speedReductionPct !== null && sp.speedReductionPct > 0.01 && (
                            <div className="text-[10px] text-[#0F766E]">
                              -{fmtPct(sp.speedReductionPct, 0)}
                            </div>
                          )}
                        </div>
                      ) : (
                        <span className="text-[#9CA3AF]">n/a</span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right lab-mono whitespace-nowrap">
                      <span
                        className={
                          orig.leftOovFrac > 0.25 || orig.rightOovFrac > 0.25
                            ? 'text-[#B45309] font-medium'
                            : 'text-[#5A6270]'
                        }
                      >
                        {fmtPct(orig.leftOovFrac, 0)} / {fmtPct(orig.rightOovFrac, 0)}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right lab-mono whitespace-nowrap text-[#5A6270]">
                      <div>idle {fmtPct(orig.strictIdleFrac, 0)}</div>
                      <div className="text-[10px]">
                        sim {orig.vlmSpanMeanSim !== null ? fmtNum(orig.vlmSpanMeanSim, 2) : 'n/a'}
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex flex-wrap gap-1 max-w-[160px]">
                        {orig.flags.length === 0 ? (
                          <span className="text-[11px] text-[#0F766E]">ok</span>
                        ) : (
                          orig.flags.map((fl) => (
                            <Badge key={fl} tone="terracotta" className="text-[10px]">
                              {fl}
                            </Badge>
                          ))
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
