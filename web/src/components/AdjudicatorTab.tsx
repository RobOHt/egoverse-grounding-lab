import { useMemo, useState } from 'react';
import { ArrowUpRight, Compass, RotateCcw } from 'lucide-react';
import type {
  AdjudicationLabel,
  BenchmarkData,
  CaseEpisode,
  VlmPickLabel,
} from '../types/data';
import { computeAdjudicationStats } from '../lib/groundingEngine';
import { fmtNum, fmtPct, fmtSigned, humanizeTag } from '../lib/format';
import { Badge, KeyframeImage, KpiCard, SectionHeader, type Tone } from './ui';

interface AdjudicatorTabProps {
  benchmark: BenchmarkData;
  cases: CaseEpisode[];
  onInspectCase: (episodeHash: string) => void;
}

type CardFilter =
  | 'all'
  | 'disagreements'
  | 'db_right'
  | 'zarr_right'
  | 'direction_traps'
  | 'overridden';

const HUMAN_LABEL_OPTIONS: Array<{ value: AdjudicationLabel; label: string; tone: Tone }> = [
  { value: 'db_right', label: 'DB right', tone: 'cobalt' },
  { value: 'zarr_right', label: 'Zarr right', tone: 'teal' },
  { value: 'both_ok', label: 'Both ok', tone: 'neutral' },
  { value: 'both_wrong', label: 'Both wrong', tone: 'terracotta' },
];

const VLM_COLS: VlmPickLabel[] = ['db_right', 'zarr_right', 'tie'];

function pickTone(label: AdjudicationLabel | VlmPickLabel): Tone {
  switch (label) {
    case 'db_right':
      return 'cobalt';
    case 'zarr_right':
      return 'teal';
    case 'both_wrong':
      return 'terracotta';
    case 'both_ok':
    case 'tie':
      return 'neutral';
  }
}

export function AdjudicatorTab({ benchmark, cases, onInspectCase }: AdjudicatorTabProps) {
  const [overrides, setOverrides] = useState<Record<string, AdjudicationLabel>>({});
  const [filter, setFilter] = useState<CardFilter>('all');

  const stats = useMemo(
    () => computeAdjudicationStats(benchmark.adjudicationItems, overrides),
    [benchmark.adjudicationItems, overrides]
  );

  const caseByHash = useMemo(() => {
    const map = new Map<string, CaseEpisode>();
    for (const c of cases) map.set(c.hash, c);
    return map;
  }, [cases]);

  const directionCases = useMemo(
    () => cases.filter((c) => c.vlmAdjudication.directionTest !== null),
    [cases]
  );

  const filteredItems = useMemo(() => {
    return benchmark.adjudicationItems.filter((item) => {
      const effective = overrides[item.id] ?? item.visualAuditLabel;
      const isOverridden =
        overrides[item.id] !== undefined && overrides[item.id] !== item.visualAuditLabel;
      const isDecisive = effective === 'db_right' || effective === 'zarr_right';
      const disagrees = isDecisive && item.vlmPick !== effective;

      switch (filter) {
        case 'disagreements':
          return disagrees;
        case 'db_right':
          return effective === 'db_right';
        case 'zarr_right':
          return effective === 'zarr_right';
        case 'direction_traps':
          return item.hasDirectionTrap;
        case 'overridden':
          return isOverridden;
        default:
          return true;
      }
    });
  }, [benchmark.adjudicationItems, overrides, filter]);

  function setItemLabel(id: string, next: AdjudicationLabel, original: AdjudicationLabel) {
    setOverrides((prev) => {
      const copy = { ...prev };
      if (next === original) {
        delete copy[id];
      } else {
        copy[id] = next;
      }
      return copy;
    });
  }

  const ci = stats.agreementWilsonCI;

  return (
    <div className="space-y-6">
      {/* Live Adjudication KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        <KpiCard
          tone="teal"
          label="SigLIP Directional Agreement"
          value={stats.decisiveCount > 0 ? fmtPct(stats.agreementAccuracy) : 'n/a'}
          detail={`${stats.decisiveAgreed}/${stats.decisiveCount} decisive items match human truth`}
          subdetail={`95% Wilson CI: [${fmtPct(ci.lower)}, ${fmtPct(ci.upper)}]`}
        />
        <KpiCard
          tone="cobalt"
          label="Cohen's Kappa (Live)"
          value={fmtNum(stats.cohensKappa, 3)}
          detail="Chance-corrected agreement across decisive directional picks"
          subdetail={`Model: ${benchmark.modelId}`}
        />
        <KpiCard
          tone="terracotta"
          label="Bidirectional Hallucination Split"
          value={`${stats.zarrHallucinationCount} Zarr / ${stats.dbHallucinationCount} DB`}
          detail="Errors flow in both directions: Zarr wrong (DB right) and DB wrong (Zarr right)"
          subdetail={`Both ok: ${stats.counts.both_ok} | Both wrong: ${stats.counts.both_wrong}`}
        />
        <KpiCard
          tone={stats.overrideCount > 0 ? 'amber' : 'neutral'}
          label="Interactive Relabel State"
          value={`${stats.overrideCount} edited`}
          detail={`${stats.total} audited episodes in adjudication pool`}
          subdetail={
            stats.overrideCount > 0
              ? 'Metrics and confusion matrix reflect your live edits'
              : 'Click any item label below to test sensitivity'
          }
        />
      </section>

      {/* Confusion Matrix + Direction-Blindness Proof */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* 4x3 Confusion Matrix */}
        <div className="lab-card p-5 lg:col-span-5 flex flex-col justify-between">
          <div>
            <SectionHeader
              kicker="LIVE AGREEMENT MATRIX"
              title="Human Ground Truth vs. SigLIP Automatic Pick"
              subtitle="Updates immediately as you relabel any episode card below."
              rightSlot={
                stats.overrideCount > 0 ? (
                  <button
                    type="button"
                    onClick={() => setOverrides({})}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-[#C84B31]/30 bg-[#C84B31]/10 text-[#9E3520] text-xs font-medium cursor-pointer hover:bg-[#C84B31]/15"
                  >
                    <RotateCcw className="w-3 h-3" />
                    Reset all ({stats.overrideCount})
                  </button>
                ) : null
              }
            />

            <div className="overflow-x-auto border border-[#E5E2DC] rounded">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="bg-[#F4F2EC] border-b border-[#E5E2DC] text-[11px] text-[#5A6270] uppercase tracking-wider">
                    <th className="px-3 py-2 text-left">Human \ SigLIP</th>
                    {VLM_COLS.map((col) => (
                      <th key={col} className="px-2.5 py-2 text-center">
                        {humanizeTag(col)}
                      </th>
                    ))}
                    <th className="px-2.5 py-2 text-right">Row</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ECE9E2]">
                  {(['db_right', 'zarr_right', 'both_ok', 'both_wrong'] as const).map((row) => {
                    const rowSum = stats.counts[row];
                    return (
                      <tr key={row}>
                        <td className="px-3 py-2 font-medium text-[#141923] whitespace-nowrap">
                          {humanizeTag(row)}
                        </td>
                        {VLM_COLS.map((col) => {
                          const cell = stats.confusionMatrix[row][col];
                          const isMatch = row === col;
                          const isError =
                            (row === 'db_right' && col === 'zarr_right') ||
                            (row === 'zarr_right' && col === 'db_right');
                          return (
                            <td
                              key={col}
                              className={`px-2.5 py-2 text-center lab-mono font-semibold ${
                                isMatch && cell > 0
                                  ? 'bg-[#0F766E]/12 text-[#0F5E58]'
                                  : isError && cell > 0
                                  ? 'bg-[#C84B31]/12 text-[#9E3520]'
                                  : 'text-[#5A6270]'
                              }`}
                            >
                              {cell}
                            </td>
                          );
                        })}
                        <td className="px-2.5 py-2 text-right lab-mono font-semibold text-[#141923] bg-[#FAF9F6]">
                          {rowSum}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="mt-3 pt-2.5 border-t border-[#E5E2DC] text-[11px] text-[#5A6270] leading-relaxed">
            Neither Mecka Explorer DB nor Zarr annotations is a unilateral source of truth. Cross-modal
            visual verification is required to arbitrate object mismatches before post-training.
          </div>
        </div>

        {/* Static VLM Direction-Blindness Proof */}
        <div className="lab-card p-5 lg:col-span-7 border-l-4 border-l-[#B45309]">
          <SectionHeader
            kicker="NEGATIVE RESULT / STATIC VLM LIMITATION"
            title="Quantitative Direction-Blindness Proof (Forward vs. Reversed Prompts)"
            subtitle={benchmark.directionTrapSummary.conclusion}
            rightSlot={
              <div className="flex items-center gap-1.5">
                <Badge tone="amber" className="lab-mono">
                  <Compass className="w-3 h-3" />
                  Mean |delta|: {fmtNum(benchmark.directionTrapSummary.meanAbsDelta, 4)}
                </Badge>
                <Badge tone="terracotta" className="lab-mono">
                  Correct dir: {benchmark.directionTrapSummary.correctDirectionCount}/
                  {benchmark.directionTrapSummary.testedEpisodes}
                </Badge>
              </div>
            }
          />

          {directionCases.length === 0 ? (
            <div className="text-xs text-[#5A6270] py-4">
              No episode direction tests present in cases.json.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {directionCases.map((ep) => {
                const dt = ep.vlmAdjudication.directionTest;
                if (!dt) return null;
                const maxSim = Math.max(0.35, dt.forwardSim, dt.reverseSim);
                const previewFrame = ep.frames[0]?.imageUrl ?? null;
                return (
                  <div key={ep.hash} className="lab-subcard p-3 flex flex-col justify-between gap-2.5">
                    <div>
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-1.5">
                          <span className="lab-mono text-xs font-semibold text-[#141923]">
                            {ep.shortHash}
                          </span>
                          <Badge tone={dt.staticVlmBlind ? 'terracotta' : 'teal'}>
                            {dt.staticVlmBlind ? 'Static VLM Blind' : 'Resolved'}
                          </Badge>
                        </div>
                        <button
                          type="button"
                          onClick={() => onInspectCase(ep.hash)}
                          className="inline-flex items-center gap-0.5 text-[11px] font-medium text-[#0F766E] hover:underline cursor-pointer"
                        >
                          Timeline
                          <ArrowUpRight className="w-3 h-3" />
                        </button>
                      </div>

                      {previewFrame && (
                        <KeyframeImage
                          src={previewFrame}
                          alt={`${ep.shortHash} direction test`}
                          className="w-full h-24 object-cover rounded border border-[#E5E2DC] mb-2.5"
                        />
                      )}

                      <div className="space-y-2 text-xs">
                        <div>
                          <div className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="font-semibold text-[#0F766E]">Forward (True)</span>
                            <span className="lab-mono font-semibold text-[#141923]">
                              {fmtNum(dt.forwardSim, 4)}
                            </span>
                          </div>
                          <div className="text-[11px] text-[#374151] mt-0.5">{dt.forwardPrompt}</div>
                          <div className="h-2 bg-[#ECE9E2] rounded-sm overflow-hidden mt-1">
                            <div
                              className="h-full bg-[#0F766E]"
                              style={{ width: `${Math.min(100, (dt.forwardSim / maxSim) * 100)}%` }}
                            />
                          </div>
                        </div>

                        <div>
                          <div className="flex items-center justify-between gap-2 text-[11px]">
                            <span className="font-semibold text-[#C84B31]">Reversed (False)</span>
                            <span className="lab-mono font-semibold text-[#141923]">
                              {fmtNum(dt.reverseSim, 4)}
                            </span>
                          </div>
                          <div className="text-[11px] text-[#374151] mt-0.5">{dt.reversePrompt}</div>
                          <div className="h-2 bg-[#ECE9E2] rounded-sm overflow-hidden mt-1">
                            <div
                              className="h-full bg-[#C84B31]"
                              style={{ width: `${Math.min(100, (dt.reverseSim / maxSim) * 100)}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-between pt-2 border-t border-[#E5E2DC] lab-mono text-[11px]">
                      <span className="text-[#5A6270]">Delta (Fwd - Rev):</span>
                      <span
                        className={`font-semibold ${
                          dt.delta <= 0.01 ? 'text-[#C84B31]' : 'text-[#0F766E]'
                        }`}
                      >
                        {fmtSigned(dt.delta, 4)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* Filterable Bidirectional Adjudication Cards */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="INTERACTIVE AUDIT WORKBENCH"
          title="Side-by-Side DB vs. Zarr Hallucination Adjudicator"
          subtitle="Compare Mecka Explorer DB metadata, Zarr span captions, and Zarr task_description attributes against visual keyframe evidence and SigLIP cosine similarity. Click any label to relabel and recompute agreement metrics."
          rightSlot={
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  { id: 'all', label: `All (${benchmark.adjudicationItems.length})` },
                  { id: 'disagreements', label: 'SigLIP Disagreements' },
                  { id: 'db_right', label: `DB Right (${stats.counts.db_right})` },
                  { id: 'zarr_right', label: `Zarr Right (${stats.counts.zarr_right})` },
                  { id: 'direction_traps', label: 'Direction Traps' },
                  { id: 'overridden', label: `Edited (${stats.overrideCount})` },
                ] as const
              ).map((pill) => (
                <button
                  key={pill.id}
                  type="button"
                  onClick={() => setFilter(pill.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                    filter === pill.id
                      ? 'bg-[#141923] text-white border-[#141923]'
                      : 'bg-[#FAF9F6] text-[#5A6270] border-[#E5E2DC] hover:text-[#141923]'
                  }`}
                >
                  {pill.label}
                </button>
              ))}
            </div>
          }
        />

        {filteredItems.length === 0 ? (
          <div className="py-8 text-center text-xs text-[#5A6270]">
            No adjudication items match this filter.
          </div>
        ) : (
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
            {filteredItems.map((item) => {
              const effectiveLabel = overrides[item.id] ?? item.visualAuditLabel;
              const isEdited =
                overrides[item.id] !== undefined && overrides[item.id] !== item.visualAuditLabel;
              const hasCase = caseByHash.has(item.episodeHash);
              const isDecisive =
                effectiveLabel === 'db_right' || effectiveLabel === 'zarr_right';
              const siglipAgrees = isDecisive ? item.vlmPick === effectiveLabel : null;
              const maxBar = Math.max(0.35, item.siglipDbSim, item.siglipZarrSim);

              return (
                <article
                  key={item.id}
                  className={`rounded border p-4 flex flex-col justify-between gap-3 ${
                    isEdited
                      ? 'border-[#B45309] bg-[#B45309]/[0.02]'
                      : 'border-[#E5E2DC] bg-[#FFFFFF]'
                  }`}
                >
                  {/* Top Header + Thumbnail */}
                  <div className="flex flex-col sm:flex-row gap-3">
                    <div className="sm:w-40 shrink-0">
                      <KeyframeImage
                        src={item.frameUrl}
                        alt={`${item.shortHash} audit frame`}
                        className="w-full h-28 object-cover rounded border border-[#E5E2DC]"
                      />
                    </div>
                    <div className="flex-1 min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="lab-mono text-xs font-semibold text-[#141923]">
                            {item.shortHash}
                          </span>
                          <Badge tone="neutral" className="lab-mono">
                            Overlap {fmtPct(item.tokenOverlap, 0)}
                          </Badge>
                          {item.hasDirectionTrap && <Badge tone="amber">Direction Trap</Badge>}
                          {isEdited && <Badge tone="amber">Edited</Badge>}
                        </div>
                        {hasCase && (
                          <button
                            type="button"
                            onClick={() => onInspectCase(item.episodeHash)}
                            className="inline-flex items-center gap-0.5 text-[11px] font-medium text-[#0F766E] hover:underline cursor-pointer"
                          >
                            Timeline
                            <ArrowUpRight className="w-3 h-3" />
                          </button>
                        )}
                      </div>

                      {/* 3 Sources */}
                      <div className="space-y-1.5 text-xs">
                        <div className="bg-[#1D4ED8]/[0.05] border border-[#1D4ED8]/20 rounded px-2.5 py-1.5">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#1E40AF]">
                            Source A: Mecka Explorer DB
                          </div>
                          <div className="font-medium text-[#141923]">{item.dbTask}</div>
                          <div className="text-[11px] text-[#374151] line-clamp-2">
                            {item.dbDescription}
                          </div>
                        </div>

                        <div className="bg-[#0F766E]/[0.05] border border-[#0F766E]/20 rounded px-2.5 py-1.5">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#0F5E58]">
                            Source B: Zarr Annotations
                          </div>
                          <div className="text-[11px] text-[#141923] line-clamp-2">
                            {item.zarrCaptionsPreview}
                          </div>
                        </div>

                        <div className="bg-[#FAF9F6] border border-[#E5E2DC] rounded px-2.5 py-1">
                          <span className="text-[10px] font-semibold uppercase tracking-wider text-[#5A6270] mr-1.5">
                            Source C (Zarr Attr):
                          </span>
                          <span className="text-[11px] text-[#374151]">
                            {item.zarrAttrDescription || 'none'}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* SigLIP Score Comparison */}
                  <div className="lab-subcard px-3 py-2 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <span className="font-semibold text-[#141923]">
                        SigLIP Visual-Text Alignment
                      </span>
                      <div className="flex items-center gap-2 lab-mono">
                        <span>Margin (DB - Zarr): {fmtSigned(item.siglipMargin, 3)}</span>
                        <Badge tone={pickTone(item.vlmPick)}>
                          Pick: {humanizeTag(item.vlmPick)}
                        </Badge>
                        {siglipAgrees !== null && (
                          <Badge tone={siglipAgrees ? 'teal' : 'terracotta'}>
                            {siglipAgrees ? 'Matches Truth' : 'Disagrees'}
                          </Badge>
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-2 gap-3 text-[11px]">
                      <div>
                        <div className="flex justify-between lab-mono">
                          <span className="text-[#1E40AF]">DB Sim</span>
                          <span className="font-semibold">{fmtNum(item.siglipDbSim, 3)}</span>
                        </div>
                        <div className="h-1.5 bg-[#E5E2DC] rounded-sm overflow-hidden mt-0.5">
                          <div
                            className="h-full bg-[#1D4ED8]"
                            style={{ width: `${Math.min(100, (item.siglipDbSim / maxBar) * 100)}%` }}
                          />
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between lab-mono">
                          <span className="text-[#0F5E58]">Zarr Sim</span>
                          <span className="font-semibold">{fmtNum(item.siglipZarrSim, 3)}</span>
                        </div>
                        <div className="h-1.5 bg-[#E5E2DC] rounded-sm overflow-hidden mt-0.5">
                          <div
                            className="h-full bg-[#0F766E]"
                            style={{
                              width: `${Math.min(100, (item.siglipZarrSim / maxBar) * 100)}%`,
                            }}
                          />
                        </div>
                      </div>
                    </div>

                    <div className="text-[11px] text-[#5A6270] pt-1 border-t border-[#ECE9E2]">
                      <strong className="text-[#374151]">Visual Audit Note:</strong> {item.auditReason}
                    </div>
                  </div>

                  {/* Interactive Human Relabeling Controls */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <span className="text-[11px] font-semibold text-[#5A6270] uppercase tracking-wider">
                      Adjudication Label:
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {HUMAN_LABEL_OPTIONS.map((opt) => {
                        const active = effectiveLabel === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => setItemLabel(item.id, opt.value, item.visualAuditLabel)}
                            className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                              active
                                ? opt.value === 'db_right'
                                  ? 'bg-[#1D4ED8] text-white border-[#1D4ED8]'
                                  : opt.value === 'zarr_right'
                                  ? 'bg-[#0F766E] text-white border-[#0F766E]'
                                  : opt.value === 'both_wrong'
                                  ? 'bg-[#C84B31] text-white border-[#C84B31]'
                                  : 'bg-[#141923] text-white border-[#141923]'
                                : 'bg-[#FAF9F6] text-[#374151] border-[#E5E2DC] hover:bg-[#F4F2EC]'
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
