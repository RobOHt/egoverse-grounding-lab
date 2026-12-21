import { useMemo, useState } from 'react';
import { ArrowUpRight, Check, CheckCircle2, Copy, ShieldAlert, Terminal } from 'lucide-react';
import type {
  CaseEpisode,
  LinterRuleSummary,
  PatchData,
  PatchLiveProbe,
  SummaryData,
} from '../types/data';
import { fmtInt, fmtPct, humanizeTag } from '../lib/format';
import { Badge, KpiCard, SectionHeader, type Tone } from './ui';

interface EosPatchTabProps {
  patch: PatchData;
  summary: SummaryData;
  cases: CaseEpisode[];
  onInspectCase: (episodeHash: string) => void;
}

type LinterCategoryFilter =
  | 'all'
  | 'visible_omission'
  | 'silent_substitution'
  | 'temporal_boundary'
  | 'contract_schema';

function bugModeTone(mode: PatchLiveProbe['bugMode']): Tone {
  if (mode.includes('IndexError')) return 'terracotta';
  if (mode.includes('all-zero')) return 'amber';
  return 'violet';
}

function categoryTone(cat: LinterRuleSummary['category']): Tone {
  switch (cat) {
    case 'visible_omission':
      return 'amber';
    case 'silent_substitution':
      return 'violet';
    case 'temporal_boundary':
      return 'terracotta';
    case 'contract_schema':
      return 'cobalt';
  }
}

export function EosPatchTab({ patch, summary, cases, onInspectCase }: EosPatchTabProps) {
  const { eosBug, linterSummary } = summary;
  const [selectedProbeIdx, setSelectedProbeIdx] = useState<number>(0);
  const [copied, setCopied] = useState(false);
  const [linterCat, setLinterCat] = useState<LinterCategoryFilter>('all');

  const activeProbe = useMemo(
    () => patch.liveProbes[selectedProbeIdx] ?? patch.liveProbes[0] ?? null,
    [patch.liveProbes, selectedProbeIdx]
  );

  const matchingCase = useMemo(
    () => (activeProbe ? cases.find((c) => c.hash === activeProbe.episodeHash) ?? null : null),
    [activeProbe, cases]
  );

  const diffLines = useMemo(() => patch.unifiedDiff.split(/\r?\n/), [patch.unifiedDiff]);

  const filteredRules = useMemo(() => {
    if (linterCat === 'all') return linterSummary;
    return linterSummary.filter((r) => r.category === linterCat);
  }, [linterSummary, linterCat]);

  const upstreamCaughtCount = useMemo(
    () => linterSummary.filter((r) => r.caughtByUpstreamValidate).length,
    [linterSummary]
  );

  async function handleCopyPatch() {
    try {
      await navigator.clipboard.writeText(patch.unifiedDiff);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored in restricted clipboard contexts
    }
  }

  return (
    <div className="space-y-6">
      {/* Top Impact KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        <KpiCard
          tone="terracotta"
          label="Unpadded Frame Loss"
          value={`${fmtInt(eosBug.droppedCurrentFrames)} frames`}
          detail={`${fmtPct(eosBug.droppedCurrentPct)} of ${fmtInt(eosBug.totalCurrentAnnotatedFrames)} current annotated frames silently dropped`}
          subdetail={`${fmtInt(eosBug.unpaddedAffectedEps)}/${fmtInt(eosBug.unpaddedTotalEps)} unpadded annotated episodes affected`}
        />
        <KpiCard
          tone="amber"
          label="Zero-Padded Mono EOS"
          value={`${fmtInt(eosBug.paddedMonoZeroEosEps)} / ${fmtInt(eosBug.totalMonoEps)}`}
          detail="Padded mono episodes read all-zero obs_head_pose at end_idx"
          subdetail="Silent corruption with zero runtime exception"
        />
        <KpiCard
          tone="violet"
          label="Interior Caption Leaks"
          value={fmtInt(eosBug.interiorCaptionLeaks)}
          detail="Contiguous interior spans read next span's start frame as EOS goal"
          subdetail={`${fmtInt(eosBug.affectedAnnotatedEps)}/${fmtInt(eosBug.totalAnnotatedEps)} annotated episodes impacted overall`}
        />
        <KpiCard
          tone="teal"
          label="Upstream Patch & Tests"
          value={`${patch.pytestSummary.passed} / ${patch.pytestSummary.passed + patch.pytestSummary.failed} passed`}
          detail={`Exclusive end_idx fix for ${patch.repo}@${patch.baseCommit}`}
          subdetail={patch.patchFile}
        />
      </section>

      {/* Interactive EOS Loader Bug Simulator */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="INTERACTIVE LOADER PROBE / ZarrActionExpertDataset"
          title="EOS Exclusive-End Off-by-One Bug Simulator"
          subtitle={`Select any live-probed Mecka episode to compare unpatched (${patch.repo}@${patch.baseCommit}) indexing at end_idx against patched exclusive end_idx - 1 tensor reads.`}
          rightSlot={
            matchingCase ? (
              <button
                type="button"
                onClick={() => onInspectCase(matchingCase.hash)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#0F766E] text-white text-xs font-medium hover:bg-[#0D625B] cursor-pointer"
              >
                Open in Timeline
                <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
            ) : null
          }
        />

        {/* Probe Episode Selector */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 mb-4">
          {patch.liveProbes.map((probe, idx) => {
            const active = selectedProbeIdx === idx;
            return (
              <button
                key={`${probe.episodeHash}-${probe.bugMode}-${idx}`}
                type="button"
                onClick={() => setSelectedProbeIdx(idx)}
                className={`text-left p-3 rounded border cursor-pointer transition-colors ${
                  active
                    ? 'bg-white border-[#0F766E] ring-1 ring-[#0F766E]'
                    : 'bg-[#FAF9F6] border-[#E5E2DC] hover:bg-white'
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="lab-mono text-xs font-semibold text-[#141923]">
                    {probe.episodeHash.slice(0, 8)}
                  </span>
                  <Badge tone={bugModeTone(probe.bugMode)} className="text-[10px]">
                    {probe.bugMode}
                  </Badge>
                </div>
                <div className="lab-mono text-[11px] text-[#5A6270] mt-1">
                  {probe.generation} | valid {fmtInt(probe.totalFrames)} / arr {fmtInt(probe.arrayLength)} |{' '}
                  {probe.spanCount} spans
                </div>
                {probe.framesRecovered > 0 && (
                  <div className="lab-mono text-[11px] text-[#0F766E] font-medium mt-0.5">
                    +{fmtInt(probe.framesRecovered)} frames recovered by patch
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Visual Array Buffer Diagram + Side-by-Side Unpatched vs Patched */}
        {activeProbe && (
          <div className="space-y-4">
            {/* Array Buffer Index Diagram */}
            <div className="lab-subcard p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2.5">
                <span className="font-semibold text-[#141923]">
                  Zarr Array Index Boundary Map ({activeProbe.episodeHash.slice(0, 8)})
                </span>
                <span className="lab-mono text-[11px] text-[#5A6270]">
                  valid_len = {fmtInt(activeProbe.totalFrames)} | array_len = {fmtInt(activeProbe.arrayLength)} |{' '}
                  padding = {fmtInt(Math.max(0, activeProbe.arrayLength - activeProbe.totalFrames))} frames
                </span>
              </div>

              {(() => {
                const isPadded = activeProbe.arrayLength > activeProbe.totalFrames;
                const validWidthPct = isPadded ? 74 : 88;
                const padWidthPct = isPadded ? 26 : 12;
                const patchedIdx =
                  matchingCase?.eosProbe.patchedReadIdx ?? Math.max(0, activeProbe.totalFrames - 1);
                const unpatchedIdx =
                  matchingCase?.eosProbe.unpatchedReadIdx ?? activeProbe.totalFrames;
                return (
                  <div className="space-y-2">
                    <div className="flex h-11 w-full rounded overflow-hidden border border-[#D8D4CC] lab-mono text-[11px]">
                      <div
                        style={{ width: `${validWidthPct}%` }}
                        className="bg-[#0F766E]/12 border-r-2 border-r-[#141923] flex items-center justify-between px-3 text-[#0F5E58]"
                      >
                        <span>0 .. {fmtInt(Math.max(0, patchedIdx - 1))}</span>
                        <span className="font-semibold bg-[#0F766E] text-white px-1.5 py-0.5 rounded text-[10px]">
                          Patched read: [{fmtInt(patchedIdx)}]
                        </span>
                      </div>
                      <div
                        style={{ width: `${padWidthPct}%` }}
                        className={`flex items-center justify-center px-2 text-center font-semibold ${
                          isPadded
                            ? 'bg-[#B45309]/15 text-[#92400E]'
                            : 'bg-[#C84B31]/15 text-[#9E3520]'
                        }`}
                      >
                        <span className="bg-[#C84B31] text-white px-1.5 py-0.5 rounded text-[10px]">
                          Unpatched [{fmtInt(unpatchedIdx)}]: {isPadded ? '0-pad' : 'OOB!'}
                        </span>
                      </div>
                    </div>
                    <div className="flex justify-between lab-mono text-[10px] text-[#5A6270]">
                      <span>Start of episode (idx 0)</span>
                      <span>
                        exclusive end_idx = {fmtInt(unpatchedIdx)}{' '}
                        {isPadded
                          ? '(lands inside trailing zero-padded buffer)'
                          : '(equals array_length -> raises IndexError)'}
                      </span>
                    </div>
                  </div>
                );
              })()}
            </div>

            {/* Unpatched vs Patched Comparison Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              <div className="rounded border border-[#C84B31]/35 bg-[#C84B31]/[0.04] p-4">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#9E3520] flex items-center gap-1.5">
                    <ShieldAlert className="w-4 h-4" />
                    Unpatched ({patch.repo}@{patch.baseCommit})
                  </span>
                  <Badge tone="terracotta">Inclusive end_idx bug</Badge>
                </div>
                <p className="text-xs text-[#141923] leading-relaxed">
                  {activeProbe.unpatchedBehavior}
                </p>
                {matchingCase && (
                  <div className="mt-2.5 pt-2 border-t border-[#C84B31]/20 lab-mono text-[11px] text-[#9E3520]">
                    Read idx: {matchingCase.eosProbe.unpatchedReadIdx} -&gt;{' '}
                    {matchingCase.eosProbe.unpatchedResult}
                  </div>
                )}
              </div>

              <div className="rounded border border-[#0F766E]/35 bg-[#0F766E]/[0.04] p-4">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#0F5E58] flex items-center gap-1.5">
                    <CheckCircle2 className="w-4 h-4" />
                    Patched (Exclusive end_idx - 1)
                  </span>
                  <Badge tone="teal">
                    +{fmtInt(activeProbe.framesRecovered)} frames recovered
                  </Badge>
                </div>
                <p className="text-xs text-[#141923] leading-relaxed">
                  {activeProbe.patchedBehavior}
                </p>
                {matchingCase && (
                  <div className="mt-2.5 pt-2 border-t border-[#0F766E]/20 lab-mono text-[11px] text-[#0F5E58]">
                    Read idx: {matchingCase.eosProbe.patchedReadIdx} -&gt;{' '}
                    {matchingCase.eosProbe.patchedResult}
                  </div>
                )}
              </div>
            </div>

            {/* Interior Caption Leak Example (when available on matchingCase) */}
            {matchingCase?.eosProbe.interiorLeakExample && (
              <div className="rounded border border-[#6D28D9]/30 bg-[#6D28D9]/[0.04] p-3.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                  <span className="font-semibold text-[#5B21B6]">
                    Interior Boundary Caption Leak Proof (Boundary Frame{' '}
                    {matchingCase.eosProbe.interiorLeakExample.boundaryFrame})
                  </span>
                  <Badge tone="violet">Contiguous Span Boundary</Badge>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 mt-2">
                  <div className="bg-white border border-[#E5E2DC] rounded p-2">
                    <div className="text-[10px] uppercase tracking-wider text-[#5A6270]">
                      Current Span Caption
                    </div>
                    <div className="font-medium text-[#141923] mt-0.5">
                      {matchingCase.eosProbe.interiorLeakExample.spanText}
                    </div>
                  </div>
                  <div className="bg-white border border-[#C84B31]/30 rounded p-2">
                    <div className="text-[10px] uppercase tracking-wider text-[#9E3520]">
                      Unpatched EOS Read (Leaked)
                    </div>
                    <div className="font-medium text-[#9E3520] mt-0.5">
                      {matchingCase.eosProbe.interiorLeakExample.unpatchedEosText}
                    </div>
                  </div>
                  <div className="bg-white border border-[#0F766E]/30 rounded p-2">
                    <div className="text-[10px] uppercase tracking-wider text-[#0F5E58]">
                      Patched EOS Read (True Terminal)
                    </div>
                    <div className="font-medium text-[#0F5E58] mt-0.5">
                      {matchingCase.eosProbe.interiorLeakExample.patchedEosText}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Unified Diff Viewer + Pytest Verification Checklist */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lab-card p-5 lg:col-span-8">
          <SectionHeader
            kicker="UPSTREAM PATCH ARTIFACT"
            title={patch.targetFile}
            subtitle={`Minimal, backwards-safe unified diff against ${patch.repo}@${patch.baseCommit} (${patch.patchFile}).`}
            rightSlot={
              <button
                type="button"
                onClick={handleCopyPatch}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded border border-[#E5E2DC] bg-[#FAF9F6] text-xs font-medium text-[#141923] hover:bg-[#F4F2EC] cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-[#0F766E]" />
                    Copied Patch
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy Patch
                  </>
                )}
              </button>
            }
          />

          <div className="border border-[#E5E2DC] rounded overflow-x-auto bg-[#FAF9F6]">
            <pre className="lab-mono text-[11px] leading-5 py-2">
              {diffLines.map((line, idx) => {
                let rowCls = 'text-[#374151]';
                if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff ')) {
                  rowCls = 'bg-[#ECE9E2] text-[#141923] font-semibold';
                } else if (line.startsWith('@@')) {
                  rowCls = 'bg-[#1D4ED8]/10 text-[#1E40AF] font-semibold';
                } else if (line.startsWith('+')) {
                  rowCls = 'bg-[#0F766E]/12 text-[#0F5E58]';
                } else if (line.startsWith('-')) {
                  rowCls = 'bg-[#C84B31]/12 text-[#9E3520]';
                }
                return (
                  <div key={idx} className={`px-3 flex ${rowCls}`}>
                    <span className="w-8 shrink-0 select-none text-[#9CA3AF] text-right pr-3">
                      {idx + 1}
                    </span>
                    <span className="whitespace-pre">{line || ' '}</span>
                  </div>
                );
              })}
            </pre>
          </div>
        </div>

        {/* Pytest Checklist */}
        <div className="lab-card p-5 lg:col-span-4 flex flex-col justify-between">
          <div>
            <SectionHeader
              kicker="VERIFICATION SUITE"
              title="Pytest Regression Checklist"
              subtitle={`${patch.pytestSummary.passed} passed, ${patch.pytestSummary.failed} failed against real Mecka Zarr schemas.`}
            />

            <div className="space-y-2">
              {patch.pytestSummary.cases.map((tc) => (
                <div key={tc.name} className="lab-subcard p-2.5 space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="lab-mono text-[11px] font-semibold text-[#141923] break-all">
                      {tc.name}
                    </span>
                    <Badge tone="teal" className="lab-mono uppercase text-[10px]">
                      {tc.status}
                    </Badge>
                  </div>
                  <p className="text-[11px] text-[#5A6270] leading-snug">{tc.detail}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-[#E5E2DC] flex items-center gap-2 text-[11px] text-[#5A6270]">
            <Terminal className="w-3.5 h-3.5 shrink-0 text-[#0F766E]" />
            <span>
              All unit tests validate unpadded boundary clamping, padded zero-EOS prevention, and
              interior caption isolation.
            </span>
          </div>
        </div>
      </section>

      {/* Extended annotation_v1 Multimodal Linter Matrix */}
      <section className="lab-card p-5">
        <SectionHeader
          kicker="MULTIMODAL QUALITY GATE / 10-RULE LINTER"
          title="Extended annotation_v1 Linter vs. Upstream validate.py"
          subtitle={`Upstream validate.py enforces ${upstreamCaughtCount} schema rule while missing ${linterSummary.length - upstreamCaughtCount} multimodal kinematic, visibility, boundary, and loader contract failure modes across all ${fmtInt(summary.corpus.totalEpisodes)} episodes.`}
          rightSlot={
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  { id: 'all', label: `All (${linterSummary.length})` },
                  { id: 'visible_omission', label: 'Visible Omission' },
                  { id: 'silent_substitution', label: 'Silent Substitution' },
                  { id: 'temporal_boundary', label: 'Temporal Boundary' },
                  { id: 'contract_schema', label: 'Contract & Schema' },
                ] as const
              ).map((pill) => (
                <button
                  key={pill.id}
                  type="button"
                  onClick={() => setLinterCat(pill.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded border cursor-pointer transition-colors ${
                    linterCat === pill.id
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

        <div className="overflow-x-auto border border-[#E5E2DC] rounded">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-[#F4F2EC] border-b border-[#E5E2DC] text-[11px] font-semibold uppercase tracking-wider text-[#5A6270]">
                <th className="px-3 py-2">Rule ID</th>
                <th className="px-3 py-2">Rule Name &amp; Check</th>
                <th className="px-3 py-2">Category</th>
                <th className="px-3 py-2 text-center">Upstream validate.py</th>
                <th className="px-3 py-2 text-right">Failed Episodes</th>
                <th className="px-3 py-2 text-right">Failed Spans</th>
                <th className="px-3 py-2 w-36">Episode Failure Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECE9E2]">
              {filteredRules.map((rule) => {
                const rate =
                  rule.totalCheckedEpisodes > 0
                    ? rule.failedEpisodes / rule.totalCheckedEpisodes
                    : 0;
                return (
                  <tr key={rule.ruleId} className="hover:bg-[#FAF9F6]">
                    <td className="px-3 py-2.5 lab-mono font-semibold text-[#141923] whitespace-nowrap">
                      {rule.ruleId}
                    </td>
                    <td className="px-3 py-2.5 max-w-[340px]">
                      <div className="font-medium text-[#141923]">{rule.name}</div>
                      <div className="text-[11px] text-[#5A6270] mt-0.5 leading-snug">
                        {rule.description}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 whitespace-nowrap">
                      <Badge tone={categoryTone(rule.category)}>
                        {humanizeTag(rule.category)}
                      </Badge>
                    </td>
                    <td className="px-3 py-2.5 text-center whitespace-nowrap">
                      {rule.caughtByUpstreamValidate ? (
                        <Badge tone="teal">Caught</Badge>
                      ) : (
                        <Badge tone="terracotta">Missed</Badge>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right lab-mono whitespace-nowrap">
                      <strong className="text-[#141923]">{fmtInt(rule.failedEpisodes)}</strong>
                      <span className="text-[#5A6270]"> / {fmtInt(rule.totalCheckedEpisodes)}</span>
                    </td>
                    <td className="px-3 py-2.5 text-right lab-mono text-[#374151] whitespace-nowrap">
                      {fmtInt(rule.failedSpans)}
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-2">
                        <div className="flex-1 h-2 bg-[#ECE9E2] rounded-sm overflow-hidden">
                          <div
                            className="h-full bg-[#C84B31]"
                            style={{ width: `${Math.max(2, Math.min(100, rate * 100))}%` }}
                          />
                        </div>
                        <span className="lab-mono text-[11px] text-[#141923] w-11 text-right">
                          {fmtPct(rate, 1)}
                        </span>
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
