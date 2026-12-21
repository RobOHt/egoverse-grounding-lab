import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  FileCode2,
  GitCompare,
  RefreshCw,
  Scale,
} from 'lucide-react';
import type { WorkbenchBundle } from './types/data';
import { loadWorkbenchBundle } from './lib/dataLoader';
import { OverviewTab } from './components/OverviewTab';
import { TimelineWorkbenchTab } from './components/TimelineWorkbenchTab';
import { AdjudicatorTab } from './components/AdjudicatorTab';
import { VerifierPostTrainTab } from './components/VerifierPostTrainTab';
import { EosPatchTab } from './components/EosPatchTab';

type TabId = 'overview' | 'timeline' | 'adjudicator' | 'verifier' | 'patch';

const TABS: Array<{ id: TabId; label: string; shortLabel: string; icon: typeof BarChart3 }> = [
  { id: 'overview', label: 'Overview & Audit', shortLabel: 'Overview', icon: BarChart3 },
  { id: 'timeline', label: 'Timeline Workbench', shortLabel: 'Timeline', icon: Activity },
  { id: 'adjudicator', label: 'Adjudicator', shortLabel: 'Adjudicator', icon: Scale },
  { id: 'verifier', label: 'Verifier & Post-Train', shortLabel: 'Verifier', icon: GitCompare },
  { id: 'patch', label: 'EOS Patch & Linter', shortLabel: 'EOS Patch', icon: FileCode2 },
];

const VALID_TABS = new Set<TabId>(TABS.map((t) => t.id));

function readHashTab(): TabId {
  if (typeof window === 'undefined') return 'overview';
  const raw = window.location.hash.replace(/^#/, '').split('?')[0] as TabId;
  return VALID_TABS.has(raw) ? raw : 'overview';
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>(() => readHashTab());
  const [bundle, setBundle] = useState<WorkbenchBundle | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCaseHash, setSelectedCaseHash] = useState<string>('');

  const navigateTab = useCallback((nextTab: TabId) => {
    setActiveTab(nextTab);
    if (typeof window !== 'undefined') {
      const targetHash = `#${nextTab}`;
      if (window.location.hash !== targetHash) {
        window.history.pushState(null, '', targetHash);
      }
      window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior });
    }
  }, []);

  useEffect(() => {
    const onHashChange = () => setActiveTab(readHashTab());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const fetchAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await loadWorkbenchBundle();
      setBundle(data);
      setSelectedCaseHash((prev) => prev || data.cases[0]?.hash || '');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load workbench JSON datasets.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll]);

  const handleInspectCase = useCallback(
    (episodeHash: string) => {
      setSelectedCaseHash(episodeHash);
      navigateTab('timeline');
    },
    [navigateTab]
  );

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#141923]">
      {/* Top Sticky Scientific Header & Navigation */}
      <header className="sticky top-0 z-30 bg-[#FFFFFF]/95 backdrop-blur border-b border-[#E5E2DC]">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6">
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2 py-3">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded bg-[#141923] text-[#FAF9F6] flex items-center justify-center lab-mono text-xs font-semibold shrink-0">
                EG
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-sm sm:text-base font-semibold tracking-tight text-[#141923]">
                    EgoVerse Grounding Lab
                  </h1>
                  <span className="hidden sm:inline-block lab-mono text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#F4F2EC] border border-[#E5E2DC] text-[#5A6270]">
                    Mecka 493-Episode Audit
                  </span>
                </div>
                <p className="text-[11px] text-[#5A6270] hidden sm:block">
                  3D Kinematics, SigLIP Visual Verification, GRPO Preference Builder &amp; Zarr EOS Patch Workbench
                </p>
              </div>
            </div>

            {bundle && (
              <div className="hidden xl:flex items-center gap-3 lab-mono text-[11px] text-[#5A6270]">
                <span>{bundle.summary.corpus.totalEpisodes} eps</span>
                <span className="text-[#D0CCC4]">|</span>
                <span>{bundle.summary.corpus.totalSpans} spans</span>
                <span className="text-[#D0CCC4]">|</span>
                <span>{bundle.cases.length} cases</span>
                <span className="text-[#D0CCC4]">|</span>
                <span>{bundle.summary.vlmModel.modelId}</span>
              </div>
            )}
          </div>

          {/* Tab Navigation Bar */}
          <nav
            aria-label="Workbench sections"
            className="flex items-center gap-1 overflow-x-auto -mb-px"
          >
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => navigateTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
                    isActive
                      ? 'border-[#0F766E] text-[#141923]'
                      : 'border-transparent text-[#5A6270] hover:text-[#141923] hover:border-[#D0CCC4]'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-[#0F766E]' : 'text-[#5A6270]'}`} />
                  <span className="hidden sm:inline">{tab.label}</span>
                  <span className="sm:hidden">{tab.shortLabel}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {loading ? (
          <div className="lab-card p-10 flex flex-col items-center justify-center text-center gap-3">
            <RefreshCw className="w-5 h-5 text-[#0F766E] animate-spin" />
            <div className="text-sm font-medium text-[#141923]">
              Loading EgoVerse Grounding Lab telemetry bundles...
            </div>
            <div className="lab-mono text-xs text-[#5A6270]">
              Fetching summary.json, episodes.json, cases.json, benchmark.json, dpo_pairs.json, patch.json
            </div>
          </div>
        ) : error || !bundle ? (
          <div className="lab-card p-8 border-l-4 border-l-[#C84B31] max-w-2xl mx-auto">
            <h2 className="text-sm font-semibold text-[#9E3520]">
              Dataset Bundle Unavailable
            </h2>
            <p className="text-xs text-[#374151] mt-1.5 leading-relaxed">
              {error ?? 'One or more required JSON artifacts could not be loaded.'}
            </p>
            <p className="lab-mono text-[11px] text-[#5A6270] mt-2">
              Expected static assets under ./data/ (summary.json, episodes.json, cases.json,
              benchmark.json, dpo_pairs.json, patch.json).
            </p>
            <button
              type="button"
              onClick={() => void fetchAll()}
              className="mt-4 inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#141923] text-white text-xs font-medium cursor-pointer hover:bg-[#273042]"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retry Load
            </button>
          </div>
        ) : (
          <>
            {activeTab === 'overview' && (
              <OverviewTab
                summary={bundle.summary}
                episodes={bundle.episodes}
                cases={bundle.cases}
                onInspectCase={handleInspectCase}
              />
            )}
            {activeTab === 'timeline' && (
              <TimelineWorkbenchTab
                cases={bundle.cases}
                selectedCaseHash={selectedCaseHash}
                onSelectCase={setSelectedCaseHash}
              />
            )}
            {activeTab === 'adjudicator' && (
              <AdjudicatorTab
                benchmark={bundle.benchmark}
                cases={bundle.cases}
                onInspectCase={handleInspectCase}
              />
            )}
            {activeTab === 'verifier' && (
              <VerifierPostTrainTab
                benchmark={bundle.benchmark}
                dpo={bundle.dpo}
                cases={bundle.cases}
                onInspectCase={handleInspectCase}
              />
            )}
            {activeTab === 'patch' && (
              <EosPatchTab
                patch={bundle.patch}
                summary={bundle.summary}
                cases={bundle.cases}
                onInspectCase={handleInspectCase}
              />
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-[#E5E2DC] bg-[#FFFFFF] py-3.5 mt-8">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11px] text-[#5A6270]">
          <div>
            EgoVerse Grounding Lab: empirical audit of Mecka EgoVerse annotations, 3D kinematics,
            and Zarr loader contracts. Zero operator IDs or PII included.
          </div>
          {bundle && (
            <div className="lab-mono">
              Generated {bundle.summary.generatedAt} | VLM: {bundle.summary.vlmModel.modelId} (
              {bundle.summary.vlmModel.framesScored} frames)
            </div>
          )}
        </div>
      </footer>
    </div>
  );
}

export default App;
