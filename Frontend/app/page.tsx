'use client'

import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Check,
  ChevronRight,
  Database,
  ExternalLink,
  FileCheck2,
  FileSearch,
  History,
  Info,
  LayoutDashboard,
  Menu,
  Plus,
  RefreshCw,
  Search,
  Server,
  Settings2,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import { AiAssistant, type AssistantTurn } from '@/components/ai-assistant'
import { LiveVerification } from '@/components/live-verification'
import {
  API_BASE_URL,
  CANONICAL_SCHEMES,
  DEFAULT_VERIFY_TIMEOUT_MS,
  fetchClaimEvidence,
  fetchDatabaseHealth,
  fetchHealth,
  fetchRuntimeProfile,
  fetchVerificationClaims,
  fetchVerificationDetail,
  fetchVerifications,
  type ClaimHistoryItem,
  type DatabaseHealthResponse,
  type EvidenceHistoryItem,
  type HealthResponse,
  type RuntimeProfileResponse,
  type VerificationHandoffPayload,
  type VerificationRunDetail,
  type VerificationRunSummary,
} from '@/lib/api'

const navItems = [
  ['Overview', LayoutDashboard],
  ['Verify Answer', FileCheck2],
  ['AI Assistant', Sparkles],
  ['Verification History', History],
  ['Evidence Explorer', FileSearch],
  ['Government Sources', Database],
  ['Analytics', BarChart3],
  ['Settings', Settings2],
] as const

const stages = [
  'Claim Extraction (C1)',
  'Classification (C2)',
  'Dense Retrieval (C3)',
  'Claim Matching (C4)',
  'Evidence Ranking (C5)',
  'NLI & Consistency',
  'Temporal & Provenance',
  'Contradiction Check',
  'Final Decision (D8)',
]

const BENCHMARK_RESULTS = [
  { id: 'B1', name: 'TF-IDF + Logistic Regression', devAcc: '58.0%', testAcc: '55.0%', testMacroF1: '0.3307' },
  { id: 'B2', name: 'TF-IDF + Decision Tree', devAcc: '42.0%', testAcc: '51.0%', testMacroF1: '0.2888' },
  { id: 'B3', name: 'TF-IDF + Random Forest', devAcc: '61.0%', testAcc: '56.0%', testMacroF1: '0.3496' },
  { id: 'B4', name: 'TF-IDF + Linear SVM', devAcc: '62.0%', testAcc: '54.0%', testMacroF1: '0.3295' },
  { id: 'B5', name: 'Standalone Qwen3-4B', devAcc: '37.0%', testAcc: '27.0%', testMacroF1: '0.0922' },
  { id: 'B6', name: 'Corrected Standard RAG', devAcc: '57.0%', testAcc: '40.0%', testMacroF1: '0.2493' },
  { id: 'B7', name: 'Proposed Verity AI (C4)', devAcc: '61.0%', testAcc: '33.0%', testMacroF1: '0.2622' },
] as const

const C4_SCHEME_CORPUS = [
  { scheme: 'PM-KISAN', registeredSources: 4, indexedDocs: 3, portal: 'https://pmkisan.gov.in' },
  { scheme: 'Ayushman Bharat PM-JAY', registeredSources: 4, indexedDocs: 3, portal: 'https://pmjay.gov.in' },
  { scheme: 'PM Awas Yojana Urban', registeredSources: 4, indexedDocs: 3, portal: 'https://pmaymis.gov.in' },
  { scheme: 'PM Ujjwala Yojana', registeredSources: 4, indexedDocs: 3, portal: 'https://pmuy.gov.in' },
  { scheme: 'National Scholarship Portal - CSSS', registeredSources: 3, indexedDocs: 2, portal: 'https://scholarships.gov.in' },
] as const

function Logo() {
  return (
    <div className="flex items-center gap-3">
      <div className="flex size-9 items-center justify-center rounded-xl bg-[#172554] text-white">
        <ShieldCheck className="size-5" />
      </div>
      <div>
        <div className="font-semibold tracking-tight text-[#172554]">VerityAI</div>
        <div className="text-[10px] font-medium uppercase tracking-[.15em] text-slate-400">Evidence Intelligence</div>
      </div>
    </div>
  )
}

function Badge({ children, tone = 'slate' }: { children: React.ReactNode; tone?: 'green' | 'red' | 'amber' | 'indigo' | 'slate' }) {
  const tones = {
    green: 'bg-emerald-50 text-emerald-700',
    red: 'bg-red-50 text-red-700',
    amber: 'bg-amber-50 text-amber-700',
    indigo: 'bg-indigo-50 text-indigo-700',
    slate: 'bg-slate-100 text-slate-600',
  }
  return <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-semibold ${tones[tone]}`}>{children}</span>
}

function Heading({ page, description }: { page: string; description: string }) {
  return (
    <div className="mb-7">
      <div className="mb-2 flex items-center gap-2 text-xs text-slate-400">
        <span>Workspace</span>
        <ChevronRight className="size-3" />
        <span>{page}</span>
      </div>
      <h1 className="text-2xl font-semibold tracking-tight text-slate-950">{page}</h1>
      <p className="mt-1.5 text-sm text-slate-500">{description}</p>
    </div>
  )
}

function Metric({ label, value, hint, icon: Icon, tone }: { label: string; value: string; hint: string; icon: typeof Activity; tone: string }) {
  return (
    <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm">
      <div className={`flex size-9 items-center justify-center rounded-xl ${tone}`}>
        <Icon className="size-4" />
      </div>
      <div className="mt-5 text-2xl font-semibold tracking-tight text-slate-900">{value}</div>
      <div className="mt-1 text-xs font-medium text-slate-500">{label}</div>
      <div className="mt-4 text-[11px] text-slate-400">{hint}</div>
    </div>
  )
}

function ResponsibleUseNotice() {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
      <Info className="mt-0.5 size-4 shrink-0 text-slate-500" />
      <p>
        <strong>Experimental Academic Prototype:</strong> Verity AI C4 achieved 33% accuracy on the 100-claim held-out
        TEST benchmark. It does not issue authoritative welfare eligibility decisionsâ€”consult official government sources
        before making decisions.
      </p>
    </div>
  )
}

function Overview({
  apiHealth,
  dbHealth,
  runtimeProfile,
  runs,
  totalRuns,
  loading,
  error,
  onRefresh,
  onVerify,
  onHistory,
}: {
  apiHealth: HealthResponse | null
  dbHealth: DatabaseHealthResponse | null
  runtimeProfile: RuntimeProfileResponse | null
  runs: VerificationRunSummary[]
  totalRuns: number
  loading: boolean
  error: string | null
  onRefresh: () => void
  onVerify: () => void
  onHistory: () => void
}) {
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 text-xs text-slate-400">
            Workspace <ChevronRight className="mx-1 inline size-3" /> Overview
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-950">Evidence Intelligence</h1>
          <p className="mt-1.5 text-sm text-slate-500">
            Evidence-grounded welfare policy verification powered by local Ollama (qwen3:4b) and the C4 corpus.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={onRefresh}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
          >
            <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={onHistory}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
          >
            View history
          </button>
          <button
            onClick={onVerify}
            className="rounded-lg bg-[#172554] px-3.5 py-2 text-xs font-semibold text-white"
          >
            <Plus className="mr-1 inline size-3.5" />
            Verify new answer
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-800">
          Backend status check warning: {error}
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Metric
          label="API Server Status"
          value={apiHealth ? apiHealth.status.toUpperCase() : 'UNREACHABLE'}
          hint={
            runtimeProfile
              ? `Profile ${runtimeProfile.profile_id} Â· Ollama ${runtimeProfile.ollama_available ? 'ready' : 'unavailable'}`
              : apiHealth
                ? `v${apiHealth.version} Â· ${API_BASE_URL}`
                : API_BASE_URL
          }
          icon={Server}
          tone={apiHealth ? 'bg-emerald-50 text-emerald-600' : 'bg-red-50 text-red-600'}
        />
        <Metric
          label="Database Status"
          value={dbHealth ? dbHealth.status.toUpperCase() : 'UNKNOWN'}
          hint={dbHealth ? `PostgreSQL (${dbHealth.database})` : 'Database check unavailable'}
          icon={Database}
          tone={dbHealth?.status === 'healthy' ? 'bg-indigo-50 text-indigo-600' : 'bg-amber-50 text-amber-600'}
        />
        <Metric
          label="Persisted Verification Runs"
          value={String(totalRuns)}
          hint="Live count from GET /api/v1/verifications"
          icon={Activity}
          tone="bg-blue-50 text-blue-600"
        />
        <Metric
          label="C4 Knowledge Corpus"
          value="1,114 chunks"
          hint="19 registered sources Â· 14 indexed docs Â· 5 schemes"
          icon={FileSearch}
          tone="bg-slate-100 text-slate-700"
        />
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.3fr_1fr]">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Verity AI C4 Verification Pipeline</h3>
          <p className="mt-1 text-xs text-slate-500">
            Claim Verification uses Canonical <code>O0</code> (<code>qwen3:4b-instruct-2507-q4_K_M</code>, fingerprint <code>ecc66bcea2705ef7</code>, D0â€“D8 pipeline). AI Assistant supports selectable <strong>Gemini Cloud</strong> (<code>{runtimeProfile?.assistant_runtime?.gemini_model ?? 'gemini-2.5-flash'}</code>, experimental) or <strong>Qwen Local</strong> (offline); Gemini is not part of the evaluated O0 verification configuration.
          </p>
          <div className="mt-5 flex overflow-x-auto pb-2">
            {stages.map((stage, i) => (
              <div key={stage} className="flex min-w-[92px] flex-1 items-start">
                <div className="flex flex-col items-center text-center">
                  <div className="flex size-8 items-center justify-center rounded-full border border-indigo-200 bg-indigo-50 text-indigo-600">
                    <Check className="size-3.5" />
                  </div>
                  <span className="mt-2 text-[10px] font-medium leading-tight text-slate-500">{stage}</span>
                </div>
                {i < stages.length - 1 && <div className="mt-4 h-px min-w-4 flex-1 bg-indigo-200" />}
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Recent persisted verification runs</h3>
          <p className="mt-1 text-xs text-slate-500">Loaded directly from PostgreSQL via FastAPI.</p>
          <div className="mt-4 flex flex-col gap-2">
            {runs.length === 0 ? (
              <p className="rounded-lg bg-slate-50 p-3 text-xs text-slate-500">
                No persisted runs found yet. Submit a verification with persistence enabled.
              </p>
            ) : (
              runs.slice(0, 5).map(run => (
                <button
                  key={run.id}
                  onClick={onHistory}
                  className="flex items-center justify-between rounded-lg border border-slate-100 p-2.5 text-left hover:bg-slate-50"
                >
                  <div className="min-w-0 pr-3">
                    <p className="truncate text-xs font-medium text-slate-800">
                      {run.query_scheme || 'Unspecified scheme'} Â· {run.claims_count} claims
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-400">
                      {new Date(run.created_at).toLocaleString()}
                    </p>
                  </div>
                  <Badge tone={run.status === 'COMPLETED' ? 'green' : 'amber'}>{run.status}</Badge>
                </button>
              ))
            )}
          </div>
        </section>
      </div>

      <ResponsibleUseNotice />
    </div>
  )
}

function Assistant({ onVerify }: { onVerify: () => void }) {
  return (
    <div className="space-y-5">
      <Heading page="AI Assistant" description="Standalone answer generation is deferred in this local integration." />
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5">
        <div className="flex items-center justify-between border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Answer Generation Unavailable</h2>
            <p className="mt-1 text-xs text-slate-500">
              The FastAPI backend exposes verification (<code>POST /api/v1/verify</code>) rather than open-ended chat generation.
            </p>
          </div>
          <Badge tone="amber">Deferred Feature</Badge>
        </div>
        <div className="mt-4 flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4">
          <AlertTriangle className="size-4 shrink-0 text-amber-600" />
          <p className="text-xs leading-relaxed text-amber-800">
            No simulated AI responses are generated here. Paste any AI-generated answer or policy claim directly into{' '}
            <strong>Verify Answer</strong> to run genuine verification.
          </p>
        </div>
        <div className="mt-4">
          <button
            onClick={onVerify}
            className="rounded-lg bg-[#172554] px-3.5 py-2 text-xs font-semibold text-white"
          >
            Go to Verify Answer
          </button>
        </div>
      </div>
    </div>
  )
}

function VerificationHistoryView({
  runs,
  loading,
  error,
  onRefresh,
}: {
  runs: VerificationRunSummary[]
  loading: boolean
  error: string | null
  onRefresh: () => void
}) {
  const [query, setQuery] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<VerificationRunDetail | null>(null)
  const [claims, setClaims] = useState<ClaimHistoryItem[]>([])
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<string | null>(null)

  const openRun = async (id: string) => {
    setSelectedId(id)
    setDetailLoading(true)
    setDetailError(null)
    try {
      const [d, c] = await Promise.all([fetchVerificationDetail(id), fetchVerificationClaims(id)])
      setDetail(d)
      setClaims(c)
    } catch (err) {
      setDetailError(err instanceof Error ? err.message : 'Failed to load run details.')
    } finally {
      setDetailLoading(false)
    }
  }

  const filtered = runs.filter(r =>
    `${r.id} ${r.query_scheme || ''} ${r.source_answer_id || ''} ${r.status}`
      .toLowerCase()
      .includes(query.toLowerCase())
  )

  return (
    <div className="space-y-5">
      <Heading page="Verification History" description="Persisted verification runs retrieved from GET /api/v1/verifications." />
      <div className="flex flex-wrap gap-2">
        <div className="relative min-w-[240px] flex-1">
          <Search className="absolute left-3 top-2.5 size-4 text-slate-400" />
          <input
            aria-label="Search verification runs"
            value={query}
            onChange={e => setQuery(e.target.value)}
            className="w-full rounded-lg border border-slate-200 bg-white py-2.5 pl-9 pr-3 text-xs outline-none focus:ring-4 focus:ring-indigo-100"
            placeholder="Search by scheme, run ID, or statusâ€¦"
          />
        </div>
        <button
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
        >
          <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[1fr_1.15fr]">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-3">
          {filtered.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-500">
              {runs.length === 0 ? 'No persisted verification runs found in PostgreSQL.' : 'No matching verification runs.'}
            </div>
          ) : (
            filtered.map(run => (
              <button
                key={run.id}
                onClick={() => openRun(run.id)}
                className={`flex w-full items-center justify-between gap-3 border-b border-slate-100 p-3.5 text-left last:border-0 hover:bg-slate-50 ${selectedId === run.id ? 'bg-indigo-50/50' : ''
                  }`}
              >
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-slate-800">
                    {run.query_scheme || 'Auto-detected scheme'} Â· {run.claims_count} claims
                  </p>
                  <p className="mt-1 truncate text-[11px] text-slate-500">
                    {run.id} Â· {new Date(run.created_at).toLocaleString()}
                  </p>
                </div>
                <Badge tone={run.status === 'COMPLETED' ? 'green' : 'amber'}>{run.status}</Badge>
              </button>
            ))
          )}
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
          {!selectedId && <p className="text-xs text-slate-500">Select a verification run to inspect its input answer and claims.</p>}
          {detailLoading && <p className="text-xs text-slate-500">Loading run detailsâ€¦</p>}
          {detailError && <p className="text-xs text-red-700">{detailError}</p>}
          {detail && !detailLoading && (
            <div className="space-y-4">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">Run {detail.id}</h3>
                  <Badge tone={detail.status === 'COMPLETED' ? 'green' : 'amber'}>{detail.status}</Badge>
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  Scheme: {detail.query_scheme || 'Auto-detected'}
                  {detail.reference_date ? ` Â· Reference date: ${detail.reference_date}` : ''}
                  {detail.processing_time_ms != null ? ` Â· ${(detail.processing_time_ms / 1000).toFixed(1)}s` : ''}
                </p>
              </div>
              <div className="rounded-xl bg-slate-50 p-3">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Submitted Answer</p>
                <p className="mt-1 whitespace-pre-wrap text-xs leading-relaxed text-slate-700">{detail.input_answer}</p>
              </div>
              {detail.summary && (
                <div>
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Backend Summary</p>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">{detail.summary}</p>
                </div>
              )}
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Persisted Claims ({claims.length})
                </p>
                <div className="mt-2 space-y-2">
                  {claims.map(c => (
                    <div key={c.id} className="rounded-lg border border-slate-100 p-3 text-xs">
                      <p className="font-medium text-slate-800">{c.claim_text}</p>
                      <p className="mt-1 text-[11px] text-slate-500">
                        Status: {c.status}
                        {c.classification_category ? ` Â· Category: ${c.classification_category}` : ''}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

function EvidenceExplorerView({ runs }: { runs: VerificationRunSummary[] }) {
  const [selectedRunId, setSelectedRunId] = useState<string>('')
  const [evidenceItems, setEvidenceItems] = useState<EvidenceHistoryItem[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')

  const loadRunEvidence = useCallback(async (runId: string) => {
    setSelectedRunId(runId)
    if (!runId) {
      setEvidenceItems([])
      return
    }
    setLoading(true)
    setError(null)
    try {
      const claims = await fetchVerificationClaims(runId)
      const nested = await Promise.all(claims.map(c => fetchClaimEvidence(c.id)))
      setEvidenceItems(nested.flat())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load retrieved evidence.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!selectedRunId && runs.length > 0) {
      void loadRunEvidence(runs[0].id)
    }
  }, [runs, selectedRunId, loadRunEvidence])

  const filtered = evidenceItems.filter(item =>
    `${item.source_title || ''} ${item.passage_quote} ${item.scheme_name || ''}`
      .toLowerCase()
      .includes(query.toLowerCase())
  )

  return (
    <div className="space-y-5">
      <Heading
        page="Evidence Explorer"
        description="Inspect official evidence passages retrieved during persisted verification runs."
      />
      <div className="flex flex-wrap gap-2">
        <select
          aria-label="Select verification run"
          value={selectedRunId}
          onChange={e => void loadRunEvidence(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700"
        >
          <option value="">Select a persisted runâ€¦</option>
          {runs.map(r => (
            <option key={r.id} value={r.id}>
              {(r.query_scheme || 'Unspecified')} Â· {new Date(r.created_at).toLocaleString()} ({r.claims_count} claims)
            </option>
          ))}
        </select>
        <div className="relative min-w-[220px] flex-1">
          <Search className="absolute left-3 top-2.5 size-4 text-slate-400" />
          <input
            aria-label="Filter evidence"
            value={query}
            onChange={e => setQuery(e.target.value)}
            className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs outline-none focus:ring-4 focus:ring-indigo-100"
            placeholder="Filter retrieved passagesâ€¦"
          />
        </div>
      </div>

      {error && <div className="rounded-xl border border-red-200 bg-red-50 p-3 text-xs text-red-700">{error}</div>}
      {loading && <p className="text-xs text-slate-500">Loading evidence from backendâ€¦</p>}

      <section className="rounded-2xl border border-slate-200/80 bg-white p-4">
        {!loading && filtered.length === 0 ? (
          <p className="p-6 text-center text-xs text-slate-500">
            {runs.length === 0
              ? 'No persisted runs available yet. Run a verification first to inspect retrieved evidence.'
              : 'No evidence records found for the selected run/filter.'}
          </p>
        ) : (
          <div className="space-y-3">
            {filtered.map(item => (
              <div key={item.id} className="rounded-xl border border-slate-100 bg-slate-50 p-3.5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <p className="text-xs font-semibold text-slate-800">{item.source_title || item.source_id}</p>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${item.is_external
                          ? 'bg-indigo-100 text-indigo-800'
                          : 'bg-slate-200/80 text-slate-700'
                          }`}
                      >
                        {item.is_external ? 'Official Web Evidence' : 'Local C4 Evidence'}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-500">
                      Scheme: {item.scheme_name || 'N/A'} Â· Relationship: {item.relationship_type || 'N/A'}
                      {item.similarity_score != null ? ` Â· Retrieval similarity: ${item.similarity_score.toFixed(3)}` : ''}
                    </p>
                  </div>
                  {item.source_url && (
                    <a
                      href={item.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-700 underline"
                    >
                      Source <ExternalLink className="size-3" />
                    </a>
                  )}
                </div>
                <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">{item.passage_quote}</p>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}

function GovernmentSourcesView() {
  return (
    <div className="space-y-5">
      <Heading
        page="Government Sources"
        description="Read-only inventory of the frozen C4 corpus (19 registered sources, 14 indexed documents, 1,114 chunks)."
      />
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5">
        <p className="mb-4 text-xs text-slate-500">
          Registered sources represent official portal entries in <code>data/sources.csv</code>; indexed documents
          represent successfully ingested and embedded FAISS passages in <code>data/vector_store</code>.
        </p>
        <div className="divide-y divide-slate-100">
          {C4_SCHEME_CORPUS.map(row => (
            <div key={row.scheme} className="flex flex-wrap items-center justify-between gap-3 py-3.5">
              <div>
                <p className="text-sm font-semibold text-slate-800">{row.scheme}</p>
                <p className="mt-1 text-xs text-slate-500">
                  Registered sources: {row.registeredSources} Â· Indexed documents: {row.indexedDocs}
                </p>
              </div>
              <a
                href={row.portal}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-slate-50"
              >
                {row.portal} <ExternalLink className="size-3" />
              </a>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

function AnalyticsView({ totalRuns }: { totalRuns: number }) {
  return (
    <div className="space-y-5">
      <Heading
        page="Analytics"
        description="Independently audited Phase 10.7 DEV and held-out TEST benchmark results alongside live persisted run count."
      />
      <div className="grid gap-4 sm:grid-cols-3">
        <Metric label="DEV Benchmark Size" value="100 claims" hint="Canonical DEV split (Phase 10.5)" icon={BarChart3} tone="bg-indigo-50 text-indigo-600" />
        <Metric label="Held-Out TEST Size" value="100 claims" hint="B7 Verity AI C4 TEST accuracy: 33.0%" icon={Activity} tone="bg-amber-50 text-amber-600" />
        <Metric label="Live Persisted Runs" value={String(totalRuns)} hint="Operational count from PostgreSQL" icon={Database} tone="bg-emerald-50 text-emerald-600" />
      </div>

      <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
        <h2 className="text-sm font-semibold text-slate-900">Comparative Evaluation Summary (DEV vs. Held-Out TEST)</h2>
        <p className="mt-1 text-xs text-slate-500">
          Audited Phase 10.7 O0 metrics from <code>research/Verity_AI_Research_Evaluation/</code> (DEV 61.00%, held-out TEST 33.00%). Exploratory composite L6/L7 optimization achieved 58.00% DEV accuracy and was not promoted.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-4 font-semibold">System</th>
                <th className="py-2 pr-4 font-semibold">DEV Accuracy</th>
                <th className="py-2 pr-4 font-semibold">TEST Accuracy</th>
                <th className="py-2 font-semibold">TEST Macro F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {BENCHMARK_RESULTS.map(row => (
                <tr key={row.id} className={row.id === 'B7' ? 'bg-indigo-50/40 font-semibold text-slate-900' : 'text-slate-700'}>
                  <td className="py-2.5 pr-4">{row.id} â€” {row.name}</td>
                  <td className="py-2.5 pr-4">{row.devAcc}</td>
                  <td className="py-2.5 pr-4">{row.testAcc}</td>
                  <td className="py-2.5">{row.testMacroF1}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <ResponsibleUseNotice />
    </div>
  )
}

function SettingsView({
  timeoutSec,
  setTimeoutSec,
  persistRuns,
  setPersistRuns,
  runtimeProfile = null,
}: {
  timeoutSec: number
  setTimeoutSec: (v: number) => void
  persistRuns: boolean
  setPersistRuns: (v: boolean) => void
  runtimeProfile?: RuntimeProfileResponse | null
}) {
  const geminiModel = runtimeProfile?.assistant_runtime?.gemini_model ?? 'gemini-2.5-flash'
  const ollamaModel = runtimeProfile?.assistant_runtime?.ollama_model ?? 'qwen3:4b-instruct-2507-q4_K_M'
  const geminiConfigured = runtimeProfile?.assistant_runtime?.gemini_configured ?? false

  return (
    <div className="space-y-5">
      <Heading
        page="Settings"
        description="Client-side request preferences and read-only summary of the active local C4 verification and hybrid AI Assistant configurations."
      />
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
          <h2 className="text-sm font-semibold text-slate-900">Client Request Preferences</h2>
          <div className="mt-4 space-y-4">
            <label className="block text-xs font-semibold text-slate-700">
              Verification request timeout (seconds)
              <input
                type="number"
                min={60}
                max={3600}
                value={timeoutSec}
                onChange={e => setTimeoutSec(Math.max(60, Number(e.target.value) || 1200))}
                className="mt-2 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100"
              />
            </label>
            <label className="flex items-center gap-3 text-xs font-semibold text-slate-700">
              <input
                type="checkbox"
                checked={persistRuns}
                onChange={e => setPersistRuns(e.target.checked)}
                className="size-4 accent-indigo-600"
              />
              Persist verification runs to PostgreSQL (<code>persist: true</code>)
            </label>
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5">
          <h2 className="text-sm font-semibold text-slate-900">Claim Verification: Canonical O0 (Read-Only)</h2>
          <ul className="mt-4 space-y-2 text-xs text-slate-600">
            <li><strong>Active Profile:</strong> Canonical <code>O0</code> (fingerprint <code>ecc66bcea2705ef7</code>, experimental flags disabled)</li>
            <li><strong>LLM Provider:</strong> Ollama (<code>qwen3:4b-instruct-2507-q4_K_M</code>, digest <code>0edcdef34593</code>)</li>
            <li><strong>Pipeline &amp; Retrieval:</strong> D0â€“D8 verification, Dense FAISS top-3, <code>compact_schema=true</code></li>
            <li><strong>Embedding &amp; Corpus:</strong> <code>intfloat/multilingual-e5-small</code> (384-dim) Â· Frozen C4 (1,114 chunks, {CANONICAL_SCHEMES.length} schemes)</li>
            <li><strong>Hardware &amp; Concurrency:</strong> CPU-only single-worker sequential execution (15.68 GB RAM) Â· 480s per-call timeout</li>
          </ul>
        </section>

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 lg:col-span-2">
          <h2 className="text-sm font-semibold text-slate-900">AI Assistant Hybrid Providers (Read-Only)</h2>
          <div className="mt-4 grid gap-4 sm:grid-cols-2 text-xs text-slate-600">
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 space-y-1.5">
              <p className="font-semibold text-slate-900">Gemini Cloud (Experimental)</p>
              <p><strong>Configured Model:</strong> <code>{geminiModel}</code></p>
              <p><strong>Requirements:</strong> Internet connection &amp; backend <code>GEMINI_API_KEY</code> ({geminiConfigured ? 'configured' : 'not detected'})</p>
              <p><strong>Note:</strong> Structured JSON output; not part of the evaluated O0 verification configuration.</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 space-y-1.5">
              <p className="font-semibold text-slate-900">Qwen Local (Backend Default)</p>
              <p><strong>Configured Model:</strong> <code>{ollamaModel}</code></p>
              <p><strong>Requirements:</strong> Local Ollama server (offline capable, CPU-only runtime)</p>
              <p><strong>Note:</strong> Shares single-worker concurrency coordinator with Verify Answer.</p>
            </div>
          </div>
        </section>
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 lg:col-span-2">
          <h2 className="text-sm font-semibold text-slate-900">External Government Search â€” Tavily (Read-Only, Experimental)</h2>
          <div className="mt-4 grid gap-3 sm:grid-cols-3 text-xs text-slate-600">
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
              <p className="font-semibold text-slate-900">Availability &amp; Gates</p>
              <p className="mt-1"><strong>Credentials:</strong> {runtimeProfile?.tavily_configured ? 'Configured' : 'Unavailable'}</p>
              <p><strong>Global Enabled:</strong> {runtimeProfile?.external_search_enabled ? 'Yes' : 'No (default off)'}</p>
              <p><strong>Assistant / Verify:</strong> {runtimeProfile?.external_search_assistant_enabled ? 'On' : 'Off'} / {runtimeProfile?.external_search_verification_enabled ? 'On' : 'Off'}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
              <p className="font-semibold text-slate-900">Consent &amp; Budgets</p>
              <p className="mt-1"><strong>Consent Required:</strong> {runtimeProfile?.external_search_consent_required === false ? 'No' : 'Yes (per request)'}</p>
              <p><strong>Max Results:</strong> {runtimeProfile?.external_search_max_results ?? 5}</p>
              <p><strong>Max Documents:</strong> {runtimeProfile?.external_search_max_documents ?? 2}</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
              <p className="font-semibold text-slate-900">Modes &amp; Profiles</p>
              <p className="mt-1"><strong>Local Default:</strong> <code>LOCAL_C4</code> (<code>O0</code>)</p>
              <p><strong>External Mode:</strong> <code>EXTERNAL_OFFICIAL</code> (<code>EXT-OFFICIAL-V1</code>)</p>
              <p><strong>Corpus Isolation:</strong> External docs are never indexed into C4.</p>
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}

export default function Page() {
  const [page, setPage] = useState('Overview')
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)

  const [apiHealth, setApiHealth] = useState<HealthResponse | null>(null)
  const [dbHealth, setDbHealth] = useState<DatabaseHealthResponse | null>(null)
  const [runtimeProfile, setRuntimeProfile] = useState<RuntimeProfileResponse | null>(null)
  const [runs, setRuns] = useState<VerificationRunSummary[]>([])
  const [totalRuns, setTotalRuns] = useState(0)
  const [loading, setLoading] = useState(false)
  const [backendError, setBackendError] = useState<string | null>(null)

  const [timeoutSec, setTimeoutSec] = useState(Math.round(DEFAULT_VERIFY_TIMEOUT_MS / 1000))
  const [persistRuns, setPersistRuns] = useState(true)
  const [assistantTurns, setAssistantTurns] = useState<AssistantTurn[]>([])
  const [handoffDraft, setHandoffDraft] = useState<(VerificationHandoffPayload & { eventKey: number }) | null>(null)

  const refreshBackend = useCallback(async () => {
    setLoading(true)
    setBackendError(null)
    try {
      const [h, db, list, rt] = await Promise.all([
        fetchHealth(),
        fetchDatabaseHealth(),
        fetchVerifications(50, 0),
        fetchRuntimeProfile().catch(() => null),
      ])
      setApiHealth(h)
      setDbHealth(db)
      setRuntimeProfile(rt)
      setRuns(list.items)
      setTotalRuns(list.total)
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : 'Unable to reach FastAPI backend.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refreshBackend()
  }, [refreshBackend])

  const content =
    page === 'Overview' ? (
      <Overview
        apiHealth={apiHealth}
        dbHealth={dbHealth}
        runtimeProfile={runtimeProfile}
        runs={runs}
        totalRuns={totalRuns}
        loading={loading}
        error={backendError}
        onRefresh={() => void refreshBackend()}
        onVerify={() => setPage('Verify Answer')}
        onHistory={() => setPage('Verification History')}
      />
    ) : page === 'Verify Answer' ? (
      <LiveVerification
        onBack={() => setPage('Overview')}
        timeoutMs={timeoutSec * 1000}
        persistRuns={persistRuns}
        handoffDraft={handoffDraft}
        runtimeProfile={runtimeProfile}
        onCompleted={() => void refreshBackend()}
      />
    ) : page === 'AI Assistant' ? (
      <AiAssistant
        onBack={() => setPage('Overview')}
        runtimeProfile={runtimeProfile}
        timeoutMs={timeoutSec * 1000}
        turns={assistantTurns}
        onTurnsChange={setAssistantTurns}
        onVerifyHandoff={payload => {
          setHandoffDraft({ ...payload, eventKey: Date.now() })
          setPage('Verify Answer')
        }}
        onClearHandoff={() => setHandoffDraft(null)}
      />
    ) : page === 'Verification History' ? (
      <VerificationHistoryView
        runs={runs}
        loading={loading}
        error={backendError}
        onRefresh={() => void refreshBackend()}
      />
    ) : page === 'Evidence Explorer' ? (
      <EvidenceExplorerView runs={runs} />
    ) : page === 'Government Sources' ? (
      <GovernmentSourcesView />
    ) : page === 'Analytics' ? (
      <AnalyticsView totalRuns={totalRuns} />
    ) : (
      <SettingsView
        timeoutSec={timeoutSec}
        setTimeoutSec={setTimeoutSec}
        persistRuns={persistRuns}
        setPersistRuns={setPersistRuns}
        runtimeProfile={runtimeProfile}
      />
    )

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      <aside
        className={`fixed inset-y-0 left-0 z-20 hidden border-r border-slate-200 bg-white transition-all lg:block ${collapsed ? 'w-[72px]' : 'w-[244px]'
          }`}
      >
        <div className="flex h-full flex-col p-4">
          <div className="flex items-center justify-between px-2 py-2">
            {!collapsed && <Logo />}
            <button
              aria-label="Toggle sidebar"
              onClick={() => setCollapsed(!collapsed)}
              className="flex size-8 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-100"
            >
              <Menu className="size-4" />
            </button>
          </div>
          <nav className="mt-8 flex flex-1 flex-col gap-1">
            {navItems.map(([name, Icon]) => (
              <button
                key={name}
                onClick={() => setPage(name)}
                title={collapsed ? name : undefined}
                aria-current={page === name ? 'page' : undefined}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-left text-xs font-medium transition-colors ${page === name ? 'bg-indigo-50 text-indigo-700' : 'text-slate-500 hover:bg-slate-50 hover:text-slate-800'
                  } ${collapsed ? 'justify-center' : ''}`}
              >
                <Icon className="size-4 shrink-0" />
                {!collapsed && name}
              </button>
            ))}
          </nav>
          <div
            className={`mb-3 flex items-center gap-2 rounded-lg px-3 py-2 text-[10px] font-semibold ${apiHealth ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'
              } ${collapsed ? 'justify-center px-0' : ''}`}
          >
            <span className={`size-1.5 rounded-full ${apiHealth ? 'bg-emerald-500' : 'bg-amber-500'}`} />
            {!collapsed && (apiHealth ? 'FastAPI connected' : 'Backend offline')}
          </div>
          <div className={`flex items-center gap-3 px-2 ${collapsed ? 'justify-center' : ''}`}>
            <div className="flex size-8 items-center justify-center rounded-full bg-indigo-100 text-xs font-semibold text-indigo-700">
              VA
            </div>
            {!collapsed && (
              <div>
                <p className="text-xs font-semibold text-slate-800">Verity AI Demo</p>
                <p className="text-[10px] text-slate-400">Local C4 workspace</p>
              </div>
            )}
          </div>
        </div>
      </aside>

      <div className="lg:hidden">
        <div className="flex items-center justify-between border-b border-slate-200 bg-white p-4">
          <Logo />
          <button aria-label="Open navigation" onClick={() => setMobileOpen(!mobileOpen)} className="rounded-lg p-2 text-slate-500">
            <Menu className="size-5" />
          </button>
        </div>
        {mobileOpen && (
          <nav className="flex flex-col gap-1 border-b border-slate-200 bg-white p-3">
            {navItems.map(([name, Icon]) => (
              <button
                key={name}
                onClick={() => {
                  setPage(name)
                  setMobileOpen(false)
                }}
                className="flex items-center gap-3 rounded-lg px-3 py-2.5 text-left text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                <Icon className="size-4" />
                {name}
              </button>
            ))}
          </nav>
        )}
      </div>

      <main className={`min-h-screen p-5 sm:p-8 lg:p-10 ${collapsed ? 'lg:ml-[72px]' : 'lg:ml-[244px]'}`}>
        <div className="mx-auto max-w-[1400px]">{content}</div>
      </main>
    </div>
  )
}
