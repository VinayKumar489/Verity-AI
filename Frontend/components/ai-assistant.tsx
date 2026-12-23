'use client'

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react'
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Cloud,
  Copy,
  Cpu,
  ExternalLink,
  FileCheck2,
  Info,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  Sparkles,
} from 'lucide-react'
import {
  CANONICAL_SCHEMES,
  DEFAULT_VERIFY_TIMEOUT_MS,
  fetchAssistantProgress,
  generateAssistantAnswer,
  isValidIsoDate,
  type AssistantCitation,
  type AssistantGenerateResponse,
  type AssistantProgressResponse,
  type AssistantProvider,
  type CanonicalScheme,
  type RuntimeProfileResponse,
  type StructuredAnswerPayload,
  type VerificationHandoffPayload,
} from '@/lib/api'
import {
  DEFAULT_SCHEME_SELECTION,
  GovernmentSchemeSelector,
  isSchemeSelectionValid,
  type SchemeSelectionState,
} from '@/components/government-scheme-selector'

const PROVIDER_STORAGE_KEY = 'verity.assistant.provider'

const SUGGESTED_QUESTIONS: Record<CanonicalScheme, string[]> = {
  'PM-KISAN': [
    'What is the annual financial assistance provided under PM-KISAN and how is it disbursed?',
    'Who is eligible to receive benefits under the PM-KISAN scheme?',
    'Is e-KYC mandatory for PM-KISAN beneficiaries?',
  ],
  'Ayushman Bharat PM-JAY': [
    'What health coverage amount per family per year is provided under Ayushman Bharat PM-JAY?',
    'Which hospitalisation expenses are covered under PM-JAY?',
    'Is there any cap on family size or age under PM-JAY?',
  ],
  'PM Awas Yojana Urban': [
    'What are the key verticals of Pradhan Mantri Awas Yojana (Urban)?',
    'Who is eligible under the EWS and LIG categories of PMAY-U?',
    'What is the central assistance provided under the Beneficiary-Led Construction component?',
  ],
  'PM Ujjwala Yojana': [
    'Who is eligible for a deposit-free LPG connection under PM Ujjwala Yojana?',
    'What financial assistance is provided for a new LPG connection under PMUY?',
    'What documents are required to apply under PM Ujjwala Yojana?',
  ],
  'National Scholarship Portal - CSSS': [
    'What are the eligibility criteria for the Central Sector Scheme of Scholarship (CSSS)?',
    'What is the annual scholarship rate for undergraduate and postgraduate students under CSSS?',
    'How many fresh scholarships are awarded annually under CSSS?',
  ],
}

export type AssistantTurn = {
  id: string
  question: string
  scheme: string
  referenceDateInput: string
  provider: AssistantProvider
  retrievalMode?: 'LOCAL_C4' | 'EXTERNAL_OFFICIAL'
  response: AssistantGenerateResponse | null
  error: string | null
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

export function isSafeHttpUrl(url?: string | null): url is string {
  if (!url) return false
  try {
    const u = new URL(url)
    return u.protocol === 'https:' || u.protocol === 'http:'
  } catch {
    return false
  }
}

export function toPlainVerificationText(text: string): string {
  return text
    .split(/\r?\n/)
    .map(line =>
      line
        .replace(/^#{1,6}\s+/, '')
        .replace(/\*\*(.*?)\*\*/g, '$1')
        .replace(/^[-*]\s+/, '')
        .replace(/\[\d+(?:,\s*\d+)*\]/g, '')
        .trim()
    )
    .filter(Boolean)
    .join(' ')
}

const _QUALIFIER_STOPWORDS = new Set([
  'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'as', 'from', 'and', 'or', 'that', 'this', 'under', 'scheme',
])

function _extractFactSignature(sentence: string): {
  norm: string
  numbersAndDates: string[]
  negations: string[]
  contentTokens: Set<string>
} {
  const norm = sentence.toLowerCase().replace(/[^\w\s./-]/g, ' ').replace(/\s+/g, ' ').trim()
  const numbersAndDates = (norm.match(/\d+(?:[.,/-]\d+)*/g) ?? []).sort()
  const negations = (norm.match(/\b(not|no|never|except|exclude|excluded|exclusions|withheld|ineligible|only|unless)\b/g) ?? []).sort()
  const contentTokens = new Set(
    norm.split(' ').filter(t => t.length > 2 && !_QUALIFIER_STOPWORDS.has(t))
  )
  return { norm, numbersAndDates, negations, contentTokens }
}

export function deduplicateHandoffStatements(statements: string[]): {
  kept: string[]
  removed: string[]
} {
  const kept: string[] = []
  const removed: string[] = []
  const keptSigs: ReturnType<typeof _extractFactSignature>[] = []

  for (const raw of statements) {
    const clean = raw.replace(/\[\d+(?:,\s*\d+)*\]/g, '').replace(/\s+/g, ' ').trim()
    if (!clean) continue
    const sig = _extractFactSignature(clean)

    const isDup = keptSigs.some(prev => {
      if (prev.norm === sig.norm) return true
      // Conservative semantic equivalence: only merge if numbers/dates AND negation/qualifier tokens match identically
      // and all content tokens of the shorter statement are already present in the longer kept statement.
      if (JSON.stringify(prev.numbersAndDates) !== JSON.stringify(sig.numbersAndDates)) return false
      if (JSON.stringify(prev.negations) !== JSON.stringify(sig.negations)) return false
      if (sig.contentTokens.size === 0) return false
      let overlap = 0
      sig.contentTokens.forEach(tok => {
        if (prev.contentTokens.has(tok)) overlap += 1
      })
      return overlap === sig.contentTokens.size
    })

    if (isDup) {
      removed.push(clean)
    } else {
      kept.push(clean)
      keptSigs.push(sig)
    }
  }
  return { kept, removed }
}

export function structuredToPlainVerificationText(resp: AssistantGenerateResponse): string {
  const sa = resp.structured_answer
  if (!sa) {
    return toPlainVerificationText(resp.generated_answer)
  }
  const candidates: string[] = []
  if (sa.direct_answer?.trim()) {
    candidates.push(sa.direct_answer.trim())
  }
  for (const sec of sa.sections ?? []) {
    for (const p of sec.paragraphs ?? []) {
      if (p.trim()) candidates.push(p.trim())
    }
    for (const b of sec.bullets ?? []) {
      if (b.text?.trim()) candidates.push(b.text.trim())
    }
  }
  for (const kf of sa.key_facts ?? []) {
    if (kf.label?.trim() && kf.value?.trim()) {
      candidates.push(`${kf.label.trim()}: ${kf.value.trim()}.`)
    }
  }
  const { kept } = deduplicateHandoffStatements(candidates)
  const joined = kept.join(' ').replace(/\s+/g, ' ').trim()
  return joined || toPlainVerificationText(resp.generated_answer)
}

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g)
  return parts.map((part, idx) =>
    part.startsWith('**') && part.endsWith('**') && part.length > 4 ? (
      <strong key={idx} className="font-semibold text-slate-900">
        {part.slice(2, -2)}
      </strong>
    ) : (
      <span key={idx}>{part}</span>
    )
  )
}

function CitationInlineBadges({ indices }: { indices: number[] }) {
  if (!indices || indices.length === 0) return null
  const unique = Array.from(new Set(indices))
  return (
    <span className="ml-1.5 inline-flex flex-wrap gap-1 align-middle">
      {unique.map(i => (
        <span
          key={i}
          className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700"
        >
          [{i}]
        </span>
      ))}
    </span>
  )
}

function StructuredJsonView({ structured }: { structured: StructuredAnswerPayload }) {
  const nonEmptySections = (structured.sections ?? []).filter(
    s => s.heading?.trim() && ((s.paragraphs?.length ?? 0) > 0 || (s.bullets?.length ?? 0) > 0)
  )

  return (
    <div className="space-y-3.5 text-sm leading-relaxed text-slate-800">
      <p className="font-medium text-slate-900">{structured.direct_answer}</p>

      {structured.key_facts && structured.key_facts.length > 0 && (
        <div className="grid gap-2 sm:grid-cols-2">
          {structured.key_facts.map((kf, idx) => (
            <div key={idx} className="rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2 text-xs">
              <span className="block text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                {kf.label}
              </span>
              <span className="mt-0.5 block font-semibold text-slate-900">
                {kf.value}
                <CitationInlineBadges indices={kf.cited_indices} />
              </span>
            </div>
          ))}
        </div>
      )}

      {nonEmptySections.map((sec, idx) => (
        <div key={idx} className="space-y-1.5 pt-1">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
            {sec.heading}
            <CitationInlineBadges indices={sec.cited_indices} />
          </h3>
          {(sec.paragraphs ?? []).map((p, pIdx) =>
            p.trim() ? (
              <p key={pIdx} className="text-sm text-slate-800">
                {p}
              </p>
            ) : null
          )}
          {sec.bullets && sec.bullets.length > 0 && (
            <ul className="list-disc space-y-1 pl-5">
              {sec.bullets.map((b, bIdx) => (
                <li key={bIdx}>
                  {b.text}
                  <CitationInlineBadges indices={b.cited_indices} />
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
    </div>
  )
}

function MarkdownFallbackView({ text }: { text: string }) {
  const lines = text.split(/\r?\n/)
  const blocks: Array<{ kind: 'heading' | 'ul' | 'ol' | 'p'; items: string[] }> = []

  for (const raw of lines) {
    const line = raw.trim()
    if (!line) continue
    if (/^#{1,6}\s+/.test(line)) {
      blocks.push({ kind: 'heading', items: [line.replace(/^#{1,6}\s+/, '')] })
    } else if (/^[-*]\s+/.test(line)) {
      const item = line.replace(/^[-*]\s+/, '')
      if (blocks.length && blocks[blocks.length - 1].kind === 'ul') blocks[blocks.length - 1].items.push(item)
      else blocks.push({ kind: 'ul', items: [item] })
    } else if (/^\d+\.\s+/.test(line)) {
      const item = line.replace(/^\d+\.\s+/, '')
      if (blocks.length && blocks[blocks.length - 1].kind === 'ol') blocks[blocks.length - 1].items.push(item)
      else blocks.push({ kind: 'ol', items: [item] })
    } else {
      blocks.push({ kind: 'p', items: [line] })
    }
  }

  return (
    <div className="space-y-2 text-sm leading-relaxed text-slate-800">
      {blocks.map((b, i) => {
        if (b.kind === 'heading') {
          return (
            <h3 key={i} className="pt-1 text-xs font-semibold uppercase tracking-wide text-slate-700">
              {renderInlineBold(b.items[0])}
            </h3>
          )
        }
        if (b.kind === 'ul') {
          return (
            <ul key={i} className="list-disc space-y-1 pl-5">
              {b.items.map((it, j) => (
                <li key={j}>{renderInlineBold(it)}</li>
              ))}
            </ul>
          )
        }
        if (b.kind === 'ol') {
          return (
            <ol key={i} className="list-decimal space-y-1 pl-5">
              {b.items.map((it, j) => (
                <li key={j}>{renderInlineBold(it)}</li>
              ))}
            </ol>
          )
        }
        return <p key={i}>{renderInlineBold(b.items[0])}</p>
      })}
    </div>
  )
}

function CitationCard({ citation }: { citation: AssistantCitation }) {
  const [expanded, setExpanded] = useState(false)
  const safeUrl = isSafeHttpUrl(citation.source_url) ? citation.source_url : null

  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs">
      <button
        type="button"
        onClick={() => setExpanded(v => !v)}
        className="flex w-full items-start justify-between gap-2 text-left"
      >
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <p className="font-semibold text-slate-900">
              [{citation.index}] {citation.title}
            </p>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                citation.is_external
                  ? 'bg-indigo-100 text-indigo-800'
                  : 'bg-slate-200/80 text-slate-700'
              }`}
            >
              {citation.is_external ? 'Official Web Evidence' : 'Local C4 Evidence'}
            </span>
            {citation.is_external && citation.retrieval_provider === 'tavily' && (
              <span className="rounded-full bg-blue-50 px-2 py-0.5 text-[10px] font-semibold text-blue-700">
                Retrieved via Tavily
              </span>
            )}
            {citation.temporal_status === 'TEMPORAL_UNDETERMINED' && (
              <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                Temporally Undetermined
              </span>
            )}
          </div>
          <p className="mt-0.5 text-[11px] text-slate-500">
            {citation.domain ? `${citation.domain} · ` : `Source ID: ${citation.source_id} · `}
            {citation.authority_tier != null ? `Tier ${citation.authority_tier} · ` : ''}
            {`${citation.temporal_status} · Sim ${citation.similarity_score.toFixed(3)}`}
          </p>
        </div>
        {expanded ? (
          <ChevronDown className="mt-0.5 size-4 shrink-0 text-slate-400" />
        ) : (
          <ChevronRight className="mt-0.5 size-4 shrink-0 text-slate-400" />
        )}
      </button>

      {expanded && (
        <div className="mt-2.5 space-y-2 border-t border-slate-200/80 pt-2.5 text-slate-700">
          <p className="whitespace-pre-wrap leading-relaxed">{citation.excerpt}</p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-500">
            <span>Published: {citation.published_date || 'Not specified'}</span>
            <span>Effective: {citation.effective_date || 'Not specified'}</span>
            {citation.retrieval_timestamp && (
              <span>Retrieved: {citation.retrieval_timestamp.slice(0, 10)}</span>
            )}
            <span>Version: {citation.version_label || 'Not specified'}</span>
            {safeUrl ? (
              <a
                href={safeUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 font-semibold text-indigo-700 hover:underline"
              >
                Official Source <ExternalLink className="size-3" />
              </a>
            ) : (
              <span>Official URL: Not available</span>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

export function AiAssistant({
  onBack,
  runtimeProfile = null,
  timeoutMs = DEFAULT_VERIFY_TIMEOUT_MS,
  turns: controlledTurns,
  onTurnsChange,
  onVerifyHandoff,
  onClearHandoff,
}: {
  onBack: () => void
  runtimeProfile?: RuntimeProfileResponse | null
  timeoutMs?: number
  turns?: AssistantTurn[]
  onTurnsChange?: Dispatch<SetStateAction<AssistantTurn[]>>
  onVerifyHandoff?: (payload: VerificationHandoffPayload) => void
  onClearHandoff?: () => void
}) {
  const defaultProvider: AssistantProvider = runtimeProfile?.assistant_runtime?.default_provider ?? 'ollama'
  const [provider, setProvider] = useState<AssistantProvider>(defaultProvider)
  const [schemeSelection, setSchemeSelection] = useState<SchemeSelectionState>(DEFAULT_SCHEME_SELECTION)
  const scheme = schemeSelection.selectedScheme === 'OTHER'
    ? schemeSelection.customSchemeName.trim() || 'Other Government Scheme'
    : schemeSelection.selectedScheme
  const isExternalMode = schemeSelection.retrievalMode === 'EXTERNAL_OFFICIAL'
  const schemeValidation = isSchemeSelectionValid(schemeSelection, runtimeProfile, 'assistant')
  const [referenceDate, setReferenceDate] = useState('')
  const [question, setQuestion] = useState('')
  const [localTurns, setLocalTurns] = useState<AssistantTurn[]>([])
  const turns = controlledTurns ?? localTurns
  const setTurns = onTurnsChange ?? setLocalTurns
  const [generating, setGenerating] = useState(false)
  const [elapsedSec, setElapsedSec] = useState(0)
  const [progressInfo, setProgressInfo] = useState<AssistantProgressResponse | null>(null)
  const [copiedId, setCopiedId] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const reqIdRef = useRef<string | null>(null)
  const mountedRef = useRef(true)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  // Restore non-sensitive provider preference from localStorage
  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(PROVIDER_STORAGE_KEY)
      if (saved === 'gemini' || saved === 'ollama') {
        setProvider(saved)
      }
    } catch {
      // Ignore storage access errors
    }
  }, [])

  const selectProvider = (next: AssistantProvider) => {
    if (generating) return
    setProvider(next)
    try {
      window.localStorage.setItem(PROVIDER_STORAGE_KEY, next)
    } catch {
      // Ignore storage access errors
    }
  }

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      abortRef.current?.abort()
    }
  }, [])

  useEffect(() => {
    if (turns.length > 0) {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [turns.length, generating])

  useEffect(() => {
    if (!generating) return
    setElapsedSec(0)
    const timer = window.setInterval(() => setElapsedSec(s => s + 1), 1000)
    const poller = window.setInterval(async () => {
      const rid = reqIdRef.current
      if (!rid) return
      try {
        const p = await fetchAssistantProgress(rid)
        if (mountedRef.current) setProgressInfo(p)
      } catch {
        // Ignore transient poll errors
      }
    }, 2000)
    return () => {
      window.clearInterval(timer)
      window.clearInterval(poller)
    }
  }, [generating])

  const geminiModel = runtimeProfile?.assistant_runtime?.gemini_model ?? 'gemini-2.5-flash'
  const ollamaModel =
    runtimeProfile?.assistant_runtime?.ollama_model ?? runtimeProfile?.model ?? 'qwen3:4b-instruct-2507-q4_K_M'
  const geminiConfigured = runtimeProfile?.assistant_runtime?.gemini_configured ?? true
  const ollamaReady = runtimeProfile?.ollama_available ?? false

  const trimmedQuestion = question.trim()
  const trimmedDate = referenceDate.trim()
  const dateInvalid = trimmedDate.length > 0 && !isValidIsoDate(trimmedDate)
  const questionTooShort = trimmedQuestion.length > 0 && trimmedQuestion.length < 5
  const canSubmit =
    !generating &&
    trimmedQuestion.length >= 5 &&
    trimmedQuestion.length <= 2000 &&
    !dateInvalid &&
    schemeValidation.valid

  const suggestedList = isExternalMode && schemeSelection.customSchemeName.trim().length >= 2
    ? [
        `Who is eligible for ${schemeSelection.customSchemeName.trim()}?`,
        `What benefits does ${schemeSelection.customSchemeName.trim()} provide?`,
        `What documents are required for ${schemeSelection.customSchemeName.trim()}?`,
      ]
    : (SUGGESTED_QUESTIONS[scheme as CanonicalScheme] ?? SUGGESTED_QUESTIONS['PM-KISAN'])

  const submitQuestion = async (
    overrideQ?: string,
    overrideProvider?: AssistantProvider,
    overrideScheme?: string,
    overrideRefDate?: string
  ) => {
    const qText = (overrideQ ?? question).trim()
    const useProvider = overrideProvider ?? provider
    const useRefDate = (overrideRefDate ?? trimmedDate).trim()
    const useSchemeLabel = overrideScheme ?? scheme
    if (generating || qText.length < 5 || qText.length > 2000 || (useRefDate.length > 0 && !isValidIsoDate(useRefDate))) {
      return
    }
    if (!overrideScheme && !schemeValidation.valid) {
      return
    }

    const turnId = `turn-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
    const clientReqId = `asst-ui-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
    reqIdRef.current = clientReqId
    setProgressInfo(null)
    setGenerating(true)
    if (!overrideQ) setQuestion('')

    const controller = new AbortController()
    abortRef.current = controller

    try {
      const resp = await generateAssistantAnswer(
        isExternalMode && !overrideScheme
          ? {
              question: qText,
              scheme: 'OTHER',
              custom_scheme_name: schemeSelection.customSchemeName.trim(),
              government_level: schemeSelection.governmentLevel,
              state: schemeSelection.governmentLevel === 'STATE' ? schemeSelection.state : null,
              retrieval_mode: 'EXTERNAL_OFFICIAL',
              enable_external_search: true,
              external_search_consent: schemeSelection.externalSearchConsent,
              reference_date: useRefDate || null,
              provider: useProvider,
              model: useProvider === 'gemini' ? geminiModel : ollamaModel,
              client_request_id: clientReqId,
            }
          : {
              question: qText,
              scheme: useSchemeLabel,
              reference_date: useRefDate || null,
              provider: useProvider,
              model: useProvider === 'gemini' ? geminiModel : ollamaModel,
              client_request_id: clientReqId,
            },
        { timeoutMs, signal: controller.signal }
      )
      if (mountedRef.current) {
        setTurns(prev => [
          ...prev,
          {
            id: turnId,
            question: qText,
            scheme: useSchemeLabel,
            referenceDateInput: useRefDate,
            provider: useProvider,
            retrievalMode: isExternalMode ? 'EXTERNAL_OFFICIAL' : 'LOCAL_C4',
            response: resp,
            error: null,
          },
        ])
        // Always reset explicit external search consent after each operation
        if (isExternalMode) {
          setSchemeSelection(prev => ({ ...prev, externalSearchConsent: false }))
        }
      }
    } catch (err) {
      if (mountedRef.current) {
        setTurns(prev => [
          ...prev,
          {
            id: turnId,
            question: qText,
            scheme: useSchemeLabel,
            referenceDateInput: useRefDate,
            provider: useProvider,
            retrievalMode: isExternalMode ? 'EXTERNAL_OFFICIAL' : 'LOCAL_C4',
            response: null,
            error: err instanceof Error ? err.message : 'Assistant generation failed.',
          },
        ])
      }
    } finally {
      abortRef.current = null
      reqIdRef.current = null
      if (mountedRef.current) setGenerating(false)
    }
  }

  const handleCopy = async (turnId: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      setCopiedId(turnId)
      window.setTimeout(() => setCopiedId(curr => (curr === turnId ? null : curr)), 2000)
    } catch {
      // Clipboard unavailable
    }
  }

  const handleNewChat = () => {
    if (generating) return
    setTurns([])
    setQuestion('')
    setProgressInfo(null)
    onClearHandoff?.()
  }

  const activeModelBadge =
    provider === 'gemini'
      ? `Gemini Cloud · ${geminiModel} · Experimental`
      : `Qwen Local · ${ollamaModel} · Ollama ${ollamaReady ? 'ready' : 'unavailable'}`

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-xs text-slate-400">
            <button type="button" onClick={onBack} className="hover:text-slate-600">
              Workspace
            </button>
            <span>›</span>
            <span>AI Assistant</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-950">Evidence-Grounded AI Assistant</h1>
          <p className="mt-1.5 text-sm text-slate-500">
            Ask questions grounded in the 1,114-chunk C4 official policy corpus. Each question is processed independently without multi-turn memory.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700">
            <Sparkles className="size-3" />
            {activeModelBadge}
          </span>
          <button
            type="button"
            onClick={handleNewChat}
            disabled={generating || turns.length === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RotateCcw className="size-3.5" />
            New Chat
          </button>
        </div>
      </div>

      {/* Provider Selector */}
      <div className="grid gap-3 sm:grid-cols-2">
        <button
          type="button"
          disabled={generating}
          onClick={() => selectProvider('gemini')}
          className={`rounded-2xl border p-4 text-left transition ${
            provider === 'gemini'
              ? 'border-indigo-500 bg-indigo-50/40 ring-2 ring-indigo-100'
              : 'border-slate-200/80 bg-white hover:border-slate-300'
          } disabled:cursor-not-allowed disabled:opacity-60`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 text-xs font-semibold text-slate-900">
              <Cloud className="size-4 text-indigo-600" />
              Gemini Cloud
            </span>
            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
              Experimental · Internet Required
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-600">
            Model: <code>{geminiModel}</code> {!geminiConfigured ? '· Key not configured on server' : '· Structured JSON output'}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Cloud notice: Public policy passages and sanitized questions are sent to Google Gemini. Do not enter Aadhaar, bank, or personal data.
          </p>
        </button>

        <button
          type="button"
          disabled={generating}
          onClick={() => selectProvider('ollama')}
          className={`rounded-2xl border p-4 text-left transition ${
            provider === 'ollama'
              ? 'border-indigo-500 bg-indigo-50/40 ring-2 ring-indigo-100'
              : 'border-slate-200/80 bg-white hover:border-slate-300'
          } disabled:cursor-not-allowed disabled:opacity-60`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-2 text-xs font-semibold text-slate-900">
              <Cpu className="size-4 text-slate-700" />
              Qwen Local (Ollama)
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
              Offline Capable · {ollamaReady ? 'Ready' : 'Unavailable'}
            </span>
          </div>
          <p className="mt-1.5 text-xs text-slate-600">
            Model: <code>{ollamaModel}</code> · Default backend provider
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Runs locally on CPU-only hardware (15.68 GB RAM); generation is slower than cloud inference.
          </p>
        </button>
      </div>

      {/* Scheme & Reference Date Bar */}
      <div className="grid gap-4 rounded-2xl border border-slate-200/80 bg-white p-4">
        <GovernmentSchemeSelector
          value={schemeSelection}
          onChange={setSchemeSelection}
          runtimeProfile={runtimeProfile}
          target="assistant"
          disabled={generating}
        />

        <label className="text-xs font-semibold text-slate-700">
          Reference date (optional, YYYY-MM-DD)
          <input
            value={referenceDate}
            disabled={generating}
            onChange={e => setReferenceDate(e.target.value)}
            placeholder="Defaults to today if omitted"
            className="mt-2 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
          />
          {dateInvalid && (
            <span className="mt-1 block text-[11px] font-normal text-red-600">
              Enter a valid ISO date (YYYY-MM-DD).
            </span>
          )}
        </label>
      </div>

      {/* Conversation Area */}
      <div className="space-y-4 rounded-2xl border border-slate-200/80 bg-white p-5">
        {turns.length === 0 ? (
          <div className="space-y-4 py-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Suggested questions for {scheme}</h2>
              <p className="mt-1 text-xs text-slate-500">
                Select a question below or enter your own. Answers cite retrieved passages and remain marked <strong>Not Yet Verified</strong>.
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              {suggestedList.map(sq => (
                <button
                  key={sq}
                  type="button"
                  disabled={generating}
                  onClick={() => void submitQuestion(sq)}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-left text-xs font-medium leading-relaxed text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/40 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {sq}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-5">
            {turns.map(t => (
              <div key={t.id} className="space-y-3 border-b border-slate-100 pb-5 last:border-b-0 last:pb-0">
                {/* User Message */}
                <div className="flex justify-end">
                  <div className="max-w-2xl rounded-2xl bg-[#172554] px-4 py-3 text-sm text-white">
                    <p className="whitespace-pre-wrap">{t.question}</p>
                    <p className="mt-1.5 text-[11px] text-indigo-200">
                      {t.scheme}
                      {t.referenceDateInput ? ` · Ref date: ${t.referenceDateInput}` : ' · Ref date: Current'}
                      {` · Requested: ${t.provider === 'gemini' ? 'Gemini Cloud' : 'Qwen Local'}`}
                    </p>
                  </div>
                </div>

                {/* Assistant Error vs Response */}
                {t.error ? (
                  <div role="alert" className="space-y-2.5 rounded-xl border border-red-200 bg-red-50 p-4 text-xs text-red-800">
                    <div className="flex items-start gap-2.5">
                      <ShieldAlert className="mt-0.5 size-4 shrink-0 text-red-600" />
                      <div>
                        <p className="font-semibold">Generation Error (not an evidence verdict)</p>
                        <p className="mt-1">{t.error}</p>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-2 pl-6">
                      <button
                        type="button"
                        disabled={generating}
                        onClick={() => void submitQuestion(t.question, t.provider, t.scheme, t.referenceDateInput)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-red-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-red-800 hover:bg-red-100 disabled:opacity-50"
                      >
                        <RefreshCw className="size-3" />
                        Retry ({t.provider === 'gemini' ? 'Gemini Cloud' : 'Qwen Local'})
                      </button>
                      <button
                        type="button"
                        disabled={generating}
                        onClick={() => {
                          const alt: AssistantProvider = t.provider === 'gemini' ? 'ollama' : 'gemini'
                          selectProvider(alt)
                          void submitQuestion(t.question, alt, t.scheme, t.referenceDateInput)
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                      >
                        Switch to {t.provider === 'gemini' ? 'Qwen Local' : 'Gemini Cloud'} &amp; Retry
                      </button>
                    </div>
                  </div>
                ) : t.response ? (
                  <div className="space-y-3 rounded-2xl border border-slate-200 bg-white p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                          Not Yet Verified
                        </span>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                            t.response.generation_status === 'INSUFFICIENT_EVIDENCE'
                              ? 'bg-slate-100 text-slate-700'
                              : 'bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {t.response.generation_status}
                        </span>
                        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-700">
                          {(t.response.provider || t.provider) === 'gemini' ? 'Gemini Cloud' : 'Qwen Local'}
                        </span>
                      </div>
                      <span className="text-[11px] text-slate-400">
                        {t.response.model_identifier} · {t.response.elapsed_seconds.toFixed(1)}s
                      </span>
                    </div>

                    {t.response.structured_answer ? (
                      <StructuredJsonView structured={t.response.structured_answer} />
                    ) : (
                      <MarkdownFallbackView text={t.response.generated_answer} />
                    )}

                    {t.response.warnings.length > 0 && (
                      <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-800">
                        <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-600" />
                        <ul className="list-disc space-y-0.5 pl-4">
                          {t.response.warnings.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {t.response.citations.length > 0 && (
                      <div className="space-y-2 pt-1">
                        <p className="text-xs font-semibold text-slate-700">
                          Official Evidence Citations ({t.response.citations.length}) — citations indicate retrieved sources, not factual proof
                        </p>
                        {t.response.citations.map(c => (
                          <CitationCard key={`${t.id}-${c.index}-${c.chunk_id}`} citation={c} />
                        ))}
                      </div>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
                      <button
                        type="button"
                        onClick={() => void handleCopy(t.id, t.response!.generated_answer)}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        {copiedId === t.id ? <Check className="size-3.5 text-emerald-600" /> : <Copy className="size-3.5" />}
                        {copiedId === t.id ? 'Copied' : 'Copy Answer'}
                      </button>

                      <button
                        type="button"
                        disabled={generating || !onVerifyHandoff || t.response.generation_status !== 'COMPLETED'}
                        onClick={() => {
                          if (!onVerifyHandoff || !t.response) return
                          const extMode = t.response.retrieval_mode === 'EXTERNAL_OFFICIAL'
                          onVerifyHandoff({
                            request_id: t.response.request_id,
                            question: t.response.question,
                            answer: structuredToPlainVerificationText(t.response),
                            scheme: extMode ? 'OTHER' : t.response.scheme,
                            reference_date: t.response.reference_date,
                            retrieval_mode: extMode ? 'EXTERNAL_OFFICIAL' : 'LOCAL_C4',
                            custom_scheme_name: extMode ? t.response.scheme : null,
                            government_level: extMode
                              ? (t.response.government_level as 'CENTRAL' | 'STATE' | null) ?? 'CENTRAL'
                              : null,
                            state: extMode ? (t.response.state ?? null) : null,
                          })
                        }}
                        title={onVerifyHandoff ? 'Send answer to Verify Answer' : 'Verification handoff unavailable'}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#172554] px-3 py-1.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        <FileCheck2 className="size-3.5" />
                        Verify Answer
                      </button>
                    </div>
                  </div>
                ) : null}
              </div>
            ))}
          </div>
        )}

        {generating && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-200 bg-indigo-50 p-3.5 text-xs text-indigo-800">
            <div>
              <p className="font-semibold">
                Generating answer via {provider === 'gemini' ? `Gemini Cloud (${geminiModel})` : `Qwen Local (${ollamaModel})`}… Stage:{' '}
                {progressInfo?.stage || 'Request accepted'} · Elapsed: {formatElapsed(elapsedSec)}
              </p>
              <p className="mt-0.5 text-[11px] text-indigo-700">
                Single-worker inference coordinator is shared with Verify Answer. Cancelling here stops the browser wait only.
              </p>
            </div>
            <button
              type="button"
              onClick={() => abortRef.current?.abort()}
              className="rounded-lg border border-indigo-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-indigo-800 hover:bg-indigo-100"
            >
              Cancel wait
            </button>
          </div>
        )}

        {/* Input Form */}
        <div className="border-t border-slate-100 pt-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="flex-1">
              <textarea
                value={question}
                disabled={generating}
                onChange={e => setQuestion(e.target.value)}
                onKeyDown={e => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault()
                    if (canSubmit) void submitQuestion()
                  }
                }}
                rows={2}
                placeholder={`Ask a question about ${scheme} using ${provider === 'gemini' ? 'Gemini Cloud' : 'Qwen Local'} (Enter to send, Shift+Enter for newline)...`}
                className="w-full rounded-xl border border-slate-200 p-3 text-sm outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
              />
              {questionTooShort && (
                <p className="mt-1 text-[11px] text-red-600">Question must contain at least 5 characters.</p>
              )}
            </div>
            <button
              type="button"
              onClick={() => void submitQuestion()}
              disabled={!canSubmit}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#172554] px-4 py-3 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Send className="size-3.5" />
              {generating ? `Generating (${formatElapsed(elapsedSec)})…` : 'Generate Answer'}
            </button>
          </div>
        </div>
        <div ref={bottomRef} />
      </div>

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
        <Info className="mt-0.5 size-4 shrink-0 text-slate-500" />
        <p>
          <strong>Responsible Use:</strong> Assistant responses are generated from retrieved C4 passages and remain{' '}
          <strong>Not Yet Verified</strong> until explicitly submitted to <strong>Verify Answer</strong> (which runs canonical O0 Qwen3-4B verification).
        </p>
      </div>
    </div>
  )
}
