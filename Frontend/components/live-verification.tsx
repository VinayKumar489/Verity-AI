'use client'

import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, Clock, ExternalLink, Info, ShieldAlert, XCircle } from 'lucide-react'
import {
  CANONICAL_SCHEMES,
  DEFAULT_VERIFY_TIMEOUT_MS,
  cancelVerifyJob,
  fetchVerifyJobResult,
  fetchVerifyJobStatus,
  formatVerdictLabel,
  isValidIsoDate,
  normalizeVerdictCategory,
  submitVerifyJob,
  type DisplayVerdictCategory,
  type RuntimeProfileResponse,
  type VerificationHandoffPayload,
  type VerifyJobRecord,
  type VerifyResponse,
} from '@/lib/api'
import {
  GovernmentSchemeSelector,
  isSchemeSelectionValid,
  type SchemeSelectionState,
} from '@/components/government-scheme-selector'

const ACTIVE_JOB_STORAGE_KEY = 'verity.verify.active_job'

export function verdictTone(category: DisplayVerdictCategory): string {
  switch (category) {
    case 'SUPPORTED':
      return 'border-emerald-200 bg-emerald-50 text-emerald-700'
    case 'CONTRADICTED':
      return 'border-red-200 bg-red-50 text-red-700'
    case 'PARTIALLY_SUPPORTED':
      return 'border-amber-200 bg-amber-50 text-amber-700'
    case 'CONFLICTING_EVIDENCE':
      return 'border-orange-200 bg-orange-50 text-orange-700'
    case 'TEMPORALLY_UNDETERMINED':
      return 'border-sky-200 bg-sky-50 text-sky-700'
    case 'INSUFFICIENT_EVIDENCE':
      return 'border-slate-200 bg-slate-100 text-slate-700'
    default:
      return 'border-purple-200 bg-purple-50 text-purple-700'
  }
}

function VerdictBadge({ raw }: { raw?: string | null }) {
  const category = normalizeVerdictCategory(raw)
  const label = formatVerdictLabel(category, raw)
  const Icon =
    category === 'SUPPORTED'
      ? CheckCircle2
      : category === 'CONTRADICTED'
        ? XCircle
        : category === 'TEMPORALLY_UNDETERMINED'
          ? Clock
          : AlertTriangle
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${verdictTone(category)}`}>
      <Icon className="size-3" />
      {label}
    </span>
  )
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60)
  const secs = seconds % 60
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

export function LiveReport({ report, onReset }: { report: VerifyResponse; onReset: () => void }) {
  const overallCat = normalizeVerdictCategory(report.overall_decision?.category)
  const breakdown = report.overall_decision?.claims_breakdown || {}

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold text-slate-900">Verification report</h2>
            {report.overall_decision ? (
              <VerdictBadge raw={report.overall_decision.category} />
            ) : (
              <span className="rounded-full bg-amber-100 px-2.5 py-1 text-[11px] font-semibold text-amber-800">
                Decision Unavailable
              </span>
            )}
            <span className="rounded-full bg-indigo-50 px-2.5 py-1 text-[11px] font-semibold text-indigo-700">
              {report.status}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Request ID: {report.request_id}
            {report.verification_id ? ` · Saved Run ID: ${report.verification_id}` : ''}
            {report.custom_scheme_name || report.query_scheme
              ? ` · Scheme: ${report.custom_scheme_name || report.query_scheme}`
              : ' · Scheme: Auto-detected'}
            {report.reference_date ? ` · Reference date: ${report.reference_date}` : ''}
            {` · ${(report.processing_time_ms / 1000).toFixed(1)}s`}
            {report.retrieval_mode === 'EXTERNAL_OFFICIAL'
              ? ` · Profile: ${report.runtime_profile || 'EXT-OFFICIAL-V1'}`
              : report.retrieval_mode === 'LOCAL_C4'
                ? ` · Profile: ${report.runtime_profile || 'O0 (Canonical Compact C4)'}`
                : ' · Profile: Unavailable'}
          </p>
        </div>
        <button
          onClick={onReset}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
        >
          New verification
        </button>
      </div>

      {!report.overall_decision && (
        <div role="alert" className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">
          <ShieldAlert className="mt-0.5 size-4 shrink-0 text-rose-600" />
          <div>
            <p className="font-semibold">Evidence was retrieved, but the verification decision could not be completed.</p>
            <p className="mt-1">Status: {report.status}. Inspect individual claim diagnostics and retrieved evidence below.</p>
          </div>
        </div>
      )}

      {report.persistence_status === 'FAILED' && (
        <div role="alert" className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-800">
          <ShieldAlert className="mt-0.5 size-4 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">Verification succeeded, but database persistence failed.</p>
            <p className="mt-1">{report.persistence_error || 'The run was not saved to verification history.'}</p>
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-slate-200/80 bg-white p-5">
        <div className="grid gap-4 sm:grid-cols-4">
          <div>
            <p className="text-xs text-slate-500">Claims analyzed</p>
            <p className="mt-1 text-2xl font-semibold text-slate-900">{report.claim_count}</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Overall verdict</p>
            <p className="mt-1 text-sm font-semibold text-slate-900">
              {report.overall_decision
                ? formatVerdictLabel(overallCat, report.overall_decision.category)
                : 'Decision unavailable (technical failure)'}
            </p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Persistence</p>
            <p className="mt-1 text-sm font-semibold text-slate-900">{report.persistence_status}</p>
          </div>
          <div>
            <p className="text-xs text-slate-500">Retrieval / Profile</p>
            <p className="mt-1 text-sm font-semibold text-slate-900">
              {report.retrieval_mode === 'EXTERNAL_OFFICIAL'
                ? `EXTERNAL_OFFICIAL · ${report.runtime_profile || 'EXT-OFFICIAL-V1'}`
                : report.retrieval_mode === 'LOCAL_C4'
                  ? `LOCAL_C4 · ${report.runtime_profile || 'O0'}`
                  : report.external_search_attempted
                    ? 'External Search Attempted'
                    : 'Unknown / Unavailable'}
            </p>
          </div>
        </div>

        {Object.keys(breakdown).length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-100 pt-4">
            {Object.entries(breakdown).map(([cat, count]) => (
              <span key={cat} className="rounded-lg bg-slate-50 px-2.5 py-1 text-xs text-slate-700">
                {formatVerdictLabel(normalizeVerdictCategory(cat), cat)}: <strong>{count}</strong>
              </span>
            ))}
          </div>
        )}

        <p className="mt-4 text-xs leading-relaxed text-slate-600">{report.summary}</p>

        {report.limitations.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
            <p className="font-semibold">System limitations noted:</p>
            <ul className="mt-1 list-disc space-y-1 pl-4">
              {report.limitations.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <div>
        <h3 className="text-sm font-semibold text-slate-900">Claim-level findings</h3>
        <p className="mt-1 text-xs text-slate-500">
          Retrieval similarity scores measure semantic proximity, not calibrated factual correctness.
        </p>
        <div className="mt-3 flex flex-col gap-3">
          {report.claims.map(claim => {
            const decision = claim.final_decision
            const temporalByEvidence = new Map(claim.temporal_results.map(t => [t.evidence_id, t]))
            const reliabilityByIdx = claim.source_reliability

            return (
              <div key={claim.claim_id} className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium text-slate-800">{claim.claim_text}</p>
                    {decision?.explanation && (
                      <p className="mt-2 text-xs leading-relaxed text-slate-600">{decision.explanation}</p>
                    )}
                    {claim.error_message && (
                      <p className="mt-2 text-xs text-red-700">Stage error: {claim.error_message}</p>
                    )}
                  </div>
                  <VerdictBadge raw={decision?.category} />
                </div>

                {decision && decision.temporal_considerations.length > 0 && (
                  <p className="mt-2 text-xs text-sky-700">
                    Temporal: {decision.temporal_considerations.join(' ')}
                  </p>
                )}
                {decision && decision.unresolved_conflicts.length > 0 && (
                  <p className="mt-2 text-xs text-orange-700">
                    Conflicts: {decision.unresolved_conflicts.join(' ')}
                  </p>
                )}

                <div className="mt-4 flex flex-col gap-2">
                  {claim.ranked_evidence.length === 0 ? (
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs text-slate-500">
                      No official evidence passages were returned for this claim.
                    </div>
                  ) : (
                    claim.ranked_evidence.map((item, idx) => {
                      const temporal = temporalByEvidence.get(item.evidence_id)
                      const reliability = reliabilityByIdx[idx]
                      return (
                        <div key={item.evidence_id} className="rounded-lg border border-slate-100 bg-slate-50 p-3">
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <div>
                              <p className="text-xs font-semibold text-slate-800">
                                {item.doc_title || item.chunk_id}
                              </p>
                              <p className="mt-1 text-[11px] text-slate-500">
                                Relationship: {item.relationship}
                                {item.authority_tier != null ? ` · Tier ${item.authority_tier}` : ''}
                                {item.effective_date ? ` · Effective: ${item.effective_date}` : ''}
                                {item.published_date ? ` · Published: ${item.published_date}` : ''}
                                {` · Retrieval similarity: ${item.similarity_score.toFixed(3)}`}
                              </p>
                            </div>
                            {item.source_url && (
                              <a
                                href={item.source_url}
                                target="_blank"
                                rel="noreferrer"
                                className="inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-700 underline"
                              >
                                Official source <ExternalLink className="size-3" />
                              </a>
                            )}
                          </div>
                          <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
                            {item.evidence_text}
                          </p>
                          {(temporal || reliability) && (
                            <p className="mt-2 text-[11px] text-slate-500">
                              {temporal ? `Temporal status: ${temporal.temporal_status}` : ''}
                              {temporal && reliability ? ' · ' : ''}
                              {reliability ? `Source reliability: ${reliability.reliability_label}` : ''}
                            </p>
                          )}
                        </div>
                      )
                    })
                  )}
                </div>
              </div>
            )
          })}
        </div>
      </div>

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
        <Info className="mt-0.5 size-4 shrink-0 text-slate-500" />
        <p>
          <strong>Responsible-use notice:</strong> Verity AI is an experimental academic policy verification framework
          (held-out TEST accuracy: 33% on C4). Outputs are not authoritative eligibility decisions—consult official
          government portals before acting.
        </p>
      </div>
    </div>
  )
}

export function LiveVerification({
  onBack,
  timeoutMs = DEFAULT_VERIFY_TIMEOUT_MS,
  persistRuns = true,
  handoffDraft = null,
  runtimeProfile = null,
  onCompleted,
}: {
  onBack: () => void
  timeoutMs?: number
  persistRuns?: boolean
  handoffDraft?: (VerificationHandoffPayload & { eventKey: number }) | null
  runtimeProfile?: RuntimeProfileResponse | null
  onCompleted?: (response: VerifyResponse) => void
}) {
  const [answer, setAnswer] = useState('')
  const [schemeSelection, setSchemeSelection] = useState<SchemeSelectionState>({
    selectedScheme: '',
    customSchemeName: '',
    governmentLevel: 'CENTRAL',
    state: '',
    retrievalMode: 'LOCAL_C4',
    externalSearchConsent: false,
  })
  const scheme = schemeSelection.selectedScheme
  const isExternalMode = schemeSelection.retrievalMode === 'EXTERNAL_OFFICIAL'
  const schemeValidation = isSchemeSelectionValid(schemeSelection, runtimeProfile, 'verification')
  const [referenceDate, setReferenceDate] = useState('')
  const [localNote, setLocalNote] = useState('')
  const [sourceQuestion, setSourceQuestion] = useState<string | null>(null)
  const [report, setReport] = useState<VerifyResponse | null>(null)
  const [activeJob, setActiveJob] = useState<VerifyJobRecord | null>(null)
  const [processing, setProcessing] = useState(false)
  const [elapsedSec, setElapsedSec] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [stoppedWaiting, setStoppedWaiting] = useState(false)
  const appliedEventKeyRef = useRef<number | null>(null)

  const clearSavedJob = () => {
    try {
      window.localStorage.removeItem(ACTIVE_JOB_STORAGE_KEY)
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    if (!handoffDraft || handoffDraft.eventKey === appliedEventKeyRef.current) return
    appliedEventKeyRef.current = handoffDraft.eventKey
    setAnswer(handoffDraft.answer)
    if (handoffDraft.retrieval_mode === 'EXTERNAL_OFFICIAL') {
      setSchemeSelection({
        selectedScheme: 'OTHER',
        customSchemeName: handoffDraft.custom_scheme_name || handoffDraft.scheme || '',
        governmentLevel: handoffDraft.government_level || 'CENTRAL',
        state: handoffDraft.state || '',
        retrievalMode: 'EXTERNAL_OFFICIAL',
        externalSearchConsent: false, // Never silently transfer consent
      })
    } else {
      setSchemeSelection({
        selectedScheme: handoffDraft.scheme || '',
        customSchemeName: '',
        governmentLevel: 'CENTRAL',
        state: '',
        retrievalMode: 'LOCAL_C4',
        externalSearchConsent: false,
      })
    }
    setReferenceDate(handoffDraft.reference_date || '')
    setSourceQuestion(handoffDraft.question)
    setLocalNote(handoffDraft.request_id ? `asst-${handoffDraft.request_id}`.slice(0, 100) : '')
    setReport(null)
    setError(null)
    setStoppedWaiting(false)
  }, [handoffDraft])

  // Recover ongoing or completed job on mount / page navigation
  useEffect(() => {
    let savedJobId: string | null = null
    try {
      savedJobId = window.localStorage.getItem(ACTIVE_JOB_STORAGE_KEY)
    } catch {
      savedJobId = null
    }
    if (!savedJobId) return

    let cancelled = false
    const recover = async () => {
      try {
        const job = await fetchVerifyJobStatus(savedJobId!)
        if (cancelled) return
        setActiveJob(job)
        if (job.status === 'QUEUED' || job.status === 'RUNNING') {
          setProcessing(true)
          setElapsedSec(Math.round(job.elapsed_s || 0))
        } else if (job.status === 'COMPLETED') {
          const res = await fetchVerifyJobResult(job.job_id)
          if (cancelled) return
          clearSavedJob()
          setProcessing(false)
          setReport(res)
          onCompleted?.(res)
        } else {
          clearSavedJob()
          setProcessing(false)
          setError(job.error || `Previous verification job ended with status ${job.status}.`)
        }
      } catch {
        clearSavedJob()
      }
    }
    void recover()
    return () => {
      cancelled = true
    }
  }, [onCompleted])

  useEffect(() => {
    if (!processing || !activeJob) return
    const id = window.setInterval(() => setElapsedSec(s => s + 1), 1000)
    const pollId = window.setInterval(async () => {
      try {
        const job = await fetchVerifyJobStatus(activeJob.job_id)
        setActiveJob(job)
        if (job.status === 'COMPLETED') {
          const res = await fetchVerifyJobResult(job.job_id)
          clearSavedJob()
          setProcessing(false)
          setReport(res)
          onCompleted?.(res)
        } else if (job.status === 'FAILED' || job.status === 'INTERRUPTED' || job.status === 'CANCELLED') {
          clearSavedJob()
          setProcessing(false)
          setError(job.error || `Verification job ${job.status.toLowerCase()}.`)
        }
      } catch {
        // Keep polling on transient network blip
      }
    }, 2500)
    return () => {
      window.clearInterval(id)
      window.clearInterval(pollId)
    }
  }, [processing, activeJob, onCompleted])

  const trimmedAnswer = answer.trim()
  const trimmedDate = referenceDate.trim()
  const dateInvalid = trimmedDate.length > 0 && !isValidIsoDate(trimmedDate)
  const answerTooShort = trimmedAnswer.length > 0 && trimmedAnswer.length < 5
  const canSubmit = !processing && trimmedAnswer.length >= 5 && !dateInvalid && schemeValidation.valid

  const analyze = async () => {
    if (!canSubmit) return
    setProcessing(true)
    setError(null)
    setStoppedWaiting(false)
    setElapsedSec(0)
    const clientReqId = `ui-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    try {
      const job = await submitVerifyJob(
        isExternalMode
          ? {
              answer: trimmedAnswer,
              scheme: 'OTHER',
              custom_scheme_name: schemeSelection.customSchemeName.trim(),
              government_level: schemeSelection.governmentLevel,
              state: schemeSelection.governmentLevel === 'STATE' ? schemeSelection.state : null,
              retrieval_mode: 'EXTERNAL_OFFICIAL',
              enable_external_search: true,
              external_search_consent: schemeSelection.externalSearchConsent,
              reference_date: trimmedDate || null,
              source_answer_id: localNote.trim() ? localNote.trim().slice(0, 100) : null,
              persist: persistRuns,
              client_request_id: clientReqId,
            }
          : {
              answer: trimmedAnswer,
              scheme: scheme || null,
              reference_date: trimmedDate || null,
              source_answer_id: localNote.trim() ? localNote.trim().slice(0, 100) : null,
              enable_external_search: false,
              persist: persistRuns,
              client_request_id: clientReqId,
            }
      )
      if (isExternalMode) {
        setSchemeSelection(prev => ({ ...prev, externalSearchConsent: false }))
      }
      setActiveJob(job)
      try {
        window.localStorage.setItem(ACTIVE_JOB_STORAGE_KEY, job.job_id)
      } catch {
        // ignore
      }
    } catch (err) {
      setProcessing(false)
      setError(err instanceof Error ? err.message : 'The verification request failed.')
    }
  }

  const handleStopWaiting = async () => {
    if (activeJob) {
      try {
        const res = await cancelVerifyJob(activeJob.job_id)
        if (res.cancel_status === 'CANCELLED') {
          clearSavedJob()
          setProcessing(false)
          setActiveJob(null)
          setError('Queued verification job was cancelled before execution started.')
          return
        }
      } catch {
        // ignore
      }
    }
    setProcessing(false)
    setStoppedWaiting(true)
  }

  if (report) return <LiveReport report={report} onReset={() => { setReport(null); setSourceQuestion(null) }} />

  return (
    <div className="space-y-5">
      {sourceQuestion && (
        <div className="flex items-start gap-2.5 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5 text-xs text-indigo-900">
          <Info className="mt-0.5 size-4 shrink-0 text-indigo-600" />
          <div>
            <p className="font-semibold">Prefilled from AI Assistant (Not Yet Verified)</p>
            <p className="mt-0.5 text-indigo-800">
              Original question: &ldquo;{sourceQuestion}&rdquo;. Review or edit the answer below, then click <strong>Verify answer</strong> to run C1–C4 and D0–D8 verification.
            </p>
          </div>
        </div>
      )}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 text-xs text-slate-400">
            <button onClick={onBack} className="hover:text-slate-600">Workspace</button>
            <span>›</span>
            <span>Verify Answer</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-950">Verify a policy claim or answer</h1>
          <p className="mt-1.5 text-sm text-slate-500">
            Submit text as a durable background job (<code>POST /api/v1/verify/jobs</code>) using local Ollama (qwen3:4b).
          </p>
        </div>
        <span
          className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
            isExternalMode ? 'bg-indigo-50 text-indigo-700' : 'bg-emerald-50 text-emerald-700'
          }`}
        >
          {isExternalMode ? 'EXTERNAL_OFFICIAL · EXT-OFFICIAL-V1' : 'LOCAL_C4 · Canonical O0'}
        </span>
      </div>

      <div className="rounded-2xl border border-slate-200/80 bg-white p-5">
        <div className="border-b border-slate-100 pb-4">
          <h2 className="text-sm font-semibold text-slate-900">Verification input</h2>
          <p className="mt-1 text-xs text-slate-500">
            {isExternalMode
              ? 'External official government web discovery (Tavily) is selected for this request. Explicit consent is required.'
              : 'Evidence is retrieved from the frozen 1,114-chunk C4 FAISS index (external search disabled).'}
          </p>
        </div>

        <div className="mt-5 grid gap-4">
          <GovernmentSchemeSelector
            value={schemeSelection}
            onChange={setSchemeSelection}
            runtimeProfile={runtimeProfile}
            target="verification"
            disabled={processing}
            allowEmptyCanonical
          />

          <label className="text-xs font-semibold text-slate-700">
            Reference date (optional, YYYY-MM-DD)
            <input
              value={referenceDate}
              onChange={e => setReferenceDate(e.target.value)}
              placeholder="e.g. 2024-01-01"
              className="mt-2 w-full rounded-lg border border-slate-200 px-3 py-2.5 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100"
            />
            {dateInvalid && (
              <span className="mt-1 block text-[11px] font-normal text-red-600">
                Enter a valid ISO date (YYYY-MM-DD).
              </span>
            )}
          </label>
        </div>

        <div className="mt-4 grid gap-4">
          <label className="text-xs font-semibold text-slate-700">
            Answer or claim to verify (required, min 5 chars)
            <textarea
              value={answer}
              onChange={e => {
                setAnswer(e.target.value)
                if (schemeSelection.externalSearchConsent) {
                  setSchemeSelection(prev => ({ ...prev, externalSearchConsent: false }))
                }
              }}
              className="mt-2 min-h-36 w-full rounded-lg border border-slate-200 p-3 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100"
              placeholder="Enter a welfare policy claim or AI-generated answer to verify..."
            />
            {answerTooShort && (
              <span className="mt-1 block text-[11px] font-normal text-red-600">
                Answer must contain at least 5 non-whitespace characters.
              </span>
            )}
          </label>

          <label className="text-xs font-semibold text-slate-700">
            Source answer ID / local label (optional)
            <input
              value={localNote}
              onChange={e => setLocalNote(e.target.value)}
              placeholder="Optional identifier (e.g. demo-pmk-01)"
              className="mt-2 w-full rounded-lg border border-slate-200 px-3 py-2.5 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100"
            />
          </label>
        </div>

        {processing && activeJob && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-indigo-200 bg-indigo-50 p-3 text-xs text-indigo-800">
            <div>
              <p className="font-semibold">
                Background verification ({activeJob.status})… Stage: {activeJob.stage || 'Queued'}
                {activeJob.total_claims != null
                  ? ` · Claims: ${activeJob.completed_claims ?? 0}/${activeJob.total_claims}`
                  : ''}
                {` · Elapsed: ${formatElapsed(elapsedSec)}`}
              </p>
              <p className="mt-0.5 text-[11px] text-indigo-700">
                Job ID: <code>{activeJob.job_id}</code> · Single-worker CPU-only Ollama inference may take several minutes for multi-claim answers. Navigation or page refresh will automatically recover this job.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void handleStopWaiting()}
              className="rounded-lg border border-indigo-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-indigo-800 hover:bg-indigo-100"
            >
              Stop waiting in browser
            </button>
          </div>
        )}

        {stoppedWaiting && activeJob && !processing && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <div>
              <p className="font-semibold">Stopped waiting in browser — backend job <code>{activeJob.job_id}</code> may still be running.</p>
              <p className="mt-0.5 text-[11px]">Click Resume Polling to check status or recover the completed report without re-submitting.</p>
            </div>
            <button
              type="button"
              onClick={() => { setStoppedWaiting(false); setProcessing(true) }}
              className="rounded-lg border border-amber-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-amber-900 hover:bg-amber-100"
            >
              Resume Polling
            </button>
          </div>
        )}

        {error && (
          <div role="alert" className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-700">
            <strong>Request Error (not a policy verdict):</strong> {error}
          </div>
        )}

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <p className="text-[11px] text-slate-400">
            Client timeout: {Math.round(timeoutMs / 1000)}s · Persist run: {persistRuns ? 'Enabled' : 'Disabled'}
          </p>
          <button
            onClick={analyze}
            disabled={!canSubmit}
            className="rounded-lg bg-[#172554] px-4 py-2.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            {processing ? `Verifying (${formatElapsed(elapsedSec)})…` : 'Verify answer'}
          </button>
        </div>
      </div>

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
        <Info className="mt-0.5 size-4 shrink-0 text-slate-500" />
        <p>
          <strong>Experimental Academic Prototype:</strong> Verity AI C4 achieved 33% accuracy on the 100-claim held-out
          TEST set. Verify all outputs against official government portals before making decisions.
        </p>
      </div>
    </div>
  )
}
