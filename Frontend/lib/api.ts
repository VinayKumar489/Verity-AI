export const CANONICAL_SCHEMES = [
  'PM-KISAN',
  'Ayushman Bharat PM-JAY',
  'PM Awas Yojana Urban',
  'PM Ujjwala Yojana',
  'National Scholarship Portal - CSSS',
] as const

export type CanonicalScheme = (typeof CANONICAL_SCHEMES)[number]

export type RetrievalMode = 'LOCAL_C4' | 'EXTERNAL_OFFICIAL'
export type GovernmentLevel = 'CENTRAL' | 'STATE'

export const INDIAN_STATES_AND_UTS = [
  'Andaman and Nicobar Islands',
  'Andhra Pradesh',
  'Arunachal Pradesh',
  'Assam',
  'Bihar',
  'Chandigarh',
  'Chhattisgarh',
  'Dadra and Nagar Haveli and Daman and Diu',
  'Delhi',
  'Goa',
  'Gujarat',
  'Haryana',
  'Himachal Pradesh',
  'Jammu and Kashmir',
  'Jharkhand',
  'Karnataka',
  'Kerala',
  'Ladakh',
  'Lakshadweep',
  'Madhya Pradesh',
  'Maharashtra',
  'Manipur',
  'Meghalaya',
  'Mizoram',
  'Nagaland',
  'Odisha',
  'Puducherry',
  'Punjab',
  'Rajasthan',
  'Sikkim',
  'Tamil Nadu',
  'Telangana',
  'Tripura',
  'Uttar Pradesh',
  'Uttarakhand',
  'West Bengal',
] as const

export type CustomSchemeMetadata = {
  scheme: 'OTHER'
  custom_scheme_name: string
  government_level: GovernmentLevel
  state: string | null
  retrieval_mode: 'EXTERNAL_OFFICIAL'
  enable_external_search: true
  external_search_consent: boolean
}

export function validateCustomSchemeNameClient(raw: string): string | null {
  if (/[\x00-\x1f\x7f]/.test(raw)) return 'Scheme name contains unsafe control characters.'
  const cleaned = raw.trim().replace(/\s+/g, ' ')
  if (!cleaned) return 'Enter a custom government scheme name.'
  if (cleaned.length < 2 || cleaned.length > 150) return 'Scheme name must be between 2 and 150 characters.'
  if (/(?:https?:\/\/|www\.|\b[a-z0-9-]+\.(?:com|org|net|in|gov|nic|io|co)\b)/i.test(cleaned)) {
    return 'Scheme name must not be a URL or domain name.'
  }
  if (/(?:\bsite:|\binurl:|\bintitle:|\bfiletype:|\bext:|["*<>|;])/i.test(cleaned)) {
    return 'Scheme name contains disallowed search operators.'
  }
  return null
}

export const VERDICT_CATEGORIES = [
  'SUPPORTED',
  'CONTRADICTED',
  'PARTIALLY_SUPPORTED',
  'INSUFFICIENT_EVIDENCE',
  'CONFLICTING_EVIDENCE',
  'TEMPORALLY_UNDETERMINED',
] as const

export type VerdictCategory = (typeof VERDICT_CATEGORIES)[number]
export type DisplayVerdictCategory = VerdictCategory | 'UNKNOWN'

export type VerifyRequest = {
  answer: string
  scheme?: string | null
  reference_date?: string | null
  source_answer_id?: string | null
  enable_external_search?: boolean | null
  external_search_consent?: boolean | null
  retrieval_mode?: RetrievalMode | null
  custom_scheme_name?: string | null
  government_level?: GovernmentLevel | null
  state?: string | null
  persist?: boolean | null
  client_request_id?: string | null
}

export type VerifyProgressResponse = {
  client_request_id: string | null
  active: boolean
  stage: string
  completed_claims: number | null
  total_claims: number | null
  elapsed_s: number
  error: string | null
  worker_busy: boolean
}

export type AssistantProvider = 'ollama' | 'gemini'

export type AssistantRuntimeInfo = {
  default_provider: AssistantProvider
  gemini_configured: boolean
  gemini_model: string
  allowed_gemini_models: string[]
  ollama_model: string
}

export type RuntimeProfileResponse = {
  profile_id: string
  reference_fingerprint: string | null
  llm_provider: string
  model: string
  model_digest: string
  temperature: number
  max_output_tokens: number
  timeout_s: number | null
  ollama_available: boolean
  embedding_model: string
  embedding_dimension: number
  top_n_evidence: number
  compact_schema: boolean
  corpus_name: string
  corpus_chunks: number
  worker_mode: string
  experimental_flags: Record<string, boolean>
  assistant_runtime?: AssistantRuntimeInfo | null
  external_search_available?: boolean
  external_search_enabled?: boolean
  external_search_assistant_enabled?: boolean
  external_search_verification_enabled?: boolean
  tavily_configured?: boolean
  supported_retrieval_modes?: string[]
  external_search_consent_required?: boolean
  external_search_max_results?: number
  external_search_max_documents?: number
  timestamp: string
}

export type ClassificationSummary = {
  primary_category: string
  secondary_categories: string[]
  confidence: number
  rationale: string
}

export type RankedEvidenceSummary = {
  evidence_id: string
  chunk_id: string
  rank: number
  ranking_score: number
  relationship: string
  similarity_score: number
  confidence: number
  doc_title?: string | null
  source_url?: string | null
  published_date?: string | null
  effective_date?: string | null
  version_label?: string | null
  authority_tier?: number | null
  start_page?: number | null
  end_page?: number | null
  evidence_text: string
  is_external: boolean
  ranking_reasons: string[]
}

export type TemporalSummary = {
  evidence_id: string
  temporal_status: string
  explanation: string
  reference_date?: string | null
  effective_date?: string | null
  published_date?: string | null
  version_label?: string | null
}

export type SourceReliabilitySummary = {
  source_id: string
  authority_tier: number
  reliability_label: string
  composite_score: number
  document_type: string
  domain?: string | null
}

export type ProvenanceRecordSummary = {
  claim_id: string
  evidence_id: string
  source: string
  document: string
  passage_id: string
  page?: number | null
  exact_quote: string
}

export type ClaimDecisionSummary = {
  category: string
  decision_strength: number
  reasons: string[]
  supporting_evidence_ids: string[]
  contradicting_evidence_ids: string[]
  key_quotes: string[]
  temporal_considerations: string[]
  source_reliability_notes: string[]
  unresolved_conflicts: string[]
  limitations: string[]
  explanation: string
}

export type OverallDecisionSummary = {
  category: string
  decision_strength: number
  claims_breakdown: Record<string, number>
  total_claims: number
  summary: string
  unresolved_conflicts_count: number
  limitations: string[]
}

export type ClaimVerificationResult = {
  claim_id: string
  claim_text: string
  claim_index: number
  status: string
  classification?: ClassificationSummary | null
  evidence_count: number
  ranked_evidence: RankedEvidenceSummary[]
  temporal_results: TemporalSummary[]
  source_reliability: SourceReliabilitySummary[]
  final_decision?: ClaimDecisionSummary | null
  provenance_trail: ProvenanceRecordSummary[]
  error_message?: string | null
}

export type VerifyResponse = {
  request_id: string
  answer_id: string
  query_scheme?: string | null
  reference_date?: string | null
  claim_count: number
  claims: ClaimVerificationResult[]
  summary: string
  status: string
  processing_time_ms: number
  external_search_attempted: boolean
  retrieval_mode?: RetrievalMode | string | null
  runtime_profile?: string | null
  custom_scheme_name?: string | null
  government_level?: GovernmentLevel | string | null
  state?: string | null
  external_search_metadata?: Record<string, unknown> | null
  limitations: string[]
  created_at: string
  overall_decision?: OverallDecisionSummary | null
  verification_id?: string | null
  persistence_status: string
  persistence_error?: string | null
}

export type HealthResponse = {
  status: string
  service: string
  api_version?: string
  version: string
  timestamp: string
}

export type DatabaseHealthResponse = {
  database: string
  status: string
}

export type VerificationRunSummary = {
  id: string
  request_id?: string | null
  source_answer_id?: string | null
  query_scheme?: string | null
  reference_date?: string | null
  status: string
  claims_count: number
  processing_time_ms?: number | null
  created_at: string
  completed_at?: string | null
}

export type VerificationRunDetail = VerificationRunSummary & {
  input_answer: string
  summary?: string | null
  processing_error?: string | null
  started_at: string
}

export type VerificationListResponse = {
  items: VerificationRunSummary[]
  total: number
  limit: number
  offset: number
  has_more: boolean
}

export type ClaimHistoryItem = {
  id: string
  verification_id: string
  claim_identifier: string
  claim_text: string
  claim_index: number
  claim_type: string
  status: string
  classification_category?: string | null
  classification_confidence?: number | null
  classification_rationale?: string | null
  created_at: string
}

export type EvidenceHistoryItem = {
  id: string
  claim_id: string
  evidence_identifier?: string | null
  chunk_id?: string | null
  source_id: string
  source_title?: string | null
  source_url?: string | null
  scheme_name?: string | null
  rank: number
  page_number?: number | null
  end_page?: number | null
  similarity_score?: number | null
  composite_score?: number | null
  confidence?: number | null
  relationship_type?: string | null
  is_external: boolean
  content_sha256?: string | null
  passage_quote: string
  created_at: string
}

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
export const DEFAULT_VERIFY_TIMEOUT_MS = Number(process.env.NEXT_PUBLIC_VERIFY_TIMEOUT_MS || 1_200_000)

export function normalizeVerdictCategory(raw?: string | null): DisplayVerdictCategory {
  if (!raw) return 'UNKNOWN'
  const upper = raw.trim().toUpperCase()
  if ((VERDICT_CATEGORIES as readonly string[]).includes(upper)) {
    return upper as VerdictCategory
  }
  return 'UNKNOWN'
}

export function formatVerdictLabel(category: DisplayVerdictCategory, raw?: string | null): string {
  switch (category) {
    case 'SUPPORTED':
      return 'Supported'
    case 'CONTRADICTED':
      return 'Contradicted'
    case 'PARTIALLY_SUPPORTED':
      return 'Partially Supported'
    case 'INSUFFICIENT_EVIDENCE':
      return 'Insufficient Evidence'
    case 'CONFLICTING_EVIDENCE':
      return 'Conflicting Evidence'
    case 'TEMPORALLY_UNDETERMINED':
      return 'Temporally Undetermined'
    default:
      return raw ? `Unknown (${raw})` : 'Unknown Verdict'
  }
}

export function isValidIsoDate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false
  const [y, m, d] = value.split('-').map(Number)
  const dt = new Date(Date.UTC(y, m - 1, d))
  return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d
}

function extractErrorMessage(body: unknown, fallback: string): string {
  if (!body || typeof body !== 'object') return fallback
  const record = body as Record<string, unknown>
  if (typeof record.detail === 'string' && record.detail.trim()) return record.detail
  if (Array.isArray(record.detail) && record.detail.length > 0) {
    const msgs = record.detail
      .map(item => (item && typeof item === 'object' && 'msg' in item ? String((item as { msg: unknown }).msg) : ''))
      .filter(Boolean)
    if (msgs.length > 0) return msgs.join('; ')
  }
  if (typeof record.message === 'string' && record.message.trim()) return record.message
  return fallback
}

export async function verifyAnswer(
  input: VerifyRequest,
  options?: { timeoutMs?: number; signal?: AbortSignal }
): Promise<VerifyResponse> {
  const timeoutMs = options?.timeoutMs ?? DEFAULT_VERIFY_TIMEOUT_MS
  const controller = new AbortController()
  const onExternalAbort = () => controller.abort()
  options?.signal?.addEventListener('abort', onExternalAbort)
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs)

  const payload: VerifyRequest = {
    answer: input.answer.trim(),
    scheme: input.scheme && input.scheme.trim() ? input.scheme.trim() : null,
    reference_date: input.reference_date && input.reference_date.trim() ? input.reference_date.trim() : null,
    source_answer_id: input.source_answer_id && input.source_answer_id.trim() ? input.source_answer_id.trim() : null,
    enable_external_search: input.enable_external_search ?? false,
    persist: input.persist ?? true,
    client_request_id: input.client_request_id ?? null,
  }

  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify(payload),
    })
    const body = await response.json().catch(() => null)
    if (!response.ok) {
      throw new Error(extractErrorMessage(body, `Verification request failed (HTTP ${response.status}).`))
    }
    if (!body || typeof body !== 'object' || !Array.isArray((body as VerifyResponse).claims)) {
      throw new Error('Invalid response structure returned by POST /api/v1/verify.')
    }
    return body as VerifyResponse
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new Error(
        `Verification request exceeded the ${Math.round(timeoutMs / 1000)}s client timeout or was cancelled. Note: local Ollama inference on the server may still finish its current call.`
      )
    }
    if (error instanceof TypeError) {
      throw new Error(`Backend unreachable at ${API_BASE_URL}. Confirm FastAPI is running on port 8000.`)
    }
    throw error
  } finally {
    window.clearTimeout(timeout)
    options?.signal?.removeEventListener('abort', onExternalAbort)
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health`)
  if (!response.ok) throw new Error(`API health check failed (${response.status}).`)
  return (await response.json()) as HealthResponse
}

export async function fetchDatabaseHealth(): Promise<DatabaseHealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health/database`)
  if (!response.ok) throw new Error(`Database health check failed (${response.status}).`)
  return (await response.json()) as DatabaseHealthResponse
}

export async function fetchRuntimeProfile(): Promise<RuntimeProfileResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health/runtime`)
  if (!response.ok) throw new Error(`Runtime profile check failed (${response.status}).`)
  return (await response.json()) as RuntimeProfileResponse
}

export async function fetchVerifyProgress(clientRequestId: string): Promise<VerifyProgressResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verify/progress/${encodeURIComponent(clientRequestId)}`)
  if (!response.ok) throw new Error(`Progress check failed (${response.status}).`)
  return (await response.json()) as VerifyProgressResponse
}

export type VerifyJobState = 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED' | 'INTERRUPTED'

export type VerifyJobRecord = {
  job_id: string
  client_request_id: string
  source_answer_id?: string | null
  scheme?: string | null
  reference_date?: string | null
  status: VerifyJobState
  stage: string
  completed_claims: number | null
  total_claims: number | null
  elapsed_s: number
  verification_id?: string | null
  error?: string | null
  worker_busy: boolean
  deduplicated?: boolean
  created_at: string
  started_at?: string | null
  completed_at?: string | null
}

export async function submitVerifyJob(input: VerifyRequest): Promise<VerifyJobRecord> {
  const isExternal = input.retrieval_mode === 'EXTERNAL_OFFICIAL'
  const payload: VerifyRequest = isExternal
    ? {
        answer: input.answer.trim(),
        scheme: 'OTHER',
        custom_scheme_name: input.custom_scheme_name?.trim() || null,
        government_level: input.government_level ?? 'CENTRAL',
        state: input.government_level === 'STATE' ? (input.state?.trim() || null) : null,
        retrieval_mode: 'EXTERNAL_OFFICIAL',
        enable_external_search: Boolean(input.enable_external_search),
        external_search_consent: Boolean(input.external_search_consent),
        reference_date: input.reference_date && input.reference_date.trim() ? input.reference_date.trim() : null,
        source_answer_id: input.source_answer_id && input.source_answer_id.trim() ? input.source_answer_id.trim() : null,
        persist: input.persist ?? true,
        client_request_id: input.client_request_id ?? null,
      }
    : {
        answer: input.answer.trim(),
        scheme: input.scheme && input.scheme.trim() ? input.scheme.trim() : null,
        reference_date: input.reference_date && input.reference_date.trim() ? input.reference_date.trim() : null,
        source_answer_id: input.source_answer_id && input.source_answer_id.trim() ? input.source_answer_id.trim() : null,
        enable_external_search: false,
        persist: input.persist ?? true,
        client_request_id: input.client_request_id ?? null,
      }
  const response = await fetch(`${API_BASE_URL}/api/v1/verify/jobs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(extractErrorMessage(body, `Background verification submission failed (HTTP ${response.status}).`))
  }
  return body as VerifyJobRecord
}

export async function fetchVerifyJobStatus(jobId: string): Promise<VerifyJobRecord> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verify/jobs/${encodeURIComponent(jobId)}`)
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(extractErrorMessage(body, `Failed to load job status (${response.status}).`))
  }
  return body as VerifyJobRecord
}

export async function fetchVerifyJobResult(jobId: string): Promise<VerifyResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verify/jobs/${encodeURIComponent(jobId)}/result`)
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(extractErrorMessage(body, `Failed to load job result (${response.status}).`))
  }
  return body as VerifyResponse
}

export async function cancelVerifyJob(jobId: string): Promise<{ cancel_status: string; detail?: string; job: VerifyJobRecord }> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verify/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  })
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(extractErrorMessage(body, `Failed to cancel job (${response.status}).`))
  }
  return body as { cancel_status: string; detail?: string; job: VerifyJobRecord }
}

export async function fetchVerifications(limit = 20, offset = 0): Promise<VerificationListResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verifications?limit=${limit}&offset=${offset}`)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(extractErrorMessage(body, `Failed to load verification history (${response.status}).`))
  return body as VerificationListResponse
}

export async function fetchVerificationDetail(verificationId: string): Promise<VerificationRunDetail> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verifications/${encodeURIComponent(verificationId)}`)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(extractErrorMessage(body, `Failed to load verification detail (${response.status}).`))
  return body as VerificationRunDetail
}

export async function fetchVerificationClaims(verificationId: string): Promise<ClaimHistoryItem[]> {
  const response = await fetch(`${API_BASE_URL}/api/v1/verifications/${encodeURIComponent(verificationId)}/claims`)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(extractErrorMessage(body, `Failed to load verification claims (${response.status}).`))
  return body as ClaimHistoryItem[]
}

export async function fetchClaimEvidence(claimId: string): Promise<EvidenceHistoryItem[]> {
  const response = await fetch(`${API_BASE_URL}/api/v1/claims/${encodeURIComponent(claimId)}/evidence`)
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(extractErrorMessage(body, `Failed to load claim evidence (${response.status}).`))
  return body as EvidenceHistoryItem[]
}

// ── Evidence-Grounded AI Assistant API ────────────────────────────────────────

export type AssistantCitation = {
  index: number
  source_id: string
  chunk_id: string
  title: string
  source_url?: string | null
  excerpt: string
  published_date?: string | null
  effective_date?: string | null
  version_label?: string | null
  similarity_score: number
  temporal_status: string
  authority_tier?: number | null
  is_external?: boolean
  retrieval_provider?: string | null
  retrieval_mode?: string | null
  retrieval_timestamp?: string | null
  government_level?: string | null
  state?: string | null
  original_url?: string | null
  final_validated_url?: string | null
  domain?: string | null
  document_content_hash?: string | null
}

export type StructuredBullet = {
  text: string
  cited_indices: number[]
}

export type StructuredSection = {
  heading: string
  paragraphs: string[]
  bullets: StructuredBullet[]
  cited_indices: number[]
}

export type KeyFact = {
  label: string
  value: string
  cited_indices: number[]
}

export type StructuredAnswerPayload = {
  status: 'ANSWERED' | 'INSUFFICIENT_EVIDENCE'
  direct_answer: string
  sections: StructuredSection[]
  key_facts: KeyFact[]
  evidence_limitations: string[]
  cited_indices: number[]
}

export type AssistantGenerateRequest = {
  question: string
  scheme: string
  reference_date?: string | null
  provider?: AssistantProvider | null
  model?: string | null
  retrieval_mode?: RetrievalMode | null
  custom_scheme_name?: string | null
  government_level?: GovernmentLevel | null
  state?: string | null
  enable_external_search?: boolean
  external_search_consent?: boolean
  client_request_id?: string | null
}

export type AssistantGenerateResponse = {
  request_id: string
  question: string
  generated_answer: string
  structured_answer?: StructuredAnswerPayload | null
  detected_intents?: string[]
  answer_plan?: Record<string, unknown> | null
  scheme: string
  reference_date: string
  citations: AssistantCitation[]
  generation_status: 'COMPLETED' | 'INSUFFICIENT_EVIDENCE' | 'GENERATION_FAILED'
  verification_status: 'NOT_YET_VERIFIED'
  provider?: string
  model_identifier: string
  runtime_profile: string
  retrieval_mode?: RetrievalMode | string
  government_level?: GovernmentLevel | string | null
  state?: string | null
  external_search_metadata?: Record<string, unknown> | null
  elapsed_seconds: number
  token_usage?: Record<string, unknown> | null
  warnings: string[]
}

export type AssistantProgressResponse = {
  client_request_id: string | null
  active: boolean
  stage: string
  elapsed_s: number
  error: string | null
  worker_busy: boolean
}

export type VerificationHandoffPayload = {
  request_id: string
  question: string
  answer: string
  scheme: string
  reference_date: string
  retrieval_mode?: RetrievalMode
  custom_scheme_name?: string | null
  government_level?: GovernmentLevel | null
  state?: string | null
}

export async function generateAssistantAnswer(
  input: AssistantGenerateRequest,
  options?: { timeoutMs?: number; signal?: AbortSignal }
): Promise<AssistantGenerateResponse> {
  const timeoutMs = options?.timeoutMs ?? DEFAULT_VERIFY_TIMEOUT_MS
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs)
  const onExternalAbort = () => controller.abort()
  options?.signal?.addEventListener('abort', onExternalAbort, { once: true })

  const isExternal = input.retrieval_mode === 'EXTERNAL_OFFICIAL'
  const payload: Record<string, unknown> = isExternal
    ? {
        question: input.question.trim(),
        scheme: 'OTHER',
        custom_scheme_name: input.custom_scheme_name?.trim() || null,
        government_level: input.government_level ?? 'CENTRAL',
        state: input.government_level === 'STATE' ? (input.state?.trim() || null) : null,
        retrieval_mode: 'EXTERNAL_OFFICIAL',
        enable_external_search: Boolean(input.enable_external_search),
        external_search_consent: Boolean(input.external_search_consent),
        reference_date: input.reference_date && input.reference_date.trim() ? input.reference_date.trim() : null,
        provider: input.provider ?? null,
        model: input.model ?? null,
        client_request_id: input.client_request_id ?? null,
      }
    : {
        question: input.question.trim(),
        scheme: input.scheme,
        reference_date: input.reference_date && input.reference_date.trim() ? input.reference_date.trim() : null,
        provider: input.provider ?? null,
        model: input.model ?? null,
        client_request_id: input.client_request_id ?? null,
      }

  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/assistant/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify(payload),
    })
    const body = await response.json().catch(() => null)
    if (!response.ok) {
      if (response.status === 403) {
        const msg = extractErrorMessage(body, '')
        if (msg.toLowerCase().includes('consent') || msg.toLowerCase().includes('disabled')) {
          throw new Error(msg)
        }
        throw new Error(
          'Access forbidden by backend server (HTTP 403). Check API credentials or external search configuration.'
        )
      }
      if (response.status === 401) {
        throw new Error(
          'Cloud API credentials are missing or invalid on the backend server. Switch to Qwen Local or check backend .env configuration.'
        )
      }
      if (response.status === 429) {
        const msg = extractErrorMessage(body, '')
        if (msg.toLowerCase().includes('quota') || msg.toLowerCase().includes('rate limit')) {
          throw new Error(
            'Gemini API quota or rate limit exceeded. Wait briefly and retry, or switch manually to Qwen Local.'
          )
        }
        throw new Error(
          extractErrorMessage(body, 'Shared inference worker is currently busy with another request (HTTP 429). Please wait and try again.')
        )
      }
      if (response.status === 503) {
        throw new Error(
          input.provider === 'gemini'
            ? 'Gemini Cloud service is temporarily unavailable (high demand or outage). You may retry or switch manually to Qwen Local.'
            : 'Local Ollama service or model is currently unavailable. Confirm Ollama is running or switch to Gemini Cloud.'
        )
      }
      if (response.status === 504) {
        throw new Error(
          'Assistant generation timed out before completing. Please retry or try a more specific question.'
        )
      }
      throw new Error(extractErrorMessage(body, `Assistant generation failed (HTTP ${response.status}).`))
    }
    if (!body || typeof body !== 'object' || typeof (body as AssistantGenerateResponse).generated_answer !== 'string' || !Array.isArray((body as AssistantGenerateResponse).citations)) {
      throw new Error('Invalid response structure returned by POST /api/v1/assistant/generate.')
    }
    return body as AssistantGenerateResponse
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new Error(
        `Assistant request exceeded the ${Math.round(timeoutMs / 1000)}s client timeout or was cancelled. Note: local Ollama inference on the server may still finish its current call.`
      )
    }
    if (error instanceof TypeError) {
      throw new Error(`Backend unreachable at ${API_BASE_URL}. Confirm FastAPI is running on port 8000.`)
    }
    throw error
  } finally {
    window.clearTimeout(timeout)
    options?.signal?.removeEventListener('abort', onExternalAbort)
  }
}

export async function fetchAssistantProgress(clientRequestId: string): Promise<AssistantProgressResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/assistant/progress/${encodeURIComponent(clientRequestId)}`)
  if (!response.ok) throw new Error(`Assistant progress check failed (${response.status}).`)
  return (await response.json()) as AssistantProgressResponse
}
