'use client'

import { Globe, Database, ShieldAlert, CheckCircle2, AlertTriangle } from 'lucide-react'
import {
  CANONICAL_SCHEMES,
  INDIAN_STATES_AND_UTS,
  validateCustomSchemeNameClient,
  type GovernmentLevel,
  type RetrievalMode,
  type RuntimeProfileResponse,
} from '@/lib/api'

export type SchemeSelectionState = {
  selectedScheme: string // One of CANONICAL_SCHEMES or 'OTHER'
  customSchemeName: string
  governmentLevel: GovernmentLevel
  state: string
  retrievalMode: RetrievalMode
  externalSearchConsent: boolean
}

export const DEFAULT_SCHEME_SELECTION: SchemeSelectionState = {
  selectedScheme: 'PM-KISAN',
  customSchemeName: '',
  governmentLevel: 'CENTRAL',
  state: '',
  retrievalMode: 'LOCAL_C4',
  externalSearchConsent: false,
}

export function getExternalSearchAvailability(
  runtimeProfile: RuntimeProfileResponse | null,
  target: 'assistant' | 'verification'
): {
  available: boolean
  label: string
  detail: string
  tone: 'ready' | 'disabled' | 'unavailable'
} {
  if (!runtimeProfile) {
    return {
      available: false,
      label: 'Backend unreachable',
      detail: 'Unable to read runtime external-search status from GET /api/v1/health/runtime.',
      tone: 'unavailable',
    }
  }
  const tavilyConfigured = Boolean(runtimeProfile.tavily_configured ?? runtimeProfile.external_search_available)
  const globalEnabled = Boolean(runtimeProfile.external_search_enabled)
  const targetEnabled =
    target === 'assistant'
      ? Boolean(runtimeProfile.external_search_assistant_enabled)
      : Boolean(runtimeProfile.external_search_verification_enabled)

  if (!tavilyConfigured) {
    return {
      available: false,
      label: 'Credentials unavailable',
      detail: 'TAVILY_API_KEY is not configured on the backend server. Local C4 schemes remain available.',
      tone: 'unavailable',
    }
  }
  if (!globalEnabled || !targetEnabled) {
    return {
      available: false,
      label: 'Disabled on server',
      detail: `Tavily credentials are present, but server-side external search for ${target === 'assistant' ? 'AI Assistant' : 'Verify Answer'} is disabled by default. Local C4 schemes remain available.`,
      tone: 'disabled',
    }
  }
  return {
    available: true,
    label: 'Available & enabled',
    detail: 'Official gov.in/nic.in web discovery via Tavily is enabled on the backend. Explicit consent is required per request.',
    tone: 'ready',
  }
}

export function isSchemeSelectionValid(
  sel: SchemeSelectionState,
  runtimeProfile: RuntimeProfileResponse | null,
  target: 'assistant' | 'verification'
): { valid: boolean; error: string | null } {
  if (sel.selectedScheme !== 'OTHER') {
    return { valid: true, error: null }
  }
  const avail = getExternalSearchAvailability(runtimeProfile, target)
  if (!avail.available) {
    return { valid: false, error: avail.detail }
  }
  const nameErr = validateCustomSchemeNameClient(sel.customSchemeName)
  if (nameErr) {
    return { valid: false, error: nameErr }
  }
  if (sel.governmentLevel === 'STATE' && !sel.state.trim()) {
    return { valid: false, error: 'Select a valid Indian State or Union Territory.' }
  }
  if (!sel.externalSearchConsent) {
    return { valid: false, error: 'Explicit external search consent is required for this request.' }
  }
  return { valid: true, error: null }
}

export function GovernmentSchemeSelector({
  value,
  onChange,
  runtimeProfile,
  target,
  disabled = false,
  allowEmptyCanonical = false,
}: {
  value: SchemeSelectionState
  onChange: (next: SchemeSelectionState) => void
  runtimeProfile: RuntimeProfileResponse | null
  target: 'assistant' | 'verification'
  disabled?: boolean
  allowEmptyCanonical?: boolean
}) {
  const isOther = value.selectedScheme === 'OTHER'
  const avail = getExternalSearchAvailability(runtimeProfile, target)
  const nameErr = isOther && value.customSchemeName.length > 0 ? validateCustomSchemeNameClient(value.customSchemeName) : null

  return (
    <div className="space-y-3">
      <label className="block text-xs font-semibold text-slate-700">
        Government scheme {allowEmptyCanonical ? '(optional for local)' : '(required)'}
        <select
          value={value.selectedScheme}
          disabled={disabled}
          onChange={e => {
            const nextScheme = e.target.value
            if (nextScheme === 'OTHER') {
              onChange({
                ...value,
                selectedScheme: 'OTHER',
                retrievalMode: 'EXTERNAL_OFFICIAL',
                externalSearchConsent: false,
              })
            } else {
              onChange({
                selectedScheme: nextScheme,
                customSchemeName: '',
                governmentLevel: 'CENTRAL',
                state: '',
                retrievalMode: 'LOCAL_C4',
                externalSearchConsent: false,
              })
            }
          }}
          className="mt-2 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
        >
          {allowEmptyCanonical && <option value="">Auto-detect (Local C4)</option>}
          {CANONICAL_SCHEMES.map(s => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
          <option value="OTHER">Other Government Scheme (External Official Search)</option>
        </select>
      </label>

      {!isOther ? (
        <p className="inline-flex items-center gap-1.5 text-[11px] text-slate-500">
          <Database className="size-3.5 text-slate-400" />
          Mode: <strong>LOCAL_C4</strong> · Uses frozen 1,114-chunk local corpus (external search disabled).
        </p>
      ) : (
        <div className="space-y-3 rounded-xl border border-indigo-200 bg-indigo-50/40 p-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold text-indigo-900">
              <Globe className="size-3.5 text-indigo-600" />
              EXTERNAL_OFFICIAL Mode (Tavily Gov.in/Nic.in Discovery)
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                avail.tone === 'ready'
                  ? 'bg-emerald-100 text-emerald-800'
                  : avail.tone === 'disabled'
                    ? 'bg-amber-100 text-amber-800'
                    : 'bg-red-100 text-red-800'
              }`}
            >
              {avail.tone === 'ready' ? (
                <CheckCircle2 className="size-3" />
              ) : avail.tone === 'disabled' ? (
                <AlertTriangle className="size-3" />
              ) : (
                <ShieldAlert className="size-3" />
              )}
              {avail.label}
            </span>
          </div>

          <p className="text-[11px] text-slate-600">{avail.detail}</p>

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="block font-semibold text-slate-700">
              Custom government scheme name (required)
              <input
                value={value.customSchemeName}
                disabled={disabled}
                maxLength={150}
                onChange={e =>
                  onChange({
                    ...value,
                    customSchemeName: e.target.value,
                    externalSearchConsent: false,
                  })
                }
                placeholder="e.g. PM Vishwakarma"
                className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
              />
              {nameErr && <span className="mt-1 block text-[11px] font-normal text-red-600">{nameErr}</span>}
            </label>

            <label className="block font-semibold text-slate-700">
              Government level
              <select
                value={value.governmentLevel}
                disabled={disabled}
                onChange={e => {
                  const lvl = e.target.value as GovernmentLevel
                  onChange({
                    ...value,
                    governmentLevel: lvl,
                    state: lvl === 'CENTRAL' ? '' : value.state,
                    externalSearchConsent: false,
                  })
                }}
                className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
              >
                <option value="CENTRAL">Central Government</option>
                <option value="STATE">State Government</option>
              </select>
            </label>
          </div>

          {value.governmentLevel === 'STATE' && (
            <label className="block font-semibold text-slate-700">
              State / Union Territory (required)
              <select
                value={value.state}
                disabled={disabled}
                onChange={e =>
                  onChange({
                    ...value,
                    state: e.target.value,
                    externalSearchConsent: false,
                  })
                }
                className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-normal outline-none focus:ring-4 focus:ring-indigo-100 disabled:opacity-60"
              >
                <option value="">Select State or Union Territory…</option>
                {INDIAN_STATES_AND_UTS.map(st => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>
            </label>
          )}

          <div className="rounded-lg border border-amber-200 bg-amber-50/80 p-3 text-[11px] text-amber-900">
            <p className="leading-relaxed">
              Search official government websites using Tavily. A minimized policy search query will be sent to an external search provider. Do not enter Aadhaar numbers, bank details, or other personal information.
            </p>
            <label className="mt-2 flex cursor-pointer items-center gap-2 font-semibold text-slate-900">
              <input
                type="checkbox"
                disabled={disabled || !avail.available}
                checked={value.externalSearchConsent}
                onChange={e => onChange({ ...value, externalSearchConsent: e.target.checked })}
                className="size-4 accent-indigo-600 disabled:cursor-not-allowed"
              />
              I consent to external web search for this request.
            </label>
          </div>
        </div>
      )}
    </div>
  )
}
