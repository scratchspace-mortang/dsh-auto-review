/**
 * The pre-review LOCAL-MODEL PROBE: one bounded HTTP GET against the local
 * model's own health surface, asked before a reviewer would run. It answers a
 * single question — is the local model reachable right now — and nothing about
 * the reviewer's own route: a failed probe says the LOCAL model is down, never
 * that the configured (possibly cloud) reviewer is unavailable. The answerer
 * decides what a failure means (see `AutoReviewRuntime.answer`); this module
 * only reports it.
 * @module dsh-auto-review/local-model-probe
 */

/**
 * Probe deadline default in milliseconds: long enough for a loaded local
 * server to answer, short enough to sit in front of every review.
 */
export const DEFAULT_LOCAL_MODEL_PROBE_TIMEOUT_MS = 1500

/**
 * The `provider` value a probe allow records in its audit verdict, so the log
 * names what settled the call instead of implying a reviewer ran.
 */
export const LOCAL_MODEL_PROBE_PROVIDER = 'local-model-probe'

/**
 * The probe URL as it may be written to the audit log and the journal: the
 * origin and path only. A `user:pass@` component and any query string are
 * dropped, because both the session log and the journal are durable and a
 * probe URL may carry a token; the probe itself still fetches the configured
 * URL unchanged. A URL that does not parse is replaced entirely, since no
 * fragment of it can be shown to be safe.
 * @param url - the configured probe URL.
 * @returns the redacted display form.
 */
export function displayProbeUrl(url: string): string {
  try {
    const parsed = new URL(url)
    return `${parsed.protocol}//${parsed.host}${parsed.pathname}`
  } catch {
    return '<configured localModelProbeUrl>'
  }
}

/** One probe outcome. */
export interface LocalModelProbeResult {
  /** True when the endpoint answered below 500: any HTTP answer means the server is up. */
  readonly ok: boolean
  /** The evidence: `HTTP <status>`, the transport failure, or the timeout. */
  readonly detail: string
}

/** The fetch surface the probe needs (injected so tests never touch the network). */
export type ProbeFetch = (url: string, init: RequestInit) => Promise<Response>

/**
 * Flatten a fetch rejection into its most specific message. A Node fetch
 * failure reads `TypeError: fetch failed` and keeps the useful part
 * (ECONNREFUSED, ENOTFOUND, ...) in `cause`, so the cause is appended when it
 * carries one.
 * @param error - the thrown value.
 * @returns a one-line description.
 */
function describeFetchError(error: unknown): string {
  if (!(error instanceof Error)) return String(error)
  const cause = (error as { cause?: unknown }).cause
  if (cause instanceof Error && cause.message !== '') return `${error.message} (${cause.message})`
  return error.message
}

/**
 * Ask the local model whether it is running: GET its health surface and read
 * the status. A refused connection, a transport error, a timeout, or a 5xx
 * answer all mean "not running". Any other HTTP answer (2xx, 3xx, or a 4xx
 * such as a wrong path or a missing token) means the server answered, so the
 * probe reports it reachable and the normal review path runs. A 4xx is
 * deliberately NOT a failure: it would turn a mistyped probe URL into an
 * allow-everything switch, and a probe must fail toward review.
 *
 * The request is GET rather than HEAD because a local inference server may not
 * implement HEAD, and the body is cancelled unread: only the status matters.
 * @param url - the configured HTTP(S) probe URL.
 * @param timeoutMs - the probe deadline.
 * @param fetchImpl - fetch used for the request; the default reads
 *   `globalThis.fetch` at call time, so a test stub applies.
 * @returns the outcome with its evidence; never throws.
 */
export async function probeLocalModel(
  url: string,
  timeoutMs: number,
  fetchImpl: ProbeFetch | undefined = undefined,
): Promise<LocalModelProbeResult> {
  const doFetch: ProbeFetch = fetchImpl ?? ((input, init) => globalThis.fetch(input, init))
  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  try {
    const response = await doFetch(url, {
      method: 'GET',
      headers: { accept: 'application/json' },
      redirect: 'follow',
      signal: controller.signal,
    })
    const detail = `HTTP ${String(response.status)}`
    try {
      await response.body?.cancel()
    } catch {
      // A body that is already locked or consumed needs no cleanup.
    }
    return { ok: response.status < 500, detail }
  } catch (error: unknown) {
    return { ok: false, detail: timedOut ? `timed out after ${String(timeoutMs)} ms` : describeFetchError(error) }
  } finally {
    clearTimeout(timer)
  }
}
