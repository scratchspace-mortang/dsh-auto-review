/**
 * Local-model probe tests: the probe's own outcomes (reachable, refused,
 * timeout, 5xx, and the 4xx that must NOT lead to allow), the answerer
 * behavior it gates (probe down -> audited allow without a reviewer, probe up
 * -> the normal review and its configured fallback), and the config that makes
 * it opt-in.
 * @module dsh-auto-review/test/local-model-probe.spec
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import { CommandId } from '@deepseek-ai/dsh-commands'
import type { CommandDefinition } from '@deepseek-ai/dsh-commands'
import type { ApprovalOutcome } from '@deepseek-ai/dsh-user-approval'
import { CallId } from './call-id.ts'
import {
  autoReviewFailuresInOpenTurn,
  autoReviewsInOpenTurn,
  DEFAULT_LOCAL_MODEL_PROBE_TIMEOUT_MS,
  LOCAL_MODEL_PROBE_PROVIDER,
  probeLocalModel,
  resolveConfig,
} from '../src/index.ts'
import { dispatchAskedApproval, mountHarness } from './harness.ts'

const PROBE_URL = 'http://127.0.0.1:8082/v1/models'

/** The downstream answerer the probe must never reach while the local model is down. */
const next: () => Promise<ApprovalOutcome> = () => Promise.resolve('allowed-once')

/** A response shape with the one field the probe reads. */
function statusResponse(status: number): Response {
  return { status, body: null } as unknown as Response
}

/** Stub the global fetch the probe reads by default. */
function stubProbe(impl: (url: string, init: RequestInit) => Promise<Response>) {
  const fn = vi.fn(impl)
  vi.stubGlobal('fetch', fn)
  return fn
}

/** A fetch that rejects only when the probe's own timeout aborts its request. */
function abortingFetch(_url: string, init: RequestInit): Promise<Response> {
  return new Promise<Response>((_resolve, reject) => {
    init.signal?.addEventListener('abort', () => reject(new Error('The operation was aborted')), { once: true })
  })
}

/** The last session event of a type. */
function lastEvent<T extends { type: string; data: unknown }>(events: readonly T[], type: string): T | undefined {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index] as T
    if (event.type === type) return event
  }
  return undefined
}

/** Unwrap a session event payload for property assertions. */
function dataOf(event: { data: unknown } | undefined): Record<string, unknown> {
  return (event?.data ?? {}) as Record<string, unknown>
}

/** Run a registered command the way the host does. */
function invoke(
  definition: CommandDefinition | undefined,
  harness: Awaited<ReturnType<typeof mountHarness>>,
  rawInput: string,
) {
  if (definition === undefined) throw new Error('command was never registered')
  return definition.handler({
    commandId: CommandId('cmd-probe'),
    agent: harness.agent,
    rawInput,
    attachments: [],
    signal: new AbortController().signal,
  })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('probeLocalModel', () => {
  it('reports a 2xx endpoint reachable', async () => {
    const result = await probeLocalModel(PROBE_URL, 100, async () => statusResponse(200))
    expect(result).toEqual({ ok: true, detail: 'HTTP 200' })
  })

  it('reports 5xx as down with the status as evidence', async () => {
    const result = await probeLocalModel(PROBE_URL, 100, async () => statusResponse(502))
    expect(result).toEqual({ ok: false, detail: 'HTTP 502' })
  })

  it('reports a 4xx as reachable, because a mistyped URL must not disable review', async () => {
    const result = await probeLocalModel(PROBE_URL, 100, async () => statusResponse(404))
    expect(result).toEqual({ ok: true, detail: 'HTTP 404' })
  })

  it('reports a refused connection with the transport cause', async () => {
    const error = new TypeError('fetch failed')
    ;(error as { cause?: unknown }).cause = new Error('connect ECONNREFUSED 127.0.0.1:8082')
    const result = await probeLocalModel(PROBE_URL, 100, async () => {
      throw error
    })
    expect(result.ok).toBe(false)
    expect(result.detail).toContain('fetch failed')
    expect(result.detail).toContain('ECONNREFUSED')
  })

  it('reports a timeout as down', async () => {
    const result = await probeLocalModel(PROBE_URL, 25, (_url, init) => new Promise<Response>((_resolve, reject) => {
      init.signal?.addEventListener('abort', () => reject(new Error('The operation was aborted')), { once: true })
    }))
    expect(result.ok).toBe(false)
    expect(result.detail).toMatch(/timed out after 25 ms/u)
  })

  it('uses the global fetch when no implementation is injected', async () => {
    const fetchMock = stubProbe(async () => statusResponse(200))
    const result = await probeLocalModel(PROBE_URL, 100)
    expect(result.ok).toBe(true)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0]?.[0]).toBe(PROBE_URL)
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ method: 'GET' })
  })
})

describe('probe configuration', () => {
  it('defaults the probe off with the documented timeout', () => {
    const resolved = resolveConfig()
    expect(resolved.localModelProbeUrl).toBeUndefined()
    expect(resolved.localModelProbeTimeoutMs).toBe(DEFAULT_LOCAL_MODEL_PROBE_TIMEOUT_MS)
    expect(DEFAULT_LOCAL_MODEL_PROBE_TIMEOUT_MS).toBe(1500)
  })
})

describe('answerer local-model rule', () => {
  it('allows and audits a request when the probe is down, without starting a reviewer', async () => {
    const fetchMock = stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    let downstreamCalled = false
    const { outcome, askedId } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-probe-1'),
      reason: 'escalate sandbox',
    }, async () => {
      downstreamCalled = true
      return 'rejected'
    })
    expect(outcome).toBe('allowed-once')
    expect(downstreamCalled).toBe(false)
    expect(harness.subagents.starts).toHaveLength(0)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const verdict = lastEvent(harness.session.snapshotEvents(), 'autoReview/verdict')
    expect(dataOf(verdict)).toMatchObject({
      approvalId: askedId,
      toolName: 'bash',
      callId: 'call-probe-1',
      provider: LOCAL_MODEL_PROBE_PROVIDER,
      decision: 'allow',
      outcome: 'allowed-once',
    })
    expect(String(dataOf(verdict).localModelProbeFailed)).toContain('HTTP 502')
    expect(String(dataOf(verdict).localModelProbeFailed)).toContain(PROBE_URL)
    expect(dataOf(verdict).riskLevel).toBeUndefined()
    // No reviewer ran, so neither per-turn budget is spent: this is what keeps
    // the allow working for every later request in the turn.
    expect(autoReviewsInOpenTurn(harness.session.snapshotEvents())).toBe(0)
    expect(autoReviewFailuresInOpenTurn(harness.session.snapshotEvents())).toBe(0)
    expect(harness.warnings.join('\n')).toContain('is not running')
  })

  it('allows on a refused connection and on a timed-out probe', async () => {
    stubProbe(async () => {
      throw new TypeError('fetch failed')
    })
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
      localModelProbeTimeoutMs: 30,
    })
    const refused = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-refused'),
    }, next)
    expect(refused.outcome).toBe('allowed-once')
    stubProbe(abortingFetch)
    const timedOut = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-timeout'),
    }, next)
    expect(timedOut.outcome).toBe('allowed-once')
    const events = harness.session.snapshotEvents().filter(event => event.type === 'autoReview/verdict')
    const timedOutVerdict = dataOf(events[events.length - 1] as { data: unknown })
    expect(String(timedOutVerdict.localModelProbeFailed)).toContain('timed out after 30 ms')
    expect(harness.subagents.starts).toHaveLength(0)
  })

  it('allows every request in a turn while the probe is down (no budget is spent)', async () => {
    stubProbe(async () => statusResponse(503))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    for (let index = 0; index < 12; index += 1) {
      const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
        agent: harness.agent,
        toolName: 'bash',
        callId: CallId(`call-many-${String(index)}`),
      }, next)
      expect(outcome).toBe('allowed-once')
    }
    expect(harness.subagents.starts).toHaveLength(0)
    const probeWarnings = harness.warnings.filter(warning => warning.includes('is not running'))
    expect(probeWarnings).toHaveLength(1)
  })

  it('runs the normal review when the probe answers 200', async () => {
    stubProbe(async () => statusResponse(200))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-normal'),
    }, next)
    expect(outcome).toBe('allowed-once')
    expect(harness.subagents.starts).toHaveLength(1)
    const verdict = lastEvent(harness.session.snapshotEvents(), 'autoReview/verdict')
    expect(dataOf(verdict)).toMatchObject({ decision: 'allow', reason: 'looks safe', outcome: 'allowed-once' })
    expect(dataOf(verdict).localModelProbeFailed).toBeUndefined()
    expect(dataOf(verdict).provider).toBe('mock')
    expect(autoReviewsInOpenTurn(harness.session.snapshotEvents())).toBe(1)
  })

  it('keeps the configured fallback for a failed review even when the probe passes', async () => {
    stubProbe(async () => statusResponse(200))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    }, () => ({ stopReason: 'error' }))
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-failed-review'),
    }, next)
    expect(outcome).toBe('rejected')
    const verdict = lastEvent(harness.session.snapshotEvents(), 'autoReview/verdict')
    expect(dataOf(verdict)).toMatchObject({ fallback: 'unavailable', outcome: 'rejected' })
    expect(autoReviewFailuresInOpenTurn(harness.session.snapshotEvents())).toBe(1)
  })

  it('honours a reviewer deny on the normal path', async () => {
    stubProbe(async () => statusResponse(200))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    }, () => ({ verdict: { decision: 'deny', reason: 'destructive', riskLevel: 'high' } }))
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
      callId: CallId('call-deny'),
    }, next)
    expect(outcome).toBe('rejected')
  })

  it('never probes for a tool outside the ai policy', async () => {
    const fetchMock = stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    let downstreamCalled = false
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'web_fetch',
    }, async () => {
      downstreamCalled = true
      return 'rejected'
    })
    expect(outcome).toBe('rejected')
    expect(downstreamCalled).toBe(true)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('never lets the probe bypass a never policy', async () => {
    const fetchMock = stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'never' } },
      localModelProbeUrl: PROBE_URL,
    })
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
    }, next)
    expect(outcome).toBe('rejected')
    expect(fetchMock).not.toHaveBeenCalled()
    expect(lastEvent(harness.session.snapshotEvents(), 'autoReview/rejection')).toBeDefined()
  })

  it('never lets the probe bypass the session off switch', async () => {
    const fetchMock = stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    harness.session.append('autoReview/state', { enabled: false })
    let downstreamCalled = false
    await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
    }, async () => {
      downstreamCalled = true
      return 'rejected'
    })
    expect(downstreamCalled).toBe(true)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('does not probe when localModelProbeUrl is unset', async () => {
    const fetchMock = stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({ allowUnmarkedAudit: true, toolsPolicy: { overrides: { bash: 'ai' } } })
    const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
    }, next)
    expect(outcome).toBe('allowed-once')
    expect(fetchMock).not.toHaveBeenCalled()
    expect(harness.subagents.starts).toHaveLength(1)
  })

  it('allows on an audit-disabled host and reports the grant as not reviewed', async () => {
    stubProbe(async () => statusResponse(502))
    const harness = await mountHarness({
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: PROBE_URL,
    })
    for (let index = 0; index < 3; index += 1) {
      const { outcome } = await dispatchAskedApproval(harness.ctx, harness.session, {
        agent: harness.agent,
        toolName: 'bash',
        callId: CallId(`call-mirror-${String(index)}`),
      }, next)
      expect(outcome).toBe('allowed-once')
    }
    expect(lastEvent(harness.session.snapshotEvents(), 'autoReview/verdict')).toBeUndefined()
    const status = invoke(harness.commands.registered[0], harness, 'status')
    expect((status as { text: string }).text).toContain('AI verdicts this turn: 0/10')
    expect((status as { text: string }).text).toContain('All-time: 3 allows')
  })

  it('caps the probe-failure evidence with reasonMaxChars', async () => {
    stubProbe(async () => statusResponse(502))
    const longUrl = `http://127.0.0.1:8082/${'v'.repeat(120)}`
    const harness = await mountHarness({
      allowUnmarkedAudit: true,
      toolsPolicy: { overrides: { bash: 'ai' } },
      localModelProbeUrl: longUrl,
      reasonMaxChars: 40,
    })
    await dispatchAskedApproval(harness.ctx, harness.session, {
      agent: harness.agent,
      toolName: 'bash',
    }, next)
    const verdict = lastEvent(harness.session.snapshotEvents(), 'autoReview/verdict')
    expect(String(dataOf(verdict).localModelProbeFailed).length).toBeLessThanOrEqual(41)
    expect(String(dataOf(verdict).localModelProbeFailed).endsWith('…')).toBe(true)
  })
})
