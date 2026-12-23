// SPDX-License-Identifier: Apache-2.0
// Adapted for Life Arena from the Harbor fork's bun-llm-timeout.mjs.
// Bun has its own 300s idle cutoff. Apply the evaluation budget only to
// model API calls, including non-streaming requests without SSE heartbeats.
const seconds = Number(process.env.LLM_CLIENT_TIMEOUT_SEC);
if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 2147483.647) {
  throw new Error('Invalid LLM_CLIENT_TIMEOUT_SEC for Bun HTTP transport');
}
const ms = Math.ceil(seconds * 1000);
const origins = new Set(
  ['ANTHROPIC_BASE_URL', 'BASE_URL', 'OPENAI_BASE_URL']
    .map(k => process.env[k]).filter(Boolean).map(url => new URL(url).origin),
);
// Do not preload this model transport adapter in tool-spawned Bun processes.
if (process.env.HARBOR_ORIGINAL_BUN_OPTIONS) {
  process.env.BUN_OPTIONS = process.env.HARBOR_ORIGINAL_BUN_OPTIONS;
} else {
  delete process.env.BUN_OPTIONS;
}
delete process.env.HARBOR_ORIGINAL_BUN_OPTIONS;
const nativeFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (input, init) => {
  const url = new URL(input instanceof Request ? input.url : String(input));
  if (!origins.has(url.origin) || !/\/(messages|chat\/completions|responses)$/.test(url.pathname)) {
    return nativeFetch(input, init);
  }
  const abort = new AbortController();
  const callerSignal = init?.signal ?? (input instanceof Request ? input.signal : undefined);
  const signal = callerSignal ? AbortSignal.any([callerSignal, abort.signal]) : abort.signal;
  let timer, finished = false, controller, reader;
  const finish = () => { finished = true; clearTimeout(timer); };
  const arm = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (finished) return;
      finish();
      const error = new DOMException(`LLM client idle timeout after ${ms}ms`, 'TimeoutError');
      abort.abort(error);
      if (controller) controller.error(error);
      reader?.cancel(error).catch(() => {});
    }, ms);
    timer.unref?.();
  };
  arm();
  try {
    // Bun's timeout:false disables its built-in 300s idle cutoff. Our timer and
    // the caller's AbortSignal remain active for both headers and body reads.
    const response = await nativeFetch(input, { ...init, timeout: false, signal });
    if (finished) { await response.body?.cancel(); throw abort.signal.reason; }
    if (!response.body) { finish(); return response; }
    reader = response.body.getReader();
    const body = new ReadableStream({
      start(c) { controller = c; arm(); },
      async pull(c) {
        try {
          const next = await reader.read();
          if (finished) return;
          if (next.done) { finish(); c.close(); }
          else { arm(); c.enqueue(next.value); }
        } catch (error) {
          if (!finished) { finish(); c.error(error); }
        }
      },
      cancel(reason) { finish(); abort.abort(reason); return reader.cancel(reason); },
    });
    const wrapped = new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers });
    Object.defineProperties(wrapped, {
      url: { value: response.url }, redirected: { value: response.redirected }, type: { value: response.type },
    });
    return wrapped;
  } catch (error) {
    finish();
    throw error;
  }
};
