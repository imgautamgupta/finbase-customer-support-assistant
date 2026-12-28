const DEFAULT_TIMEOUT_MS = 20000;

export class ApiConfigurationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ApiConfigurationError';
  }
}

export class ApiRequestError extends Error {
  constructor(message, { status = null, details = null } = {}) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
    this.details = details;
  }
}

export function getApiBaseUrl() {
  const raw = import.meta.env.VITE_API_BASE_URL;
  return typeof raw === 'string' ? raw.trim().replace(/\/+$/, '') : '';
}

export async function requestJson(path, { method = 'GET', body, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  const baseUrl = getApiBaseUrl();
  if (!baseUrl) {
    throw new ApiConfigurationError(
      'VITE_API_BASE_URL is not configured. Copy frontend/.env.example to frontend/.env, then restart the Vite dev server.',
    );
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  const abortFromCaller = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener('abort', abortFromCaller, { once: true });
  }

  try {
    const response = await fetch(`${baseUrl}${path}`, {
      method,
      headers: {
        Accept: 'application/json',
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });

    let payload = null;
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      try { payload = await response.json(); } catch { payload = null; }
    } else {
      try { await response.text(); } catch { /* ignore */ }
    }

    if (!response.ok) {
      const detail = payload?.detail || `Request failed with HTTP ${response.status}.`;
      throw new ApiRequestError(detail, { status: response.status, details: payload });
    }
    return payload;
  } catch (error) {
    if (error.name === 'AbortError') {
      if (signal?.aborted) throw error;
      throw new ApiRequestError('The request timed out. Please try again.', { status: null });
    }
    if (error instanceof ApiConfigurationError || error instanceof ApiRequestError) throw error;
    if (error instanceof TypeError) {
      throw new ApiRequestError(
        `Could not reach the backend at ${baseUrl}. Make sure the API is running and CORS allows this frontend origin.`,
      );
    }
    throw new ApiRequestError('An unexpected error occurred while contacting the backend.');
  } finally {
    clearTimeout(timeoutId);
    if (signal) signal.removeEventListener('abort', abortFromCaller);
  }
}
