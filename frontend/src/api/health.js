import { ApiConfigurationError, getApiBaseUrl, requestJson } from './client.js';

export { ApiConfigurationError, getApiBaseUrl };

export async function fetchHealthStatus({ signal, timeoutMs = 8000 } = {}) {
  const payload = await requestJson('/health', { method: 'GET', signal, timeoutMs });
  if (!payload || payload.status !== 'ok') {
    throw new Error('Backend health check did not report a healthy status.');
  }
  return payload;
}
