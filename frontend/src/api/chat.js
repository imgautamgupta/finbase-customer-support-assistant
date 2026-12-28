import { requestJson } from './client.js';

export async function askQuestion({ question, topK, signal }) {
  return requestJson('/api/chat/ask', {
    method: 'POST',
    body: { question, top_k: topK ?? null },
    signal,
    timeoutMs: 60000,
  });
}
