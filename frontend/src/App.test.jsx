import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('./api/health.js', () => ({
  fetchHealthStatus: vi.fn(),
  getApiBaseUrl: vi.fn(() => 'http://127.0.0.1:8000'),
}));

vi.mock('./api/chat.js', () => ({
  askQuestion: vi.fn(),
}));

vi.mock('./api/client.js', () => ({
  ApiConfigurationError: class ApiConfigurationError extends Error { constructor(m){ super(m); this.name='ApiConfigurationError'; } },
}));

import App from './App.jsx';
import { fetchHealthStatus } from './api/health.js';
import { askQuestion } from './api/chat.js';

const okHealth = { status: 'ok', service: 'FinBase AI Customer Support Assistant API', version: '0.1.0', environment: 'development', message: 'FinBase backend is running.' };

function answerResponse(overrides = {}) {
  return {
    question: 'Q',
    answer: 'Grounded answer.',
    answer_status: 'answered',
    evidence_status: 'clean_evidence',
    citations: [
      { chunk_id: 'c1', source: 'sample_1.pdf', page_number: 11, section: 'FAQ', policy_reference: 'POL-1', citation: 'sample_1.pdf, page 11', quote: 'Quoted evidence' }
    ],
    has_conflicting_evidence: false,
    has_quality_warnings: false,
    abstained: false,
    disclaimer: 'Disclaimer',
    provider: 'fake',
    model: 'fake-model',
    retrieval: null,
    ...overrides,
  };
}

describe('FinBase frontend', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    fetchHealthStatus.mockResolvedValue(okHealth);
  });

  it('renders welcome screen and suggested questions', async () => {
    render(<App />);
    expect(await screen.findByText(/Your FinBase support, powered by trusted information/i)).toBeInTheDocument();
    expect(screen.getByText(/Senior citizen FD rate/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Ask FinBase/i })).toBeDisabled();
  });

  it('shows backend connected status', async () => {
    render(<App />);
    expect(await screen.findByText(/Backend connected/i)).toBeInTheDocument();
  });

  it('submits question and renders successful answer with citation', async () => {
    askQuestion.mockResolvedValue(answerResponse());
    render(<App />);
    const input = screen.getByLabelText(/Ask a FinBase policy question/i);
    await userEvent.type(input, 'What is FD rate?');
    await userEvent.click(screen.getByRole('button', { name: /Ask FinBase/i }));

    expect(await screen.findByText('Grounded answer.')).toBeInTheDocument();
    expect(screen.getAllByText(/Supported answer/i).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/sample_1.pdf/i).length).toBeGreaterThan(0);
    // citation 1 is expanded by default; quote should be visible
    expect(screen.getByText(/Quoted evidence/i)).toBeInTheDocument();
    expect(screen.getByText(/PDF viewer\/download is not enabled/i)).toBeInTheDocument();
  });

  it('renders abstention response', async () => {
    askQuestion.mockResolvedValue(answerResponse({
      answer: 'I can’t confirm this from the available FinBase policy documents.',
      answer_status: 'unsupported_question',
      evidence_status: 'no_relevant_evidence',
      citations: [],
      abstained: true,
    }));
    render(<App />);
    const input = screen.getByLabelText(/Ask a FinBase policy question/i);
    await userEvent.type(input, 'CEO salary?');
    await userEvent.click(screen.getByRole('button', { name: /Ask FinBase/i }));
    expect((await screen.findAllByText(/Unsupported question/i)).length).toBeGreaterThan(0);
    expect(screen.getByText(/No relevant FinBase policy evidence was found for this question/i)).toBeInTheDocument();
    expect(screen.getByText(/No citations were returned/i)).toBeInTheDocument();
  });

  it('renders backend/provider error and retry', async () => {
    askQuestion.mockRejectedValueOnce(new Error('The answer provider is unavailable or returned an invalid response.'));
    askQuestion.mockResolvedValueOnce(answerResponse({ answer: 'Recovered answer.' }));
    render(<App />);
    const input = screen.getByLabelText(/Ask a FinBase policy question/i);
    await userEvent.type(input, 'Test question');
    await userEvent.click(screen.getByRole('button', { name: /Ask FinBase/i }));
    expect(await screen.findByText(/Couldn’t get an answer/i)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /Retry/i }));
    expect(await screen.findByText('Recovered answer.')).toBeInTheDocument();
  });

  it('shows loading state while waiting', async () => {
    let resolve;
    askQuestion.mockReturnValue(new Promise((r) => { resolve = r; }));
    render(<App />);
    const input = screen.getByLabelText(/Ask a FinBase policy question/i);
    await userEvent.type(input, 'Slow question');
    await userEvent.click(screen.getByRole('button', { name: /Ask FinBase/i }));
    expect(await screen.findByText(/Checking FinBase policy evidence/i)).toBeInTheDocument();
    resolve(answerResponse({ answer: 'Done.' }));
    expect(await screen.findByText('Done.')).toBeInTheDocument();
  });

  it('blocks empty submit', async () => {
    render(<App />);
    const btn = screen.getByRole('button', { name: /Ask FinBase/i });
    expect(btn).toBeDisabled();
  });

  it('renders conflicting evidence and quality warnings', async () => {
    askQuestion.mockResolvedValue(answerResponse({
      answer: 'Conflicting timelines exist.',
      answer_status: 'conflicting_evidence',
      evidence_status: 'conflicting',
      citations: [
        { chunk_id: 'c1', source: 'sample_2.pdf', page_number: 7, section: 'UPI', policy_reference: 'POL-UPI', citation: 'sample_2.pdf, page 7', quote: 'T+1' },
        { chunk_id: 'c2', source: 'sample_2.pdf', page_number: 9, section: 'UPI', policy_reference: 'POL-UPI', citation: 'sample_2.pdf, page 9', quote: 'T+5' },
      ],
      has_conflicting_evidence: true,
      has_quality_warnings: true,
      abstained: true,
    }));
    render(<App />);
    const input = screen.getByLabelText(/Ask a FinBase policy question/i);
    await userEvent.type(input, 'When will refund come?');
    await userEvent.click(screen.getByRole('button', { name: /Ask FinBase/i }));
    expect((await screen.findAllByText(/Conflicting evidence/i)).length).toBeGreaterThan(0);
    expect(screen.getByText(/Conflict detected/i)).toBeInTheDocument();
    expect(screen.getByText(/Data quality note/i)).toBeInTheDocument();
    expect(screen.getByText(/T\+1/)).toBeInTheDocument();
  });

  it('uses configured API base URL for health check', async () => {
    render(<App />);
    await screen.findByText(/Backend connected/i);
    expect(fetchHealthStatus).toHaveBeenCalled();
  });
});
