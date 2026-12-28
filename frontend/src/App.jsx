import { useEffect, useMemo, useRef, useState } from 'react';
import { askQuestion } from './api/chat.js';
import { ApiConfigurationError } from './api/client.js';
import { fetchHealthStatus, getApiBaseUrl } from './api/health.js';
import './App.css';

const CATEGORIES = [
  { id: 'all', label: 'All topics', hint: 'Browse common support questions', filter: null },
  { id: 'fixed_deposits_wealth', label: 'Fixed Deposits & Wealth', hint: 'Rates, tenure, premature withdrawal', filter: { category: 'fixed_deposits_wealth' } },
  { id: 'payments_upi', label: 'Payments & UPI', hint: 'Transfers, failures, limits', filter: { category: 'payments_upi' } },
  { id: 'credit_cards', label: 'Credit Cards', hint: 'Fees, limits, card services', filter: { category: 'credit_cards' } },
  { id: 'savings_banking', label: 'Savings & Banking', hint: 'Accounts, balances, charges', filter: { category: 'savings_banking' } },
  { id: 'personal_loans', label: 'Personal Loans', hint: 'Eligibility, foreclosure, EMI', filter: { category: 'personal_loans' } },
  { id: 'kyc_security', label: 'KYC & Security', hint: 'Verification, documents, safety', filter: { category: 'kyc_security' } },
];

const SUGGESTED = [
  { label: 'Senior citizen FD rate', question: 'What is the senior citizen FD interest rate for a 1-year deposit?', category: 'fixed_deposits_wealth' },
  { label: 'Failed UPI payment', question: 'What happens if my UPI payment fails but money is debited?', category: 'payments_upi' },
  { label: 'Video KYC documents', question: 'What documents are required for Video KYC verification?', category: 'kyc_security' },
  { label: 'Loan foreclosure charges', question: 'What are the personal loan foreclosure charges?', category: 'personal_loans' },
  { label: 'Savings minimum balance', question: 'What is the minimum balance for a FinBase Digital Savings Account?', category: 'savings_banking' },
  { label: 'Luxe card forex markup', question: 'What is the foreign currency markup on the FinBase Luxe Credit Card?', category: 'credit_cards' },
];

const STATUS_META = {
  answered: { label: 'Supported answer', tone: 'good' },
  partially_answered: { label: 'Partially supported', tone: 'warn' },
  conflicting_evidence: { label: 'Conflicting evidence', tone: 'danger' },
  insufficient_evidence: { label: 'Insufficient evidence', tone: 'warn' },
  unsupported_question: { label: 'Unsupported question', tone: 'warn' },
  provider_unavailable: { label: 'Service unavailable', tone: 'danger' },
};

function formatStatus(status) {
  return STATUS_META[status] || { label: status || 'Unknown', tone: 'neutral' };
}

function statusMessage(resp) {
  const s = resp?.answer_status;
  if (s === 'conflicting_evidence') return 'The available FinBase documents contain inconsistent information. Review the cited evidence below before taking action.';
  if (s === 'insufficient_evidence') return 'The retrieved documents do not provide enough reliable information to fully verify this answer.';
  if (s === 'unsupported_question') return 'No relevant FinBase policy evidence was found for this question.';
  if (s === 'provider_unavailable') return 'The answer service is unavailable right now. You can retry in a moment.';
  if (s === 'partially_answered') return 'Part of this answer is supported, but some details could not be fully verified from the available evidence.';
  return 'Answer grounded in retrieved FinBase policy evidence.';
}

function CitationCard({ citation, index }) {
  const [open, setOpen] = useState(index === 0);
  return (
    <div className="citation">
      <button type="button" className="citation__toggle" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span className="citation__title">
          <span className="citation__index">Source {index + 1}</span>
          <span className="citation__name">{citation.source}</span>
          <span className="citation__meta">Page {citation.page_number}{citation.section ? ` · ${citation.section}` : ''}</span>
        </span>
        <span className="citation__chevron" aria-hidden="true">{open ? '−' : '+'}</span>
      </button>
      {open && (
        <div className="citation__body">
          <dl className="citation__details">
            <div><dt>Source</dt><dd>{citation.source}</dd></div>
            <div><dt>Page</dt><dd>{citation.page_number}</dd></div>
            <div><dt>Section</dt><dd>{citation.section || 'Not available in metadata'}</dd></div>
            <div><dt>Policy ref</dt><dd>{citation.policy_reference || 'Not available in metadata'}</dd></div>
          </dl>
          {citation.quote && <blockquote className="citation__quote">“{citation.quote}”</blockquote>}
          <p className="citation__note">Citation metadata shown from retrieved evidence. PDF viewer/download is not enabled in this phase.</p>
        </div>
      )}
    </div>
  );
}

function AnswerCard({ item, onRetry }) {
  const meta = formatStatus(item.response?.answer_status);
  const resp = item.response;
  const isError = item.status === 'error';
  return (
    <article className={`answer-card ${isError ? 'answer-card--error' : ''}`}>
      <div className="answer-card__top">
        <div>
          <p className="answer-card__eyebrow">Your question</p>
          <h3 className="answer-card__question">{item.question}</h3>
        </div>
        {!isError && <span className={`pill pill--${meta.tone}`}>{meta.label}</span>}
      </div>

      {item.status === 'loading' && (
        <div className="loading" role="status" aria-live="polite">
          <span className="loading__spinner" aria-hidden="true" />
          <div>
            <p className="loading__title">Checking FinBase policy evidence…</p>
            <p className="loading__text">Retrieving relevant document chunks and generating a grounded answer.</p>
          </div>
        </div>
      )}

      {isError && (
        <div className="error-state" role="alert">
          <p className="error-state__title">Couldn’t get an answer</p>
          <p className="error-state__text">{item.error}</p>
          <button type="button" className="btn btn--secondary" onClick={() => onRetry(item)}>Retry</button>
        </div>
      )}

      {item.status === 'done' && resp && (
        <>
          <div className={`notice notice--${meta.tone}`} role="status" aria-live="polite">
            <strong>{meta.label}.</strong> {statusMessage(resp)}
          </div>

          <div className="answer-card__answer">
            {String(resp.answer || '').split(/\n+/).filter(Boolean).map((para, i) => <p key={i}>{para}</p>)}
          </div>

          <div className="answer-card__flags">
            {resp.has_conflicting_evidence && <span className="flag flag--danger">Conflict detected</span>}
            {resp.has_quality_warnings && <span className="flag flag--warn">Quality warning</span>}
            {resp.abstained && <span className="flag flag--warn">Abstained / not fully verified</span>}
            {resp.evidence_status && resp.evidence_status !== 'unknown' && <span className="flag">Evidence: {resp.evidence_status.replaceAll('_', ' ')}</span>}
          </div>

          {resp.has_quality_warnings && (
            <div className="warning-box">
              <p><strong>Data quality note:</strong> Some supporting evidence may include extraction issues (for example truncated amounts, ambiguous tables, currency glyph encoding, or suspicious page text). Exact figures should be verified against the official document.</p>
            </div>
          )}

          {resp.disclaimer && <p className="disclaimer">{resp.disclaimer}</p>}

          <div className="citations">
            <div className="citations__header">
              <h4>Supporting citations</h4>
              <span className="citations__count">{resp.citations?.length || 0} source{(resp.citations?.length || 0) === 1 ? '' : 's'}</span>
            </div>
            {(resp.citations || []).length === 0 ? (
              <p className="citations__empty">No citations were returned for this response.</p>
            ) : (
              <div className="citations__list">
                {resp.citations.map((c, i) => <CitationCard key={`${c.chunk_id}-${i}`} citation={c} index={i} />)}
              </div>
            )}
          </div>
        </>
      )}
    </article>
  );
}

function App() {
  const [question, setQuestion] = useState('');
  const [items, setItems] = useState([]);
  const [busy, setBusy] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [backend, setBackend] = useState({ status: 'loading', data: null, error: null });
  const [composerError, setComposerError] = useState('');
  const abortRef = useRef(null);
  const listRef = useRef(null);
  const apiBaseUrl = getApiBaseUrl();

  useEffect(() => {
    const controller = new AbortController();
    fetchHealthStatus({ signal: controller.signal })
      .then((data) => setBackend({ status: 'ok', data, error: null }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        setBackend({ status: 'error', data: null, error: err instanceof Error ? err.message : 'Backend unavailable.' });
      });
    return () => controller.abort();
  }, []);

  const visibleSuggestions = useMemo(() => {
    if (selectedCategory === 'all') return SUGGESTED;
    return SUGGESTED.filter((s) => s.category === selectedCategory);
  }, [selectedCategory]);

  const scrollToBottom = () => {
    requestAnimationFrame(() => {
      const el = listRef.current;
      if (el && typeof el.scrollIntoView === 'function') {
        el.scrollIntoView({ behavior: 'smooth', block: 'end' });
      }
    });
  };

  const submitQuestion = async (raw) => {
    const text = String(raw || '').trim();
    if (!text) { setComposerError('Please enter a question.'); return; }
    if (busy) return;
    setComposerError('');
    setBusy(true);
    const localId = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    const entry = { id: localId, question: text, status: 'loading', response: null, error: null };
    setItems((prev) => [...prev, entry]);
    setQuestion('');
    scrollToBottom();

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await askQuestion({ question: text, signal: controller.signal });
      setItems((prev) => prev.map((it) => it.id === localId ? { ...it, status: 'done', response } : it));
    } catch (err) {
      if (err?.name === 'AbortError') return;
      const message = err instanceof ApiConfigurationError
        ? err.message
        : (err instanceof Error ? err.message : 'Something went wrong while contacting the backend.');
      setItems((prev) => prev.map((it) => it.id === localId ? { ...it, status: 'error', error: message } : it));
    } finally {
      setBusy(false);
      abortRef.current = null;
      scrollToBottom();
    }
  };

  const onSubmit = (e) => { e.preventDefault(); submitQuestion(question); };
  const onKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitQuestion(question);
    }
  };

  const newConversation = () => {
    abortRef.current?.abort();
    setItems([]);
    setQuestion('');
    setComposerError('');
    setBusy(false);
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand__mark" aria-hidden="true">F</div>
          <div>
            <p className="brand__name">FinBase AI</p>
            <p className="brand__sub">Policy Support Assistant</p>
          </div>
        </div>

        <button type="button" className="btn btn--primary btn--full" onClick={newConversation}>New question</button>

        <div className="sidebar__section">
          <p className="sidebar__label">Support topics</p>
          <div className="topic-list">
            {CATEGORIES.map((cat) => (
              <button
                key={cat.id}
                type="button"
                className={`topic ${selectedCategory === cat.id ? 'topic--active' : ''}`}
                onClick={() => setSelectedCategory(cat.id)}
              >
                <span className="topic__label">{cat.label}</span>
                <span className="topic__hint">{cat.hint}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="sidebar__section sidebar__section--status">
          <p className="sidebar__label">System status</p>
          <div className={`status-pill status-pill--${backend.status === 'ok' ? 'ok' : backend.status === 'loading' ? 'loading' : 'error'}`}>
            <span className="status-pill__dot" aria-hidden="true" />
            <span>{backend.status === 'ok' ? 'Backend connected' : backend.status === 'loading' ? 'Checking backend…' : 'Backend unavailable'}</span>
          </div>
          <p className="sidebar__muted">
            {backend.status === 'ok' ? `${backend.data?.service || 'API'} · ${backend.data?.environment || ''}` : (backend.error || `API: ${apiBaseUrl || 'not configured'}`)}
          </p>
        </div>

        <div className="sidebar__footer">
          <p className="sidebar__label">About</p>
          <p className="sidebar__muted">Answers are generated from retrieved FinBase policy documents. Session questions are local to this browser tab only (no backend chat memory).</p>
        </div>
      </aside>

      <main className="main">
        <header className="main__header">
          <div>
            <p className="eyebrow">FinBase Customer Support</p>
            <h1>Your FinBase support, powered by trusted information.</h1>
            <p className="hero-sub">Ask questions about FinBase products, services, fees, policies and banking procedures. Every supported answer is backed by document references.</p>
          </div>
        </header>

        <section className="workspace">
          {items.length === 0 ? (
            <div className="welcome">
              <div className="welcome__card">
                <p className="welcome__label">Suggested questions</p>
                <h2>How can we help today?</h2>
                <p className="welcome__text">Choose a topic or ask your own question. FinBase AI searches policy evidence first and only answers when support is found.</p>
                <div className="suggestions">
                  {visibleSuggestions.map((s) => (
                    <button key={s.question} type="button" className="suggestion" onClick={() => submitQuestion(s.question)}>
                      <span className="suggestion__label">{s.label}</span>
                      <span className="suggestion__q">{s.question}</span>
                    </button>
                  ))}
                </div>
              </div>
              <div className="trust-grid">
                <div className="trust-item"><span className="trust-item__icon" aria-hidden="true">◈</span><div><p className="trust-item__title">Evidence-backed</p><p className="trust-item__text">Answers include source citations from FinBase policy documents.</p></div></div>
                <div className="trust-item"><span className="trust-item__icon" aria-hidden="true">◉</span><div><p className="trust-item__title">Safe abstention</p><p className="trust-item__text">If evidence is missing, conflicting, or uncertain, the assistant says so.</p></div></div>
                <div className="trust-item"><span className="trust-item__icon" aria-hidden="true">▣</span><div><p className="trust-item__title">No guesswork</p><p className="trust-item__text">No fabricated policy values, no hidden confidence scores.</p></div></div>
              </div>
            </div>
          ) : (
            <div className="answers" aria-live="polite">
              {items.map((item) => <AnswerCard key={item.id} item={item} onRetry={(it) => submitQuestion(it.question)} />)}
              <div ref={listRef} />
            </div>
          )}
        </section>

        <section className="composer-wrap">
          <form className="composer" onSubmit={onSubmit}>
            <label className="composer__label" htmlFor="question-input">Ask a FinBase policy question</label>
            <div className="composer__row">
              <textarea
                id="question-input"
                className="composer__input"
                rows={2}
                value={question}
                onChange={(e) => { setQuestion(e.target.value); if (composerError) setComposerError(''); }}
                onKeyDown={onKeyDown}
                placeholder="e.g. What happens if my UPI payment fails but money is debited?"
                aria-describedby="composer-help composer-error"
                disabled={busy}
              />
              <button type="submit" className="btn btn--primary composer__send" disabled={busy || !question.trim()}>
                {busy ? 'Checking…' : 'Ask FinBase'}
              </button>
            </div>
            <div className="composer__footer">
              <p id="composer-help" className="composer__help">Enter to send · Shift+Enter for a new line. Session history is local to this tab.</p>
              {composerError && <p id="composer-error" className="composer__error" role="alert">{composerError}</p>}
            </div>
          </form>
        </section>
      </main>
    </div>
  );
}

export default App;
