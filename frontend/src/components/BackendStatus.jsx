import { useEffect, useState } from 'react'
import { fetchHealthStatus, getApiBaseUrl } from '../api/health.js'
import './BackendStatus.css'

const STATUS_LABELS = {
  loading: 'Checking…',
  success: 'Connected',
  error: 'Unavailable',
}

function BackendStatus() {
  const [attempt, setAttempt] = useState(0)
  const [state, setState] = useState({ status: 'loading' })
  const apiBaseUrl = getApiBaseUrl()

  useEffect(() => {
    const controller = new AbortController()

    fetchHealthStatus({ signal: controller.signal })
      .then((data) => {
        setState({ status: 'success', data })
      })
      .catch((error) => {
        if (controller.signal.aborted) {
          return
        }
        setState({
          status: 'error',
          message:
            error instanceof Error
              ? error.message
              : 'An unexpected error occurred while contacting the backend.',
        })
      })

    return () => controller.abort()
  }, [attempt])

  const handleRetry = () => {
    setState({ status: 'loading' })
    setAttempt((currentAttempt) => currentAttempt + 1)
  }

  return (
    <section className="status-card" aria-labelledby="backend-status-title">
      <header className="status-card__header">
        <h2 id="backend-status-title" className="status-card__title">
          Backend connection
        </h2>
        <span
          className={`status-badge status-badge--${state.status}`}
          role="status"
        >
          <span className="status-dot" aria-hidden="true" />
          {STATUS_LABELS[state.status]}
        </span>
      </header>

      <div className="status-card__body" aria-live="polite">
        {state.status === 'loading' && (
          <p>
            Contacting the FinBase API at{' '}
            <code className="status-card__endpoint">
              {apiBaseUrl ? `${apiBaseUrl}/health` : 'VITE_API_BASE_URL'}
            </code>
            …
          </p>
        )}

        {state.status === 'success' && (
          <>
            <p>{state.data.message}</p>
            <dl className="status-details">
              <div>
                <dt>Service</dt>
                <dd>{state.data.service}</dd>
              </div>
              <div>
                <dt>Version</dt>
                <dd>{state.data.version}</dd>
              </div>
              <div>
                <dt>Environment</dt>
                <dd>{state.data.environment}</dd>
              </div>
              <div>
                <dt>Endpoint</dt>
                <dd>
                  <code>{apiBaseUrl}/health</code>
                </dd>
              </div>
            </dl>
          </>
        )}

        {state.status === 'error' && (
          <>
            <p className="status-error" role="alert">
              {state.message}
            </p>
            <button
              type="button"
              className="retry-button"
              onClick={handleRetry}
            >
              Retry connection
            </button>
          </>
        )}
      </div>
    </section>
  )
}

export default BackendStatus
