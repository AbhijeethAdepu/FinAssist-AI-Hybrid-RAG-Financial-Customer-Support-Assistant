import ReactMarkdown from 'react-markdown'
import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '')

const SUGGESTED_QUESTIONS = [
  'What is the over-limit fee for a credit card?',
  'What happens if I withdraw my fixed deposit early?',
  'How long does a UPI refund take?',
  'What documents are required for Video KYC?',
]

function App() {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const messagesEndRef = useRef(null)
  const requestInProgress = useRef(false)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth',
    })
  }, [messages, loading])

  async function sendMessage(text = question) {
    const userQuestion = text.trim()

    if (requestInProgress.current) return

    if (userQuestion.length < 3) {
      setError('Please enter a question with at least 3 characters.')
      return
    }

    if (userQuestion.length > 1000) {
      setError('Please keep your question within 1000 characters.')
      return
    }

    requestInProgress.current = true

    const conversationHistory = messages.slice(-6).map(
      ({ role, content }) => ({
        role,
        content: content.slice(0, 2000),
      }),
    )

    setQuestion('')
    setError('')
    setLoading(true)

    setMessages((previous) => [
      ...previous,
      {
        role: 'user',
        content: userQuestion,
      },
    ])

    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: userQuestion,
          conversation_history: conversationHistory,
        }),
      })

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}))

        if (response.status === 503) {
          throw new Error(
            'The knowledge base is temporarily unavailable. Please try again shortly.',
          )
        }

        if (response.status === 429) {
          throw new Error(
            'Too many requests. Please wait and try again.',
          )
        }

        const detail = errorData.detail

        const errorMessage =
          typeof detail === 'string'
            ? detail
            : Array.isArray(detail)
              ? detail.map((item) => item.msg).join('. ')
              : `Request failed (${response.status})`

        throw new Error(errorMessage)
      }

      const data = await response.json()

      if (typeof data.answer !== 'string' || !data.answer.trim()) {
        throw new Error('The assistant returned an empty response.')
      }

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
          grounding: data.grounding,
          retrieval: data.retrieval,
        },
      ])
    } catch (err) {
      // Remove the unsuccessful question from conversation history.
      setMessages((previous) => previous.slice(0, -1))

      // Restore the question so the customer can retry.
      setQuestion(userQuestion)

      setError(
        err instanceof TypeError
          ? 'Unable to connect to FinAssist. Please try again shortly.'
          : err.message || 'Something went wrong. Please try again.',
      )
    } finally {
      requestInProgress.current = false
      setLoading(false)
    }
  }

  function handleSubmit(event) {
    event.preventDefault()
    sendMessage()
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">F</div>

          <div>
            <h1>FinAssist AI</h1>
            <span>Financial support assistant</span>
          </div>
        </div>

        <div className="status">
          Document-based assistant
        </div>
      </header>

      <main className="chat-layout">
        <section className="welcome-section">
          <div className="eyebrow">
            FINBASE CUSTOMER SUPPORT
          </div>

          <h2>
            Financial questions,
            <br />
            <span>clear answers.</span>
          </h2>

          <p>
            Ask questions about FinBase products, policies,
            payments, accounts, and security. Answers are
            grounded in the provided knowledge base.
          </p>
        </section>

        <section className="chat-panel">
          <div className="chat-heading">
            <div>
              <h3>Ask FinAssist</h3>
              <p>
                Get answers with supporting document references.
              </p>
            </div>

            <span className="secure-label">AI ASSISTANT</span>
          </div>

          <div className="messages">
            {messages.length === 0 && (
              <div className="empty-state">
                <div className="assistant-avatar">F</div>

                <h3>How can I help you today?</h3>

                <p>
                  Choose a question below or type your own question.
                </p>

                <div className="suggestions">
                  {SUGGESTED_QUESTIONS.map((item) => (
                    <button
                      className="suggestion"
                      key={item}
                      onClick={() => sendMessage(item)}
                      disabled={loading}
                      type="button"
                    >
                      {item}
                      <span>↗</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((message, index) => (
              <article
                className={`message-row ${message.role}`}
                key={`${message.role}-${index}`}
              >
                {message.role === 'assistant' && (
                  <div className="message-avatar">F</div>
                )}

                <div className="message-content">
                  <div className="message-label">
                    {message.role === 'user'
                      ? 'You'
                      : 'FinAssist AI'}
                  </div>

                  <div className="message-bubble">
                    {message.role === 'assistant' ? (
                      <ReactMarkdown>{message.content}</ReactMarkdown>) :
                       (message.content)}
                  </div>

                  {message.role === 'assistant' &&
                    message.sources?.length > 0 && (
                      <details className="sources">
                        <summary>
                          View sources ({message.sources.length})
                        </summary>

                        <div className="source-list">
                          {message.sources.map((source) => (
                            <div
                              className="source-card"
                              key={source.citation_id}
                            >
                              <div className="source-title">
                                <span className="citation-tag">
                                  {source.citation_id}
                                </span>

                                {source.source}
                              </div>

                              <div className="source-meta">
                                {source.content_type} · Page{' '}
                                {source.page_start ?? 'N/A'}

                                {source.page_end &&
                                source.page_end !== source.page_start
                                  ? `–${source.page_end}`
                                  : ''}
                              </div>

                              {source.document_code && (
                                <div className="source-code">
                                  {source.document_code}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </details>
                    )}

                  {message.role === 'assistant' &&
                    message.grounding && (
                      <div
                        className={`grounding-status ${
                          message.grounding.is_valid &&
                          !message.grounding.is_abstention
                            ? 'valid'
                            : 'warning'
                        }`}
                      >
                        <span>
                          {message.grounding.is_abstention
                            ? 'Insufficient evidence'
                            : message.grounding.is_valid
                              ? '✓ Citation references validated'
                              : '⚠ Citation validation needs review'}
                        </span>
                      </div>
                    )}
                </div>
              </article>
            ))}

            {loading && (
              <div className="message-row assistant">
                <div className="message-avatar">F</div>

                <div className="message-content">
                  <div className="message-label">
                    FinAssist AI
                  </div>

                  <div className="message-bubble typing">
                    <span />
                    <span />
                    <span />

                    <small>Searching knowledge base...</small>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

          <form className="composer" onSubmit={handleSubmit}>
            <input
              type="text"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="Ask about payments, cards, loans, KYC..."
              maxLength={1000}
              disabled={loading}
              aria-label="Your question"
            />

            <button
              type="submit"
              disabled={loading || question.trim().length < 3}
            >
              {loading ? 'Sending...' : 'Send'}
              <span>➤</span>
            </button>
          </form>

          <div className="disclaimer">
            FinAssist AI answers based on the available FinBase
            documents. Verify important financial decisions
            with official support.
          </div>
        </section>
      </main>

      <footer className="footer">
        FinAssist AI <span>·</span> Hybrid Retrieval-Augmented
        Generation
      </footer>
    </div>
  )
}

export default App
