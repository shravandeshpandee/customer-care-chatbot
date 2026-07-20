import { useEffect, useRef, useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/chat'

function generateTicketNumber() {
  return Math.random().toString(36).slice(2, 8).toUpperCase()
}

function generateUserId() {
  return 'web_' + Math.random().toString(36).slice(2, 10)
}

function ConfidenceMeter({ confidence }) {
  if (confidence === undefined || confidence === null) return null

  const totalTicks = 5
  const filled = Math.round(confidence * totalTicks)

  return (
    <span className="stub__meter">
      <span className="stub__ticks" aria-hidden="true">
        {Array.from({ length: totalTicks }).map((_, i) => (
          <span
            key={i}
            className={`stub__tick${i < filled ? ' stub__tick--filled' : ''}`}
          />
        ))}
      </span>
      {Math.round(confidence * 100)}%
    </span>
  )
}

function SourcesDisclosure({ sources }) {
  const [open, setOpen] = useState(false)

  if (!sources || sources.length === 0) return null

  return (
    <div>
      <button
        type="button"
        className="stub__sources-toggle"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
      >
        {open ? 'hide' : 'view'} sources ({sources.length})
      </button>
      {open && (
        <div className="stub__sources">
          {sources.map((doc, i) => (
            <div className="source" key={i}>
              <span className="source__badge">{doc.source}</span>
              {doc.text}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function AssistantStub({ intent, confidence, sources }) {
  const unresolved = intent === 'unknown' || intent === 'cancelled'

  return (
    <div className="stub">
      <div className="stub__row">
        <span className={`stub__tag${unresolved ? ' stub__tag--unresolved' : ''}`}>
          {intent ? intent.replace(/_/g, ' ') : 'unresolved'}
        </span>
        <ConfidenceMeter confidence={confidence} />
      </div>
      <SourcesDisclosure sources={sources} />
    </div>
  )
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const ticketNumber = useRef(generateTicketNumber())
  const userId = useRef(generateUserId())
  const tapeRef = useRef(null)

  useEffect(() => {
    if (tapeRef.current) {
      tapeRef.current.scrollTop = tapeRef.current.scrollHeight
    }
  }, [messages, loading])

  async function sendMessage() {
    const query = input.trim()
    if (!query || loading) return

    setInput('')
    setError(null)
    setMessages((prev) => [...prev, { role: 'user', text: query }])
    setLoading(true)

    try {
      const res = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: userId.current, query }),
      })

      if (!res.ok) {
        throw new Error(`Server responded with ${res.status}`)
      }

      const data = await res.json()

      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: data.response,
          intent: data.intent,
          confidence: data.confidence,
          sources: data.sources,
        },
      ])
    } catch (err) {
      setError(
        'Could not reach the support desk. Confirm the backend is running at ' +
          API_URL +
          '.'
      )
    } finally {
      setLoading(false)
    }
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="app">
      <div className="receipt">
        <header className="letterhead">
          <p className="letterhead__title">SUPPORT DESK</p>
          <div className="letterhead__meta">
            <span>TICKET NO. {ticketNumber.current}</span>
            <span className="letterhead__status">
              <span className="letterhead__dot" />
              online
            </span>
          </div>
        </header>

        <div className="tape" ref={tapeRef}>
          {messages.length === 0 && (
            <p className="tape__empty">
              Ready to help. Describe your issue below —
              orders, refunds, deliveries, account access, and more.
            </p>
          )}

          {error && <div className="error-banner">{error}</div>}

          {messages.map((m, i) => (
            <div className="entry" key={i}>
              {m.role === 'user' ? (
                <div className="line line--user">
                  <span className="line__label">customer</span>
                  <span className="line__text">{m.text}</span>
                </div>
              ) : (
                <>
                  <div className="line">
                    <span className="line__label">support desk</span>
                    <span className="line__text">{m.text}</span>
                  </div>
                  <AssistantStub
                    intent={m.intent}
                    confidence={m.confidence}
                    sources={m.sources}
                  />
                </>
              )}
              {m.role === 'assistant' && i < messages.length - 1 && (
                <div className="perforation" />
              )}
            </div>
          ))}

          {loading && <p className="printing">printing response</p>}
        </div>

        <div className="composer">
          <textarea
            className="composer__input"
            rows={1}
            placeholder="Describe your issue..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <button
            type="button"
            className="composer__button"
            onClick={sendMessage}
            disabled={loading || !input.trim()}
          >
            Send
          </button>
        </div>
      </div>
    </div>
  )
}