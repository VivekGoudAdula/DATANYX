import React, { useState } from 'react'
import axios from 'axios'

// Presets and structured output removed — Research Dashboard now shows only Input and Output

export default function GenAIChat() {
  const [query, setQuery] = useState('')
  const [resp, setResp] = useState(null)
  const [loading, setLoading] = useState(false)
  

  async function send() {
    const text = query
    if (!text || text.trim().length === 0) return
    setLoading(true)
    setResp(null)
    try {
      const res = await axios.post('/api/genai', { query: text })
      const data = res.data || {}
      setResp(data)
    } catch (e) {
      console.error('GenAI error', e)
      setResp({ error: 'Request failed' })
    } finally {
      setLoading(false)
    }
  }

  // structured rendering removed — Research Dashboard shows output as plain text only

  return (
    <div style={{ display: 'flex', gap: 12 }}>
      <div style={{ flex: 1 }}>
        <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
          {/* Presets and structured JSON removed — only input and output remain */}
        </div>

        <textarea rows={4} style={{ width: '100%', fontFamily: 'system-ui' }} value={query} onChange={e => setQuery(e.target.value)} placeholder={'Ask a research question or pick a preset.'} />
        <div style={{ marginTop: 8, display: 'flex', gap: 8 }}>
          <button className="btn" onClick={send} disabled={loading}>{loading ? 'Thinking...' : 'Ask AI'}</button>
          <button className="btn" onClick={() => { setQuery(''); setResp(null); setPreset(null); }}>Clear</button>
        </div>
      </div>

      <div style={{ width: 560 }}>
        <div className="card" style={{ maxHeight: 560, overflow: 'auto' }}>
          <h4>AI Response</h4>
          {resp ? (
            resp.error ? (
              <div style={{ color: 'crimson' }}>{resp.error}</div>
            ) : (
              <div>
                <pre style={{ whiteSpace: 'pre-wrap' }}>{(resp.response) || resp.raw || JSON.stringify(resp, null, 2)}</pre>
              </div>
            )
          ) : (
            <p className="muted">Ask a research-focused question or use a preset to get structured suggestions useful for follow-up experiments and analyses.</p>
          )}
        </div>
      </div>
    </div>
  )
}
