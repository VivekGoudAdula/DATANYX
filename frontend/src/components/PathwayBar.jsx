import React, { useState, useEffect } from 'react'
import axios from 'axios'
import Plot from 'react-plotly.js'

export default function PathwayBar() {
  const [scores, setScores] = useState(null)
  const [sampleId, setSampleId] = useState('')
  const [samples, setSamples] = useState([])
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    // fetch cohort sample ids for the dropdown
    let mounted = true
    async function fetchSamples() {
      try {
        const res = await axios.get('/api/pca')
        if (mounted && res.data && Array.isArray(res.data.samples)) setSamples(res.data.samples)
      } catch (e) {
        console.warn('Failed to load sample list', e)
      }
    }
    fetchSamples()
    return () => { mounted = false }
  }, [])

  async function fetchScores(useDemo = false, sid = null) {
    setLoading(true)
    try {
      let url = '/api/pathway'
      if (useDemo) url += '?demo=true'
      else if (sid) url += `?sample_id=${encodeURIComponent(sid)}`
      else if (sampleId) url += `?sample_id=${encodeURIComponent(sampleId)}`
      else throw new Error('Provide a sample or use demo')

      const res = await axios.get(url)
      setScores(res.data.scores)
    } catch (e) {
      console.error('Pathway fetch failed', e)
      setScores(null)
    } finally {
      setLoading(false)
    }
  }

  const keys = scores ? Object.keys(scores) : []
  const vals = scores ? keys.map(k => (scores[k] === null ? 0 : scores[k])) : []

  return (
    <div className="card">
      <h4>Pathway Activation (mini-GSEA)</h4>
      <p style={{ marginTop: 0, color: '#666', fontSize: 13 }}>Enter cohort sample id or leave blank to test with demo patient sample.</p>
      <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
        <input style={{ flex: 1 }} placeholder="sample_id (optional)" value={sampleId} onChange={e => setSampleId(e.target.value)} />
        <button className="btn" onClick={fetchScores}>Compute</button>
      </div>

      <div style={{ marginTop: 12 }}>
        {loading ? <p>Computing...</p> : (
          scores ? (
            <Plot
              data={[{ x: keys, y: vals, type: 'bar', marker: { color: '#2ca02c' } }]}
              layout={{ width: 380, height: 300, margin: { t: 30, l: 40 } }}
            />
          ) : (
            <p className="muted">No pathway scores yet.</p>
          )
        )}
      </div>
    </div>
  )
}
