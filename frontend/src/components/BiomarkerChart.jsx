import React, { useEffect, useState } from 'react'
import axios from 'axios'
import Plot from 'react-plotly.js'

export default function BiomarkerChart() {
  const [top, setTop] = useState([])

  useEffect(() => { fetchTop() }, [])

  async function fetchTop() {
    try {
      const res = await axios.get('/api/biomarkers')
      setTop(res.data.top20 || [])
    } catch (e) {
      console.error('Failed to fetch biomarkers', e)
    }
  }

  const genes = top.map(t => t.gene).reverse()
  const vals = top.map(t => t.importance).reverse()

  return (
    <div className="card">
      <h4>Top 20 Biomarkers (RF)</h4>
      {top.length === 0 ? (
        <p className="muted">No RF feature importances available.</p>
      ) : (
        <Plot
          data={[{ x: vals, y: genes, type: 'bar', orientation: 'h', marker: { color: '#1f77b4' } }]}
          layout={{ width: 500, height: 380, margin: { t: 20, l: 120 } }}
        />
      )}
    </div>
  )
}
