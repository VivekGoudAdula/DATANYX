import React, { useEffect, useState } from 'react'
import axios from 'axios'

export default function DGEPanel() {
  const [top, setTop] = useState([])
  const [loading, setLoading] = useState(false)

  useEffect(() => { fetchTop() }, [])

  async function fetchTop() {
    setLoading(true)
    try {
      const res = await axios.get('/api/dge')
      setTop(res.data.top || [])
    } catch (e) {
      console.error('Failed to fetch DGE', e)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3>Differential Gene Expression</h3>
          <div className="card-sub">cluster1 vs cluster0 — top signals</div>
        </div>
      </div>
      {loading ? (<p>Loading...</p>) : (
        <table className="table">
          <thead>
            <tr>
              <th>Gene</th>
              <th className="right">log2FC</th>
              <th className="right">p-value</th>
            </tr>
          </thead>
          <tbody>
            {top.map(t => (
              <tr key={t.gene}>
                <td>{t.gene}</td>
                <td className="right">{t.log2FC.toFixed(3)}</td>
                <td className="right">{Number(t.pvalue).toExponential(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}
