import React from 'react'

export default function VolcanoImage() {
  // Using img tag so browser can stream image from backend
  return (
    <div className="card">
      <h3>Volcano Plot</h3>
      <p style={{ marginTop: 0, color: '#666', fontSize: 13 }}>cluster1 vs cluster0 — red = significant (p&lt;0.01 &amp; |log2FC|&gt;1)</p>
      <div style={{ textAlign: 'center', marginTop: 6 }}>
        <img src="/api/dge/volcano" alt="Volcano" style={{ maxWidth: '100%', borderRadius: 6, boxShadow: '0 1px 4px rgba(0,0,0,0.06)' }} />
      </div>
    </div>
  )
}
