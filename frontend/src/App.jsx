import React, { useEffect, useState } from 'react'
import axios from 'axios'
import Plot from 'react-plotly.js'
import Heatmap from './components/Heatmap'
import ResearchDashboard from './components/ResearchDashboard'
// Background and Header removed to make hero the top element

export default function App() {
  
  const [pca, setPca] = useState(null)
  const [file, setFile] = useState(null)
  const [pasteContent, setPasteContent] = useState('')
  const [result, setResult] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [rfInfo, setRfInfo] = useState(null)
  const [patientName, setPatientName] = useState('')
  const [showResearch, setShowResearch] = useState(false)

  // matched genes computed from Gemini structured output first, else patient top50 genes
  const matchedGenes = (result && (result.gemini_structured?.top_genes || (result.patient_top50 && result.patient_top50.genes))) || []

  // (patient-specific feature impact removed — AI-generated feature impact is no longer computed or displayed)

  useEffect(() => {
    fetchPCA()
    fetchModelInfo()
    fetchRf()
  }, [])
  async function fetchModelInfo() {
    try {
      const res = await axios.get('/api/model_info')
      setModelInfo(res.data)
    } catch (e) {
      console.error('Failed to fetch model info', e)
    }
  }

  async function fetchRf() {
    try {
      const res = await axios.get('/api/rf')
      setRfInfo(res.data)
    } catch (e) {
      console.error('Failed to fetch RF info', e)
    }
  }

  async function fetchPCA() {
    try {
      const res = await axios.get('/api/pca')
      setPca(res.data)
    } catch (e) {
      console.error(e)
    }
  }

  async function handleUpload(ev) {
    ev.preventDefault()
    if (!file) return
    const fd = new FormData()
    fd.append('file', file)
    try {
      const res = await axios.post('/api/predict', fd, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setResult(res.data)
    } catch (e) {
      console.error(e)
      alert('Prediction failed. See console for details.')
    }
  }

  async function handleUseDemo() {
    try {
      const res = await axios.get('/api/demo')
      setResult(res.data)
    } catch (e) {
      console.error(e)
      alert('Demo failed. Ensure backend is running.')
    }
  }

  async function handleExplain() {
    if (!result) { alert('Run a prediction first (upload or paste)'); return }
      try {
      const payload = {
        prediction: result.prediction === 0 ? 'Healthy' : 'Possible Immunodeficiency',
        risk: result.risk ? result.risk : (result.probability ? result.probability*100 : 0),
        top_genes: result.top_features ? result.top_features.map(f => f.gene) : (result.patient_top50 ? result.patient_top50.genes : []),
        closest_sample: result.closest_sample,
        patient_pca: result.patient_pca,
        patient_top50: result.patient_top50
      }
      const res = await axios.post('/api/gemini-explain', payload)
      // store both raw explanation text and structured JSON for visual rendering
      setResult(r => ({ ...r, gemini_explanation: res.data.explanation, gemini_structured: res.data.structured }))
    } catch (e) {
      console.error('Gemini explain failed', e)
      alert('Explanation failed — ensure backend has GEMINI_API_KEY and google-generativeai installed')
    }
  }

  async function downloadReport() {
    try {
      // Simple behavior: print the current webpage (user can choose Save as PDF in browser).
      // Before printing, ensure elements marked `.no-print` are hidden via CSS.
      // This avoids including the patient name or controls at the top of the printed page.
      window.print()
    } catch (e) {
      console.error(e)
      alert('Report generation failed.')
    }
  }

  async function downloadReportForLast() {
    if (!result) { alert('Run a prediction first (upload or paste)'); return }
    try {
      const fd = new FormData()
      // if user uploaded a file, send that; if they pasted, send the pasted content as a file
      if (file) {
        fd.append('file', file)
      } else if (pasteContent && pasteContent.trim().length > 0) {
        const blob = new Blob([pasteContent], { type: 'text/csv' })
        fd.append('file', new File([blob], 'pasted_patient.csv'))
      } else {
        // no file/paste: fall back to demo
        alert('No uploaded or pasted patient found — using demo instead.')
      }

      if (result.gemini_explanation) fd.append('explanation', result.gemini_explanation)

      // include optional patient name and page metadata for richer report
      if (patientName && patientName.trim().length > 0) {
        fd.append('patient_name', patientName.trim())
      }

      try {
        const metadata = { result, modelInfo, rfInfo }
        fd.append('metadata', JSON.stringify(metadata))
      } catch (err) {
        // ignore metadata serialization errors
        console.warn('Failed to serialize metadata for report:', err)
      }

      const res = await axios.post('/api/report', fd, { responseType: 'blob' })
      const url = window.URL.createObjectURL(new Blob([res.data], { type: 'application/pdf' }))
      const a = document.createElement('a')
      a.href = url
      a.download = 'Patient_Report.pdf'
      document.body.appendChild(a)
      a.click()
      a.remove()
    } catch (e) {
      console.error(e)
      alert('Report generation failed.')
    }
  }

  if (showResearch) {
    return <ResearchDashboard onClose={() => setShowResearch(false)} />
  }


  return (
    <div className="container">
      <div className="hero no-print">
        <div className="tag">
          <h2>Clinical geneticists & counsellors Dashboard</h2>
        </div>
        <div style={{marginLeft:'auto', textAlign:'right'}}>
          <div style={{ marginTop: 8 }}>
            <button className="btn" onClick={() => setShowResearch(true)}>Open Research Dashboard</button>
          </div>
        </div>
      </div>

      <section className="columns">
        <div className="col-left">
          <div className="card">
            <h3>Upload Patient CSV</h3>
          <input type="file" accept=".csv,.pdf,.png,.jpg,.jpeg" onChange={e => setFile(e.target.files[0])} />
          <input className="form-input no-print" type="text" placeholder="Patient name (optional)" value={patientName} onChange={e => setPatientName(e.target.value)} />
          <button onClick={handleUpload} className="btn">Run Prediction</button>
          <hr />
          <h4>Or paste a single-patient CSV here</h4>
          <p className="muted-sm">Paste CSV text where the first column is gene IDs and the next column(s) are expression values. Example first line: <code>Gene,GSMXXXXX</code></p>
          <textarea className="form-textarea" value={pasteContent} onChange={e => setPasteContent(e.target.value)} rows={8} placeholder={'Gene,GSM123\nILMN_12345,120\nILMN_54321,560'} />
          <div className="controls-inline">
            <button className="btn" onClick={async (e) => {
              e.preventDefault()
              if (!pasteContent || pasteContent.trim().length === 0) { alert('Paste CSV content first'); return }
              // create a Blob from text and send as file
              try {
                const blob = new Blob([pasteContent], { type: 'text/csv' })
                const fd = new FormData()
                fd.append('file', new File([blob], 'pasted_patient.csv'))
                const res = await axios.post('/api/predict', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
                setResult(res.data)
              } catch (err) {
                console.error(err)
                alert('Prediction failed for pasted content. Check format and try again.')
              }
            }}>Predict from pasted CSV</button>
            <button className="btn" onClick={() => setPasteContent('')}>Clear</button>
          </div>

              {result && (
            <div className="result">
                  {result.extracted_genes && (
                    <div style={{ marginBottom: 8 }}>
                      <strong>Extracted Genes (from PDF/image):</strong>
                      <div className="top-genes" style={{ marginTop: 6 }}>
                        {(result.extracted_genes || []).slice(0, 50).map(g => (
                          <span key={g} className="chip">{g}</span>
                        ))}
                      </div>
                        <p className="muted-sm">No expression values were detected — upload a CSV with expression values to run the prediction.</p>
                        {result.extracted_by && (
                          <p className="muted-sm">Source: {result.extracted_by}</p>
                        )}
                    </div>
                  )}
              <p><strong>Prediction:</strong> {result.prediction === 0 ? 'Healthy' : 'Possible Immunodeficiency'}</p>
              <p><strong>Risk:</strong> {result.risk ? result.risk.toFixed(2) : (result.probability ? (result.probability*100).toFixed(2) : 'N/A')}%</p>
              <p><strong>Closest Sample:</strong> {result.closest_sample} (sim: {result.similarity})</p>
              <p style={{ marginTop: 6 }}>{result.explanation}</p>
              {/* Restore Explain button at top-level so user can request an explanation immediately */}
              <div style={{ marginTop: 6 }}>
                <button className="btn" onClick={handleExplain}>Explain with Gemini</button>
                
              </div>

              {/* Swapped position: place disease banner here (was where Explain button was) */}
              {result.gemini_structured && result.gemini_structured.prediction && result.gemini_structured.prediction !== 'Healthy' && (
                <div style={{ marginBottom: 8, padding: 10, background: '#ffecec', border: '1px solid #ff8a8a', borderRadius: 6 }}>
                  <strong style={{ color: '#b00020' }}>DISEASE DETECTED:</strong>
                  <span style={{ marginLeft: 8, fontWeight: 700 }}>Possible Immunodeficiency</span>
                </div>
              )}
              {result.gemini_structured && result.gemini_structured.prediction && result.gemini_structured.prediction === 'Healthy' && (
                <div style={{ marginBottom: 8, padding: 10, background: '#ecffef', border: '1px solid #8aff9a', borderRadius: 6 }}>
                  <strong style={{ color: '#0a8a2a' }}>DISEASE DETECTED:</strong>
                  <span style={{ marginLeft: 8, fontWeight: 700 }}>None (Healthy)</span>
                </div>
              )}
              {result.gemini_structured ? (
                <div className="ai-box">
                  {/* Swapped position: put Explain button at top of AI box (was above) */}
                  <h4>🧠 AI Medical Interpretation</h4>
                  <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                    <div style={{ minWidth: 220 }}>
                      <strong>Prediction</strong>
                      <div style={{ marginTop: 6, padding: 8, background: '#fff', borderRadius: 6 }}>
                        <div><strong>{result.gemini_structured.prediction}</strong></div>
                        <div style={{ fontSize: 12, color: '#555' }}>Risk: {Number(result.gemini_structured.risk).toFixed(2)}%</div>
                        <div style={{ fontSize: 12, color: '#555' }}>Closest: {result.gemini_structured.closest_sample}</div>
                      </div>
                    </div>

                    <div style={{ flex: 1, minWidth: 260 }}>
                      <strong>Top Genes</strong>
                      <div className="top-genes">
                        {(result.gemini_structured?.top_genes || []).slice(0, 20).map(g => (
                          <span key={g} className="chip">{g}</span>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 12, marginTop: 12, flexWrap: 'wrap' }}>
                    <div style={{ flex: 1, minWidth: 300, background: '#fff', padding: 12, borderRadius: 6 }}>
                      <strong>Clinician Summary</strong>
                      <div style={{ marginTop: 8 }}>
                        {(result.gemini_structured?.clinician_summary || []).map((p, i) => (
                          <p key={i} style={{ margin: '6px 0', fontSize: 13 }}>{p}</p>
                        ))}
                      </div>
                    </div>

                    <div style={{ width: 260, background: '#fff', padding: 12, borderRadius: 6 }}>
                      <strong>Patient Summary</strong>
                      <ul style={{ marginTop: 8 }}>
                        {(result.gemini_structured?.patient_summary || []).map((b, i) => (
                          <li key={i} style={{ margin: '6px 0', fontSize: 13 }}>{b}</li>
                        ))}
                      </ul>
                    </div>
                  </div>

                  <div style={{ marginTop: 12, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                    <div style={{ flex: 1, minWidth: 280, background: '#fff', padding: 12, borderRadius: 6 }}>
                      <strong>Follow-up / Recommended Tests</strong>
                      <ul style={{ marginTop: 8 }}>
                        {(result.gemini_structured?.follow_up || []).map((f, i) => (
                          <li key={i} style={{ margin: '6px 0' }}>{f}</li>
                        ))}
                      </ul>
                    </div>

                    <div style={{ minWidth: 260, background: '#fff', padding: 12, borderRadius: 6 }}>
                      <strong>Action Plan</strong>
                      <p style={{ marginTop: 8 }}>{result.gemini_structured.action_plan}</p>
                      <strong style={{ display: 'block', marginTop: 8 }}>Clinician Takeaway</strong>
                      <p style={{ marginTop: 6 }}>{result.gemini_structured.clinician_takeaway}</p>
                    </div>
                  </div>

                  {/* Patient-specific feature impact removed per user request */}
                </div>
              ) : result.gemini_explanation ? (
                <div className="ai-box">
                  <h4>🧠 AI Medical Interpretation</h4>
                  <pre style={{ whiteSpace: 'pre-wrap' }}>{result.gemini_explanation}</pre>
                </div>
              ) : null}
            </div>
            )}
          </div>
        </div>

        <aside className="col-right">
          <div className="card">
            <h3>PCA of Dataset</h3>
          {pca && Array.isArray(pca.coords) ? (
            <Plot
              data={[
                {
                  x: pca.coords.map(c => c[0]),
                  y: pca.coords.map(c => c[1]),
                  mode: 'markers',
                  type: 'scatter',
                  text: pca.samples,
                  marker: { color: pca.labels ? pca.labels : 'rgba(75,192,192,0.8)', size: 8 },
                  name: 'Cohort Samples'
                },
                result && result.patient_pca ? {
                  x: [result.patient_pca[0][0]],
                  y: [result.patient_pca[0][1]],
                  mode: 'markers',
                  type: 'scatter',
                  marker: { color: 'yellow', size: 14, symbol: 'x' },
                  name: 'Patient'
                } : null
              ].filter(Boolean)}
              layout={{ width: 500, height: 420, title: 'PCA (PC1 vs PC2)', hovermode: 'closest' }}
            />
          ) : (
            <p>Loading PCA or waiting for valid API response...</p>
          )}
          </div>

          <div className="card right">
            <h3>ML Model Comparison</h3>
            {modelInfo ? (
              <div>
                <p><strong>Best Model:</strong> {modelInfo.best_model}</p>
                {modelInfo.oob_score && (
                  <p className="muted-sm">OOB score: {(modelInfo.oob_score * 100).toFixed(2)}%</p>
                )}
              </div>
            ) : (
              <p className="muted-sm">Model evaluation will appear here when the backend provides metrics.</p>
            )}
          </div>

          <div className="card right">
            <h3>Top 20 Predictive Genes (RF)</h3>
            {modelInfo && modelInfo.top_features && modelInfo.top_features.length > 0 ? (
              <Plot
                data={[{
                  x: modelInfo.top_features.map(f => f.gene),
                  y: modelInfo.top_features.map(f => f.importance),
                  type: 'bar',
                  marker: { color: modelInfo.top_features.map(f => (matchedGenes.includes(f.gene) ? '#ff7f0e' : '#1f77b4')) }
                }]}
                layout={{ width: 500, height: 320, margin: { t: 30, l: 60 } }}
              />
            ) : (
              <div>
                <div className="skeleton" style={{ height: 220, borderRadius: 8 }} />
                <p className="muted" style={{ marginTop: 8 }}>Top features will appear here when available.</p>
              </div>
            )}
          </div>

          <div className="card right">
            <h3>Random Forest - Feature Importances (Top 20 Pie)</h3>
            {rfInfo && rfInfo.feature_importances && rfInfo.feature_importances.length > 0 ? (
              <div>
                <Plot
                  data={[{
                    values: rfInfo.feature_importances.slice(0, 20).map(f => f.importance),
                    labels: rfInfo.feature_importances.slice(0, 20).map(f => f.gene),
                    type: 'pie',
                    textinfo: 'label+percent',
                    insidetextorientation: 'radial',
                    pull: rfInfo.feature_importances.slice(0, 20).map(f => (matchedGenes.includes(f.gene) ? 0.08 : 0)),
                    marker: { colors: ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf'] }
                  }]}
                  layout={{ width: 520, height: 420, margin: { t: 30, l: 20, r: 20 } }}
                />
                {rfInfo.oob_score && (
                  <p className="muted-sm">OOB score: {(rfInfo.oob_score * 100).toFixed(2)}%</p>
                )}
              </div>
            ) : (
              <div>
                <div className="skeleton" style={{ height: 320, borderRadius: 8 }} />
                <p className="muted" style={{ marginTop: 8 }}>Feature importance data will appear here when available from the backend.</p>
              </div>
            )}
          </div>
        </aside>

      </section>

      <section>
        <div className="card full">
          <h3>Patient Heatmap (Top 50 Genes)</h3>
          {result && result.patient_top50 && result.patient_top50.matrix.length > 0 ? (
            <Heatmap genes={result.patient_top50.genes} matrix={result.patient_top50.matrix} matchedGenes={matchedGenes} />
          ) : (
            <p>No patient top 50 gene data available. Run a prediction first.</p>
          )}
            <div style={{ marginTop: 12 }}>
            <button onClick={downloadReport} className="btn no-print">Download Report (PDF)</button>
          </div>
        </div>
      </section>
    </div>
  )
}
