import React from 'react'
import DGEPanel from './DGEPanel'
import PathwayBar from './PathwayBar'
import BiomarkerChart from './BiomarkerChart'
import GenAIChat from './GenAIChat'

export default function ResearchDashboard({ onClose }) {
  return (
    <div style={{ padding: 12 }}>
      <div className="hero" style={{padding:16, borderRadius:12}}>
        <div className="tag">
          <h2 className="hero-title">Immunology Researcher Dashboard</h2>
          <p className="hero-desc">Tools: DGE, pathway scoring, biomarker ranking and AI research assistant</p>
        </div>
        <div className="hero-right">
          <div className="hero-actions">
            <div className="badge-mini">Research Tools</div>
          </div>
        </div>
      </div>

      <section className="research-grid">
        <div>
          <DGEPanel />
          <div style={{ marginTop: 12 }}>
            <BiomarkerChart />
          </div>
        </div>

        <div>
          <div style={{ marginTop: 12 }}>
            <PathwayBar />
          </div>
        </div>
      </section>

      <section style={{ marginTop: 16 }}>
        <h3>AI Research Assistant</h3>
        <GenAIChat />
      </section>
    </div>
  )
}
