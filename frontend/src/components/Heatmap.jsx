import React from 'react'
import Plot from 'react-plotly.js'

export default function Heatmap({ genes, matrix, matchedGenes = [] }) {
  if (!matrix || matrix.length === 0) return <div>No data</div>

  // matrix is array of rows (genes) x cols (samples)
  const z = matrix.map(row => row.map(v => Number(v)))
  const x = z[0].map((_, i) => `S${i + 1}`)
  // prefix matched genes with a star to visually highlight rows
  const y = genes.map(g => (matchedGenes && matchedGenes.includes(g) ? `⭐ ${g}` : g))

  return (
    <div>
      <Plot
        data={[{
          z: z,
          x: x,
          y: y,
          type: 'heatmap',
          colorscale: 'Viridis',
          showscale: true,
          hovertemplate: '%{y}: %{z}<extra></extra>'
        }]}
        layout={{ height: Math.max(400, genes.length * 8), margin: { t: 30, l: 140 } }}
        config={{ responsive: true }}
      />
    </div>
  )
}
