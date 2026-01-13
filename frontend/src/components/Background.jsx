import React from 'react'

export default function Background() {
  return (
    <div className="animated-bg" aria-hidden>
      <svg viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" className="bg-svg">
        <defs>
          <radialGradient id="g1" cx="30%" cy="30%">
            <stop offset="0%" stopColor="#0ea5a9" stopOpacity="0.18" />
            <stop offset="60%" stopColor="#2563eb" stopOpacity="0.06" />
            <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="g2" cx="70%" cy="70%">
            <stop offset="0%" stopColor="#7c3aed" stopOpacity="0.14" />
            <stop offset="60%" stopColor="#06b6d4" stopOpacity="0.06" />
            <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
          </radialGradient>
          <filter id="blur" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="24" />
          </filter>
        </defs>

        {/* floating glows */}
        <g className="glow-group" filter="url(#blur)">
          <circle className="glow orb-a" cx="220" cy="160" r="160" fill="url(#g1)" />
          <circle className="glow orb-b" cx="1280" cy="280" r="140" fill="url(#g2)" />
          <circle className="glow orb-c" cx="980" cy="640" r="120" fill="url(#g1)" />
        </g>

        {/* neural lines */}
        <g className="lines" stroke="#9fb8ff" strokeWidth="1" strokeOpacity="0.12" fill="none">
          <path className="line l1" d="M240,200 C360,140 520,220 640,180 C760,140 880,220 1000,200" />
          <path className="line l2" d="M300,500 C420,440 580,520 700,480 C820,440 960,520 1180,460" />
        </g>

        {/* node particles */}
        <g className="nodes" fill="#ffffff" fillOpacity="0.9">
          <circle className="node n1" cx="620" cy="190" r="4" />
          <circle className="node n2" cx="820" cy="460" r="4" />
          <circle className="node n3" cx="1120" cy="240" r="4" />
          <circle className="node n4" cx="420" cy="580" r="4" />
          <circle className="node n5" cx="980" cy="640" r="4" />
        </g>
      </svg>
    </div>
  )
}
