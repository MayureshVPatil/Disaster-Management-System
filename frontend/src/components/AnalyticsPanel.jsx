import React from 'react';
import { Download, AlertTriangle } from 'lucide-react';
import { DAMAGE_META, DAMAGE_ORDER } from '../constants';
import { api } from '../services/api';

export default function AnalyticsPanel({ event, summary, hotspotsFc }) {
  if (!summary) {
    return (
      <div style={{ padding: 16, color: 'var(--muted)' }}>
        Select an event and run an assessment to view analytics.
      </div>
    );
  }

  const total = summary.total_buildings || 0;
  const counts = summary.counts_by_class || {};
  const hotspotFeatures = hotspotsFc?.features || [];

  return (
    <div style={{ padding: 16 }}>
      <div className="metrics-grid">
        <div className="metric-card">
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>Total Detected Buildings</div>
          <div className="metric-val">{total}</div>
        </div>
        <div className="metric-card">
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>Major + Destroyed</div>
          <div className="metric-val" style={{ color: '#f97316' }}>
            {(counts.major_damage || 0) + (counts.destroyed || 0)}
          </div>
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>
            {(summary.severe_ratio * 100).toFixed(1)}% of AOI buildings
          </div>
        </div>
        <div className="metric-card">
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>Unreviewed / Pending</div>
          <div className="metric-val" style={{ color: '#eab308' }}>
            {summary.unreviewed_count}
          </div>
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>
            Low confidence: {summary.low_confidence_count}
          </div>
        </div>
        <div className="metric-card">
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>AOI Area &amp; Runtime</div>
          <div className="metric-val">{summary.aoi_area_sq_km.toFixed(3)} km²</div>
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>
            Duration: {summary.processing_duration_sec ?? 'N/A'}s
          </div>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <div className="card">
          <div className="card-title">Severity Class Distribution</div>
          {DAMAGE_ORDER.map((cls) => {
            const count = counts[cls] || 0;
            const pct = total > 0 ? (100 * count) / total : 0;
            const meta = DAMAGE_META[cls];
            return (
              <div key={cls} style={{ marginBottom: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 3 }}>
                  <span>
                    {meta.symbol} {meta.label}
                  </span>
                  <span>
                    {count} ({pct.toFixed(1)}%)
                  </span>
                </div>
                <div className="progress-track" style={{ height: 10 }}>
                  <div
                    className="progress-fill"
                    style={{ width: `${pct}%`, background: meta.color }}
                  />
                </div>
              </div>
            );
          })}
          <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 10 }}>
            Model Version: {summary.latest_model_version || 'N/A'} | Pre:{' '}
            {summary.imagery_dates?.pre || 'N/A'} | Post: {summary.imagery_dates?.post || 'N/A'}
          </div>
        </div>

        <div className="card">
          <div className="card-title">Export &amp; Reporting</div>
          <p style={{ fontSize: 12, color: 'var(--muted)', marginTop: 0 }}>
            Download georeferenced predictions, tabular inventories, or an executive PDF
            assessment report. All exports retain provenance, acquisition dates, and model version.
          </p>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
            <a className="btn btn-primary" href={api.exportUrl(event.id, 'geojson')}>
              <Download size={14} /> GeoJSON
            </a>
            <a className="btn" href={api.exportUrl(event.id, 'csv')}>
              <Download size={14} /> CSV Inventory
            </a>
            <a className="btn" href={api.exportUrl(event.id, 'pdf')}>
              <Download size={14} /> PDF Report
            </a>
          </div>
          {summary.warnings && summary.warnings.length > 0 && (
            <div style={{ fontSize: 12, color: '#fde68a' }}>
              <AlertTriangle size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
              {summary.warnings.join(' | ')}
            </div>
          )}
          <div style={{ fontSize: 11, color: '#fde68a', marginTop: 8 }}>
            {summary.disclaimer}
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-title">Damage Hotspot Grid Prioritization (Top Cells)</div>
        {hotspotFeatures.length === 0 ? (
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>No hotspot cells computed yet.</div>
        ) : (
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ textAlign: 'left', color: 'var(--muted)', borderBottom: '1px solid var(--border)' }}>
                <th style={{ padding: 6 }}>Grid Cell</th>
                <th style={{ padding: 6 }}>Buildings</th>
                <th style={{ padding: 6 }}>Major + Destroyed</th>
                <th style={{ padding: 6 }}>Affected Ratio</th>
                <th style={{ padding: 6 }}>Severe / km²</th>
                <th style={{ padding: 6 }}>Priority Score</th>
              </tr>
            </thead>
            <tbody>
              {hotspotFeatures.slice(0, 8).map((hf) => (
                <tr key={hf.properties.grid_id} style={{ borderBottom: '1px solid #1e293b' }}>
                  <td style={{ padding: 6 }}>{hf.properties.grid_id}</td>
                  <td style={{ padding: 6 }}>{hf.properties.total_buildings}</td>
                  <td style={{ padding: 6 }}>{hf.properties.major_or_destroyed_count}</td>
                  <td style={{ padding: 6 }}>{(hf.properties.affected_ratio * 100).toFixed(1)}%</td>
                  <td style={{ padding: 6 }}>{hf.properties.severe_density_per_sq_km}</td>
                  <td style={{ padding: 6, fontWeight: 700 }}>{hf.properties.priority_score}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
