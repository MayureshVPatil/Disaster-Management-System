import React from 'react';
import { RefreshCw, AlertTriangle, CheckCircle2 } from 'lucide-react';

export default function JobMonitorPanel({ jobs, onRetry, onRefresh }) {
  return (
    <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h3 style={{ margin: 0, fontSize: 15 }}>Assessment Processing Monitor</h3>
        <button className="btn btn-sm" onClick={onRefresh}>
          <RefreshCw size={13} /> Refresh Status
        </button>
      </div>

      {jobs.length === 0 ? (
        <div className="card" style={{ color: 'var(--muted)', fontSize: 13 }}>
          No assessment jobs have been queued for this event yet.
        </div>
      ) : (
        jobs.map((job) => (
          <div className="card" key={job.job_id}>
            <div className="card-title">
              <span>Job {job.job_id.slice(0, 8)} — Model {job.model_version}</span>
              <span
                className="badge"
                style={{
                  background:
                    job.status === 'COMPLETED'
                      ? '#14532d'
                      : job.status === 'FAILED'
                      ? '#7f1d1d'
                      : '#075985',
                  color: '#fff',
                }}
              >
                {job.status} ({job.progress_percent}%)
              </span>
            </div>

            <div className="progress-track" style={{ marginBottom: 8 }}>
              <div
                className="progress-fill"
                style={{
                  width: `${job.progress_percent}%`,
                  background: job.status === 'FAILED' ? '#ef4444' : '#38bdf8',
                }}
              />
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, fontSize: 12, color: 'var(--muted)' }}>
              <span>
                Tiles: {job.tiles_completed}/{job.tiles_total}
              </span>
              <span>Retries: {job.retry_count}</span>
              {job.alignment_info && (
                <>
                  <span>Co-registration: {job.alignment_info.alignment_method}</span>
                  <span>Residual Error: {job.alignment_info.residual_error_px} px</span>
                  <span>Duplicates Suppressed: {job.alignment_info.duplicates_removed}</span>
                  <span>Duration: {job.alignment_info.duration_sec}s</span>
                </>
              )}
            </div>

            {job.warnings && job.warnings.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12, color: '#fde68a' }}>
                <AlertTriangle size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                {job.warnings.join(' | ')}
              </div>
            )}

            {job.error && (
              <div style={{ marginTop: 8, fontSize: 12, color: '#fca5a5' }}>
                Error: {job.error}
              </div>
            )}

            {job.status === 'COMPLETED' && (
              <div style={{ marginTop: 8, fontSize: 12, color: '#86efac' }}>
                <CheckCircle2 size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                Features persisted and ready in Damage Map.
              </div>
            )}

            {job.status === 'FAILED' && (
              <div style={{ marginTop: 8 }}>
                <button className="btn btn-sm btn-primary" onClick={() => onRetry(job.job_id)}>
                  <RefreshCw size={12} /> Retry Job
                </button>
              </div>
            )}
          </div>
        ))
      )}
    </div>
  );
}
