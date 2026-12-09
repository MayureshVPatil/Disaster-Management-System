import React, { useState } from 'react';
import { Upload, Play, Layers } from 'lucide-react';
import { api } from '../services/api';

export default function ImageryPanel({ event, imagery, onUploaded, onStartAssessment }) {
  const [role, setRole] = useState('pre');
  const [acqDate, setAcqDate] = useState('2026-10-01T09:00:00Z');
  const [source, setSource] = useState('uploaded_geotiff');
  const [license, setLicense] = useState('Research / Academic');
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const [selectedPre, setSelectedPre] = useState('');
  const [selectedPost, setSelectedPost] = useState('');

  const preAssets = imagery.filter((a) => a.asset_role === 'pre');
  const postAssets = imagery.filter((a) => a.asset_role === 'post');

  const activePre = selectedPre || preAssets[0]?.id || '';
  const activePost = selectedPost || postAssets[0]?.id || '';

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) {
      setError('Select a GeoTIFF (.tif / .tiff) file first.');
      return;
    }
    setError('');
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append('asset_role', role);
      fd.append('acquisition_time', acqDate);
      fd.append('source', source);
      fd.append('license', license);
      fd.append('file', file);
      await api.uploadImagery(event.id, fd);
      setFile(null);
      await onUploaded();
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Upload failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ padding: 16, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
      <div className="card">
        <div className="card-title">
          <span>
            <Upload size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Upload Pre / Post GeoTIFF Imagery
          </span>
        </div>
        <form onSubmit={handleUpload}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <div className="field">
              <label>Asset Role</label>
              <select className="select" value={role} onChange={(e) => setRole(e.target.value)}>
                <option value="pre">Pre-Disaster</option>
                <option value="post">Post-Disaster</option>
              </select>
            </div>
            <div className="field">
              <label>Acquisition Timestamp (ISO)</label>
              <input
                className="input"
                value={acqDate}
                onChange={(e) => setAcqDate(e.target.value)}
                required
              />
            </div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <div className="field">
              <label>Provider / Source</label>
              <input className="input" value={source} onChange={(e) => setSource(e.target.value)} />
            </div>
            <div className="field">
              <label>License / Attribution</label>
              <input className="input" value={license} onChange={(e) => setLicense(e.target.value)} />
            </div>
          </div>
          <div className="field">
            <label>GeoTIFF File (.tif / .tiff with valid CRS and ≥3 bands)</label>
            <input
              className="input"
              type="file"
              accept=".tif,.tiff"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </div>
          {error && <div style={{ color: '#fca5a5', fontSize: 12, marginBottom: 8 }}>{error}</div>}
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? 'Validating & Uploading...' : 'Upload GeoTIFF'}
          </button>
        </form>
      </div>

      <div className="card">
        <div className="card-title">
          <span>
            <Play size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Queue Damage Assessment Job
          </span>
        </div>
        <div className="field">
          <label>Pre-Event Image</label>
          <select
            className="select"
            value={activePre}
            onChange={(e) => setSelectedPre(e.target.value)}
          >
            {preAssets.length === 0 && <option value="">No pre-event imagery uploaded</option>}
            {preAssets.map((a) => (
              <option key={a.id} value={a.id}>
                {a.acquisition_time} ({a.crs}, {a.resolution_m}m)
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Post-Event Image</label>
          <select
            className="select"
            value={activePost}
            onChange={(e) => setSelectedPost(e.target.value)}
          >
            {postAssets.length === 0 && <option value="">No post-event imagery uploaded</option>}
            {postAssets.map((a) => (
              <option key={a.id} value={a.id}>
                {a.acquisition_time} ({a.crs}, {a.resolution_m}m)
              </option>
            ))}
          </select>
        </div>
        <button
          className="btn btn-primary"
          disabled={!activePre || !activePost}
          onClick={() => onStartAssessment(activePre, activePost)}
        >
          <Play size={14} /> Run Assessment Pipeline
        </button>
      </div>

      <div className="card" style={{ gridColumn: '1 / -1' }}>
        <div className="card-title">
          <span>
            <Layers size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Registered Imagery Assets ({imagery.length})
          </span>
        </div>
        {imagery.length === 0 ? (
          <div style={{ color: 'var(--muted)', fontSize: 13 }}>
            No imagery uploaded for this event yet.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
              <thead>
                <tr style={{ textAlign: 'left', color: 'var(--muted)', borderBottom: '1px solid var(--border)' }}>
                  <th style={{ padding: 8 }}>Role</th>
                  <th style={{ padding: 8 }}>Acquisition Time</th>
                  <th style={{ padding: 8 }}>CRS</th>
                  <th style={{ padding: 8 }}>GSD (m)</th>
                  <th style={{ padding: 8 }}>Dimensions</th>
                  <th style={{ padding: 8 }}>Source</th>
                  <th style={{ padding: 8 }}>License</th>
                </tr>
              </thead>
              <tbody>
                {imagery.map((a) => (
                  <tr key={a.id} style={{ borderBottom: '1px solid #1e293b' }}>
                    <td style={{ padding: 8 }}>
                      <span
                        className="badge"
                        style={{
                          background: a.asset_role === 'pre' ? '#1e3a8a' : '#7c2d12',
                          color: '#fff',
                        }}
                      >
                        {a.asset_role.toUpperCase()}
                      </span>
                    </td>
                    <td style={{ padding: 8 }}>{a.acquisition_time}</td>
                    <td style={{ padding: 8 }}>{a.crs}</td>
                    <td style={{ padding: 8 }}>{a.resolution_m}</td>
                    <td style={{ padding: 8 }}>
                      {a.width} × {a.height} ({a.bands} bands)
                    </td>
                    <td style={{ padding: 8 }}>{a.source}</td>
                    <td style={{ padding: 8 }}>{a.license}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
