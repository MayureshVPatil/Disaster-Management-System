import React, { useState } from 'react';
import { X, Check, AlertCircle } from 'lucide-react';
import { DAMAGE_META, DAMAGE_ORDER } from '../constants';
import { api } from '../services/api';

export default function BuildingDetailDrawer({ feature, onClose, onSaved }) {
  const props = feature?.properties || {};
  const [reviewedClass, setReviewedClass] = useState(props.damage_class || 'unknown_review');
  const [notes, setNotes] = useState('');
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState('');

  if (!feature) return null;

  const meta = DAMAGE_META[props.damage_class] || DAMAGE_META.unknown_review;
  const probs = props.probabilities || {};

  const submitReview = async (statusValue) => {
    setSaving(true);
    setMsg('');
    try {
      await api.reviewBuilding(props.id, {
        reviewed_class: reviewedClass,
        review_status: statusValue,
        notes,
      });
      setMsg('Review saved.');
      await onSaved();
    } catch (err) {
      setMsg(err?.response?.data?.detail || 'Failed to save review');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="detail-drawer">
      <div className="card-title">
        <span>Building #{props.id}</span>
        <button className="btn btn-sm" onClick={onClose} aria-label="Close building detail">
          <X size={14} />
        </button>
      </div>

      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8 }}>
        <span className="badge" style={{ background: meta.bg, color: meta.text }}>
          {meta.symbol} {meta.label}
        </span>
        <span className="badge" style={{ background: '#1e293b', color: '#e2e8f0' }}>
          Confidence: {(Number(props.confidence || 0) * 100).toFixed(1)}%
        </span>
        <span className="badge" style={{ background: '#1e293b', color: '#94a3b8' }}>
          Status: {props.review_status}
        </span>
      </div>

      <div style={{ fontSize: 12, color: 'var(--muted)', lineHeight: 1.5 }}>
        <div>Area: {props.area_sq_m} m² | Tile: {props.source_tile || 'N/A'}</div>
        <div>Model: {props.model_version}</div>
        <div>Pre date: {props.pre_date || 'N/A'}</div>
        <div>Post date: {props.post_date || 'N/A'}</div>
      </div>

      {props.has_crops && (
        <div className="crop-grid">
          <div className="crop-box">
            <img src={api.buildingCropUrl(props.id, 'pre')} alt="Pre-event building crop" />
            <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 4 }}>Pre-Event</div>
          </div>
          <div className="crop-box">
            <img src={api.buildingCropUrl(props.id, 'post')} alt="Post-event building crop" />
            <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 4 }}>Post-Event</div>
          </div>
        </div>
      )}

      <div style={{ marginTop: 8, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>Class Probabilities</div>
        {['no_damage', 'minor_damage', 'major_damage', 'destroyed'].map((cls) => {
          const val = Number(probs[cls] || 0);
          const m = DAMAGE_META[cls];
          return (
            <div key={cls} style={{ marginBottom: 5 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                <span>{m.short}</span>
                <span>{(val * 100).toFixed(1)}%</span>
              </div>
              <div className="progress-track" style={{ height: 6 }}>
                <div
                  className="progress-fill"
                  style={{ width: `${Math.round(val * 100)}%`, background: m.color }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10 }}>
        <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>Analyst Validation</div>
        <div className="field">
          <label>Assigned Damage Class</label>
          <select
            className="select"
            value={reviewedClass}
            onChange={(e) => setReviewedClass(e.target.value)}
          >
            {DAMAGE_ORDER.map((cls) => (
              <option key={cls} value={cls}>
                {DAMAGE_META[cls].label}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Validation Notes</label>
          <textarea
            className="textarea"
            rows={2}
            placeholder="Observed roof collapse, shadow, cloud, etc."
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            className="btn btn-sm"
            disabled={saving}
            onClick={() => submitReview('approved')}
          >
            <Check size={13} /> Approve AI Label
          </button>
          <button
            className="btn btn-sm btn-primary"
            disabled={saving}
            onClick={() => submitReview('corrected')}
          >
            Save Correction
          </button>
        </div>
        {msg && (
          <div style={{ fontSize: 12, marginTop: 6, color: '#86efac' }}>
            <AlertCircle size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
            {msg}
          </div>
        )}
      </div>
    </div>
  );
}
