import React, { useState } from 'react';
import { X } from 'lucide-react';

const DEFAULT_AOI = JSON.stringify(
  {
    type: 'Polygon',
    coordinates: [
      [
        [73.840, 18.525],
        [73.845, 18.525],
        [73.845, 18.530],
        [73.840, 18.530],
        [73.840, 18.525],
      ],
    ],
  },
  null,
  2
);

export default function CreateEventModal({ onClose, onCreate }) {
  const [title, setTitle] = useState('');
  const [hazardType, setHazardType] = useState('earthquake');
  const [eventDate, setEventDate] = useState(new Date().toISOString().slice(0, 10));
  const [description, setDescription] = useState('');
  const [aoiText, setAoiText] = useState(DEFAULT_AOI);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    let aoiGeojson = null;
    if (aoiText.trim()) {
      try {
        aoiGeojson = JSON.parse(aoiText);
      } catch {
        setError('AOI GeoJSON must be valid JSON.');
        return;
      }
    }
    setBusy(true);
    try {
      await onCreate({
        title: title.trim(),
        hazard_type: hazardType,
        event_date: eventDate,
        description,
        aoi_geojson: aoiGeojson,
      });
      onClose();
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Failed to create event');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 1200,
        background: 'rgba(2, 6, 23, 0.75)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div className="card" style={{ width: '100%', maxWidth: 520, background: '#111a2e' }}>
        <div className="card-title">
          <span>Create Disaster Event &amp; AOI</span>
          <button className="btn btn-sm" onClick={onClose} aria-label="Close modal">
            <X size={14} />
          </button>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="field">
            <label>Event Name</label>
            <input
              className="input"
              required
              placeholder="e.g. Regional Earthquake Assessment"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
            />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
            <div className="field">
              <label>Hazard Type</label>
              <select
                className="select"
                value={hazardType}
                onChange={(e) => setHazardType(e.target.value)}
              >
                <option value="earthquake">Earthquake</option>
                <option value="flood">Flood</option>
                <option value="cyclone">Cyclone</option>
                <option value="wildfire">Wildfire</option>
                <option value="landslide">Landslide</option>
              </select>
            </div>
            <div className="field">
              <label>Event Date</label>
              <input
                className="input"
                type="date"
                required
                value={eventDate}
                onChange={(e) => setEventDate(e.target.value)}
              />
            </div>
          </div>
          <div className="field">
            <label>Description</label>
            <input
              className="input"
              placeholder="Optional notes, area name, or sensor details"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </div>
          <div className="field">
            <label>AOI Boundary GeoJSON (Polygon / MultiPolygon, EPSG:4326)</label>
            <textarea
              className="textarea"
              rows={7}
              value={aoiText}
              onChange={(e) => setAoiText(e.target.value)}
            />
          </div>

          {error && (
            <div style={{ color: '#fca5a5', fontSize: 12, marginBottom: 10 }}>{error}</div>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              {busy ? 'Creating...' : 'Create Event'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
