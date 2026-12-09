import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Image as ImageIcon,
  Map as MapIcon,
  Plus,
  Sparkles,
} from 'lucide-react';
import { api } from './services/api';
import CreateEventModal from './components/CreateEventModal';
import ImageryPanel from './components/ImageryPanel';
import JobMonitorPanel from './components/JobMonitorPanel';
import DamageMap from './components/DamageMap';
import AnalyticsPanel from './components/AnalyticsPanel';

export default function App() {
  const [events, setEvents] = useState([]);
  const [selectedEventId, setSelectedEventId] = useState('');
  const [activeEvent, setActiveEvent] = useState(null);
  const [imagery, setImagery] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [buildingsFc, setBuildingsFc] = useState({ type: 'FeatureCollection', features: [] });
  const [hotspotsFc, setHotspotsFc] = useState({ type: 'FeatureCollection', features: [] });
  const [summary, setSummary] = useState(null);

  const [activeTab, setActiveTab] = useState('map');
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [seeding, setSeeding] = useState(false);
  const [filters, setFilters] = useState({ damage_class: '', review_status: '' });

  const loadEvents = useCallback(async () => {
    const list = await api.listEvents();
    setEvents(list);
    if (list.length > 0 && !selectedEventId) {
      setSelectedEventId(list[0].id);
    }
  }, [selectedEventId]);

  const loadEventDetails = useCallback(async () => {
    if (!selectedEventId) return;
    const [ev, imgs, jobList, sum, spots] = await Promise.all([
      api.getEvent(selectedEventId),
      api.listImagery(selectedEventId),
      api.listAssessments(selectedEventId),
      api.getSummary(selectedEventId),
      api.getHotspots(selectedEventId, 100),
    ]);
    setActiveEvent(ev);
    setImagery(imgs);
    setJobs(jobList);
    setSummary(sum);
    setHotspotsFc(spots);
  }, [selectedEventId]);

  const loadBuildings = useCallback(async () => {
    if (!selectedEventId) return;
    const params = {};
    if (filters.damage_class) params.damage_class = filters.damage_class;
    if (filters.review_status) params.review_status = filters.review_status;
    const fc = await api.getBuildings(selectedEventId, params);
    setBuildingsFc(fc);
  }, [selectedEventId, filters]);

  useEffect(() => {
    loadEvents();
  }, [loadEvents]);

  useEffect(() => {
    if (!selectedEventId) return;
    loadEventDetails();
    loadBuildings();
  }, [selectedEventId, loadEventDetails, loadBuildings]);

  // Poll active jobs automatically
  useEffect(() => {
    const hasRunning = jobs.some((j) =>
      ['QUEUED', 'VALIDATING', 'PREPROCESSING', 'INFERENCE', 'POSTPROCESSING'].includes(j.status)
    );
    if (!hasRunning) return;
    const timer = setInterval(async () => {
      await loadEventDetails();
      await loadBuildings();
      await loadEvents();
    }, 1500);
    return () => clearInterval(timer);
  }, [jobs, loadEventDetails, loadBuildings, loadEvents]);

  const handleCreateEvent = async (payload) => {
    const created = await api.createEvent(payload);
    await loadEvents();
    setSelectedEventId(created.id);
    setActiveTab('imagery');
  };

  const handleStartAssessment = async (preId, postId) => {
    await api.createAssessment(selectedEventId, {
      pre_image_id: preId,
      post_image_id: postId,
    });
    await loadEventDetails();
    setActiveTab('jobs');
  };

  const handleRetryJob = async (jobId) => {
    await api.retryJob(jobId);
    await loadEventDetails();
  };

  const handleSeedDemo = async () => {
    setSeeding(true);
    try {
      const seeded = await api.seedDemo();
      await api.createAssessment(seeded.event_id, {
        pre_image_id: seeded.pre_image_id,
        post_image_id: seeded.post_image_id,
      });
      await loadEvents();
      setSelectedEventId(seeded.event_id);
      setActiveTab('map');
    } finally {
      setSeeding(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <MapIcon size={22} color="#38bdf8" />
          <div>
            <div className="brand-title">Geospatial AI Disaster Damage Assessment</div>
            <div className="brand-sub">
              Two-stage U-Net + Siamese CNN • PostGIS / GeoJSON • Analyst Review
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn" onClick={handleSeedDemo} disabled={seeding}>
            <Sparkles size={14} /> {seeding ? 'Running Demo...' : 'Run Sample Earthquake Demo'}
          </button>
          <button className="btn btn-primary" onClick={() => setShowCreateModal(true)}>
            <Plus size={14} /> Create Event
          </button>
        </div>
      </header>

      <div className="disclaimer-banner">
        <AlertTriangle size={14} />
        <span>
          <strong>Decision Support Notice:</strong> Outputs are image-derived estimates and require
          validation by qualified analysts or field teams. Do not use alone for life-critical
          rescue dispatch or structural safety certification.
        </span>
      </div>

      <div className="workspace">
        <aside className="sidebar">
          <div className="card-title" style={{ marginBottom: 0 }}>
            <span>Disaster Events ({events.length})</span>
          </div>
          {events.length === 0 ? (
            <div className="card" style={{ fontSize: 13, color: 'var(--muted)' }}>
              No events yet. Click <strong>Run Sample Earthquake Demo</strong> or{' '}
              <strong>Create Event</strong> to start.
            </div>
          ) : (
            events.map((ev) => (
              <div
                key={ev.id}
                className={`event-item ${ev.id === selectedEventId ? 'selected' : ''}`}
                onClick={() => setSelectedEventId(ev.id)}
              >
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{ev.title}</div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', fontSize: 11, color: 'var(--muted)' }}>
                  <span className="badge" style={{ background: '#1e293b', color: '#38bdf8' }}>
                    {ev.hazard_type}
                  </span>
                  <span>{ev.event_date}</span>
                  <span>• {ev.building_count} buildings</span>
                </div>
                {ev.latest_job_status && (
                  <div style={{ marginTop: 6, fontSize: 11, color: '#94a3b8' }}>
                    Job: <strong>{ev.latest_job_status}</strong> | AOI: {ev.aoi_area_sq_km} km²
                  </div>
                )}
              </div>
            ))
          )}
        </aside>

        <main className="main-area">
          {!activeEvent ? (
            <div style={{ padding: 32, color: 'var(--muted)' }}>
              Select or create a disaster event to open the GIS assessment workspace.
            </div>
          ) : (
            <>
              <div className="tabs">
                <button
                  className={`tab-btn ${activeTab === 'map' ? 'active' : ''}`}
                  onClick={() => setActiveTab('map')}
                >
                  <MapIcon size={14} /> Damage Map ({buildingsFc.features?.length || 0})
                </button>
                <button
                  className={`tab-btn ${activeTab === 'imagery' ? 'active' : ''}`}
                  onClick={() => setActiveTab('imagery')}
                >
                  <ImageIcon size={14} /> Imagery Manager ({imagery.length})
                </button>
                <button
                  className={`tab-btn ${activeTab === 'jobs' ? 'active' : ''}`}
                  onClick={() => setActiveTab('jobs')}
                >
                  <Activity size={14} /> Processing Monitor ({jobs.length})
                </button>
                <button
                  className={`tab-btn ${activeTab === 'analytics' ? 'active' : ''}`}
                  onClick={() => setActiveTab('analytics')}
                >
                  <BarChart3 size={14} /> Analytics &amp; Export
                </button>
              </div>

              <div className="tab-content">
                {activeTab === 'map' && (
                  <DamageMap
                    event={activeEvent}
                    imagery={imagery}
                    buildingsFc={buildingsFc}
                    hotspotsFc={hotspotsFc}
                    filters={filters}
                    onFiltersChange={setFilters}
                    onRefreshBuildings={async () => {
                      await loadBuildings();
                      await loadEventDetails();
                    }}
                  />
                )}
                {activeTab === 'imagery' && (
                  <ImageryPanel
                    event={activeEvent}
                    imagery={imagery}
                    onUploaded={loadEventDetails}
                    onStartAssessment={handleStartAssessment}
                  />
                )}
                {activeTab === 'jobs' && (
                  <JobMonitorPanel
                    jobs={jobs}
                    onRetry={handleRetryJob}
                    onRefresh={loadEventDetails}
                  />
                )}
                {activeTab === 'analytics' && (
                  <AnalyticsPanel
                    event={activeEvent}
                    summary={summary}
                    hotspotsFc={hotspotsFc}
                  />
                )}
              </div>
            </>
          )}
        </main>
      </div>

      {showCreateModal && (
        <CreateEventModal
          onClose={() => setShowCreateModal(false)}
          onCreate={handleCreateEvent}
        />
      )}
    </div>
  );
}
