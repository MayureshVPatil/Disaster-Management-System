import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

const client = axios.create({
  baseURL: `${API_BASE}/api/v1`,
  timeout: 60000,
});

export function setAuthToken(token) {
  if (token) {
    client.defaults.headers.common.Authorization = `Bearer ${token}`;
  } else {
    delete client.defaults.headers.common.Authorization;
  }
}

export const api = {
  health: () => client.get('/health').then((r) => r.data),
  listEvents: () => client.get('/events').then((r) => r.data),
  getEvent: (eventId) => client.get(`/events/${eventId}`).then((r) => r.data),
  createEvent: (payload) => client.post('/events', payload).then((r) => r.data),
  updateAoi: (eventId, geojson) =>
    client.post(`/events/${eventId}/aoi`, { geojson }).then((r) => r.data),

  listImagery: (eventId) => client.get(`/events/${eventId}/imagery`).then((r) => r.data),
  uploadImagery: (eventId, formData) =>
    client
      .post(`/events/${eventId}/imagery`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      .then((r) => r.data),
  imageryPreviewUrl: (eventId, assetId) =>
    `${API_BASE}/api/v1/events/${eventId}/imagery/${assetId}/preview`,

  createAssessment: (eventId, payload) =>
    client.post(`/events/${eventId}/assessments`, payload).then((r) => r.data),
  listAssessments: (eventId) =>
    client.get(`/events/${eventId}/assessments`).then((r) => r.data),
  getJob: (jobId) => client.get(`/jobs/${jobId}`).then((r) => r.data),
  retryJob: (jobId) => client.post(`/jobs/${jobId}/retry`).then((r) => r.data),

  getBuildings: (eventId, params = {}) =>
    client.get(`/events/${eventId}/buildings`, { params }).then((r) => r.data),
  buildingCropUrl: (featureId, role) =>
    `${API_BASE}/api/v1/buildings/${featureId}/crops/${role}`,
  reviewBuilding: (featureId, payload) =>
    client.patch(`/buildings/${featureId}/review`, payload).then((r) => r.data),

  getSummary: (eventId) => client.get(`/events/${eventId}/summary`).then((r) => r.data),
  getHotspots: (eventId, cellSizeM = 100) =>
    client
      .get(`/events/${eventId}/hotspots`, { params: { cell_size_m: cellSizeM } })
      .then((r) => r.data),
  exportUrl: (eventId, format) =>
    `${API_BASE}/api/v1/events/${eventId}/export?format=${format}`,

  seedDemo: () => client.post('/demo/seed').then((r) => r.data),
};
