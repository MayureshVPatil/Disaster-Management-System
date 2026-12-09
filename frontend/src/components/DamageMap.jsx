import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { DAMAGE_META, DAMAGE_ORDER } from '../constants';
import { api } from '../services/api';
import BuildingDetailDrawer from './BuildingDetailDrawer';

export default function DamageMap({
  event,
  imagery,
  buildingsFc,
  hotspotsFc,
  filters,
  onFiltersChange,
  onRefreshBuildings,
}) {
  const mapContainerRef = useRef(null);
  const mapRef = useRef(null);
  const layersRef = useRef({
    aoi: null,
    preOverlay: null,
    postOverlay: null,
    hotspots: null,
    buildings: null,
  });

  const [baseLayer, setBaseLayer] = useState('satellite');
  const [showRasterOverlay, setShowRasterOverlay] = useState('post');
  const [showHotspots, setShowHotspots] = useState(false);
  const [selectedFeature, setSelectedFeature] = useState(null);

  const preAsset = imagery.find((a) => a.asset_role === 'pre');
  const postAsset = imagery.find((a) => a.asset_role === 'post');

  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    const map = L.map(mapContainerRef.current, {
      center: [18.52, 73.84],
      zoom: 15,
      zoomControl: true,
    });
    L.control.scale({ imperial: false, position: 'bottomright' }).addTo(map);
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Base tile layer switcher
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (layersRef.current.baseTile) {
      map.removeLayer(layersRef.current.baseTile);
    }
    const url =
      baseLayer === 'satellite'
        ? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
        : 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
    const attribution =
      baseLayer === 'satellite'
        ? 'Imagery © Esri & Contributors | AI predictions require validation'
        : '© OpenStreetMap contributors | AI predictions require validation';

    const tile = L.tileLayer(url, { maxZoom: 21, attribution });
    tile.addTo(map);
    layersRef.current.baseTile = tile;
  }, [baseLayer]);

  // Raster overlay (pre / post GeoTIFF preview)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (layersRef.current.rasterOverlay) {
      map.removeLayer(layersRef.current.rasterOverlay);
      layersRef.current.rasterOverlay = null;
    }
    const targetAsset =
      showRasterOverlay === 'pre' ? preAsset : showRasterOverlay === 'post' ? postAsset : null;
    if (targetAsset && targetAsset.bounds_4326?.length === 4) {
      const [minLon, minLat, maxLon, maxLat] = targetAsset.bounds_4326;
      const bounds = [
        [minLat, minLon],
        [maxLat, maxLon],
      ];
      const overlay = L.imageOverlay(api.imageryPreviewUrl(event.id, targetAsset.id), bounds, {
        opacity: 0.9,
      });
      overlay.addTo(map);
      layersRef.current.rasterOverlay = overlay;
    }
  }, [event?.id, preAsset, postAsset, showRasterOverlay]);

  // AOI layer + fit bounds
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (layersRef.current.aoi) {
      map.removeLayer(layersRef.current.aoi);
      layersRef.current.aoi = null;
    }
    if (event?.aoi_geojson) {
      const aoiLayer = L.geoJSON(event.aoi_geojson, {
        style: {
          color: '#38bdf8',
          weight: 2,
          dashArray: '6 4',
          fillOpacity: 0.04,
        },
      }).addTo(map);
      layersRef.current.aoi = aoiLayer;
      const b = aoiLayer.getBounds();
      if (b.isValid()) {
        map.fitBounds(b, { padding: [30, 30] });
      }
    }
  }, [event?.id, event?.aoi_geojson]);

  // Hotspots grid layer
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (layersRef.current.hotspots) {
      map.removeLayer(layersRef.current.hotspots);
      layersRef.current.hotspots = null;
    }
    if (!showHotspots || !hotspotsFc?.features?.length) return;

    const layer = L.geoJSON(hotspotsFc, {
      style: (feat) => {
        const score = feat.properties?.priority_score || 0;
        const fillColor = score >= 12 ? '#dc2626' : score >= 5 ? '#f97316' : '#eab308';
        return {
          color: '#ffffff',
          weight: 1,
          fillColor,
          fillOpacity: 0.28,
        };
      },
      onEachFeature: (feat, lyr) => {
        const p = feat.properties;
        lyr.bindTooltip(
          `Hotspot Grid ${p.grid_id}<br/>Major/Destroyed: ${p.major_or_destroyed_count}/${p.total_buildings}<br/>Priority Score: ${p.priority_score}`
        );
      },
    }).addTo(map);
    layersRef.current.hotspots = layer;
  }, [showHotspots, hotspotsFc]);

  // Building predictions layer
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (layersRef.current.buildings) {
      map.removeLayer(layersRef.current.buildings);
      layersRef.current.buildings = null;
    }
    if (!buildingsFc?.features?.length) return;

    const layer = L.geoJSON(buildingsFc, {
      style: (feat) => {
        const cls = feat.properties?.damage_class || 'unknown_review';
        const conf = Number(feat.properties?.confidence ?? 0.7);
        const meta = DAMAGE_META[cls] || DAMAGE_META.unknown_review;
        return {
          color: meta.color,
          weight: cls === 'destroyed' ? 2.5 : 1.75,
          dashArray: meta.dashArray || undefined,
          fillColor: meta.color,
          fillOpacity: Math.max(0.25, Math.min(0.8, 0.25 + conf * 0.55)),
        };
      },
      onEachFeature: (feat, lyr) => {
        const p = feat.properties;
        const meta = DAMAGE_META[p.damage_class] || DAMAGE_META.unknown_review;
        lyr.bindTooltip(
          `${meta.symbol} ${meta.label} (${(Number(p.confidence) * 100).toFixed(0)}%) • ${p.review_status}`
        );
        lyr.on('click', () => setSelectedFeature(feat));
      },
    }).addTo(map);
    layersRef.current.buildings = layer;

    if (!event?.aoi_geojson) {
      const b = layer.getBounds();
      if (b.isValid()) map.fitBounds(b, { padding: [30, 30] });
    }
  }, [buildingsFc, event?.aoi_geojson]);

  return (
    <div className="map-wrapper">
      <div ref={mapContainerRef} className="map-canvas" />

      {/* Filter & Layer Control Bar */}
      <div className="map-overlay-card map-filter-bar">
        <select
          className="select"
          style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
          value={baseLayer}
          onChange={(e) => setBaseLayer(e.target.value)}
        >
          <option value="satellite">Base: Satellite</option>
          <option value="osm">Base: OpenStreetMap</option>
        </select>

        <select
          className="select"
          style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
          value={showRasterOverlay}
          onChange={(e) => setShowRasterOverlay(e.target.value)}
        >
          <option value="post">Overlay: Post-Event Image</option>
          <option value="pre">Overlay: Pre-Event Image</option>
          <option value="none">Overlay: None</option>
        </select>

        <select
          className="select"
          style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
          value={filters.damage_class}
          onChange={(e) => onFiltersChange({ ...filters, damage_class: e.target.value })}
        >
          <option value="">All Classes</option>
          {DAMAGE_ORDER.map((c) => (
            <option key={c} value={c}>
              {DAMAGE_META[c].label}
            </option>
          ))}
        </select>

        <select
          className="select"
          style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
          value={filters.review_status}
          onChange={(e) => onFiltersChange({ ...filters, review_status: e.target.value })}
        >
          <option value="">All Review States</option>
          <option value="pending">Pending Review</option>
          <option value="approved">Approved</option>
          <option value="corrected">Corrected</option>
        </select>

        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, cursor: 'pointer' }}>
          <input
            type="checkbox"
            checked={showHotspots}
            onChange={(e) => setShowHotspots(e.target.checked)}
          />
          Hotspot Grid
        </label>
      </div>

      {/* North Indicator */}
      <div className="map-overlay-card north-indicator" title="North">
        <span style={{ fontSize: 11, color: 'var(--accent)' }}>▲</span>
        <span style={{ fontSize: 11 }}>N</span>
      </div>

      {/* Legend & Provenance Card */}
      <div className="map-overlay-card legend-box">
        <div style={{ fontWeight: 700, marginBottom: 6 }}>Damage Legend (Color + Symbol)</div>
        {DAMAGE_ORDER.map((cls) => {
          const m = DAMAGE_META[cls];
          return (
            <div
              key={cls}
              style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 3 }}
            >
              <span
                style={{
                  width: 14,
                  height: 14,
                  borderRadius: 3,
                  background: m.color,
                  border: m.dashArray ? '1px dashed #fff' : '1px solid #fff',
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 9,
                  color: '#000',
                  fontWeight: 700,
                }}
              >
                {m.symbol}
              </span>
              <span>{m.label}</span>
            </div>
          );
        })}
        <div style={{ marginTop: 6, paddingTop: 6, borderTop: '1px solid var(--border)', color: 'var(--muted)', fontSize: 11 }}>
          <div>Pre: {preAsset?.acquisition_time || 'N/A'}</div>
          <div>Post: {postAsset?.acquisition_time || 'N/A'}</div>
          <div style={{ color: '#fde68a', marginTop: 3 }}>
            Opacity scales with confidence. AI-assisted estimate; verify before field dispatch.
          </div>
        </div>
      </div>

      {selectedFeature && (
        <BuildingDetailDrawer
          feature={selectedFeature}
          onClose={() => setSelectedFeature(null)}
          onSaved={async () => {
            await onRefreshBuildings();
          }}
        />
      )}
    </div>
  );
}
