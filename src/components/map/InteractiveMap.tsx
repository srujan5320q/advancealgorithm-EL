import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import {
  Maximize2,
  Minimize2,
  Navigation,
  Eye,
  Filter,
  Compass,
  Clock,
  Car,
  RotateCcw,
} from 'lucide-react';
import {
  Resort,
  Attraction,
  Itinerary,
  RouteResult,
  CategoryId,
} from '../../types';
import { SEED_CATEGORIES } from '../../data/seedData';

interface InteractiveMapProps {
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  attractions: Attraction[];
  itinerary: Itinerary | null;
  activeRoute: RouteResult | null;
  onSelectAttraction: (attraction: Attraction) => void;
  onCalculateRouteToAttraction: (attraction: Attraction) => void;
  radiusKm: number;
}

export const InteractiveMap: React.FC<InteractiveMapProps> = ({
  resort,
  attractions,
  itinerary,
  activeRoute,
  onSelectAttraction,
  onCalculateRouteToAttraction,
  radiusKm,
}) => {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapInstanceRef = useRef<L.Map | null>(null);
  const markersLayerRef = useRef<L.LayerGroup | null>(null);
  const routeLayerRef = useRef<L.LayerGroup | null>(null);
  const radiusCircleRef = useRef<L.Circle | null>(null);

  const [isFullscreen, setIsFullscreen] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<CategoryId | 'all'>('all');
  const [mapTileStyle, setMapTileStyle] = useState<'osm' | 'voyager' | 'satellite'>('voyager');

  // Initialize Leaflet Map once
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return;

    const map = L.map(mapContainerRef.current, {
      center: [resort.lat, resort.lng],
      zoom: 13,
      zoomControl: false,
    });

    // Default tile layer: CartoDB Voyager for crisp, modern map graphics
    const tileLayer = L.tileLayer(
      'https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png',
      {
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        subdomains: 'abcd',
        maxZoom: 20,
      }
    );
    tileLayer.addTo(map);

    // Zoom control at bottom right
    L.control.zoom({ position: 'bottomright' }).addTo(map);

    // Layer groups for markers and routes
    markersLayerRef.current = L.layerGroup().addTo(map);
    routeLayerRef.current = L.layerGroup().addTo(map);

    mapInstanceRef.current = map;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, []);

  // Handle tile style change
  useEffect(() => {
    if (!mapInstanceRef.current) return;
    const map = mapInstanceRef.current;

    // Remove existing tile layer
    map.eachLayer((layer) => {
      if (layer instanceof L.TileLayer) {
        map.removeLayer(layer);
      }
    });

    let tileUrl = 'https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png';
    let attribution = '&copy; OpenStreetMap &copy; CARTO';

    if (mapTileStyle === 'osm') {
      tileUrl = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
      attribution = '&copy; OpenStreetMap contributors';
    } else if (mapTileStyle === 'satellite') {
      tileUrl =
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}';
      attribution = '&copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS';
    }

    L.tileLayer(tileUrl, { attribution, maxZoom: 19 }).addTo(map);
  }, [mapTileStyle]);

  // Update Markers & Polylines whenever resort, attractions, itinerary, or activeRoute change
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !markersLayerRef.current || !routeLayerRef.current) return;

    markersLayerRef.current.clearLayers();
    routeLayerRef.current.clearLayers();

    // 1. Draw radius boundary circle around resort
    if (radiusCircleRef.current) {
      map.removeLayer(radiusCircleRef.current);
    }
    const circle = L.circle([resort.lat, resort.lng], {
      radius: radiusKm * 1000,
      color: '#b48a5e',
      weight: 1.5,
      dashArray: '5, 8',
      fillColor: '#b48a5e',
      fillOpacity: 0.05,
    }).addTo(map);
    radiusCircleRef.current = circle;

    // 2. Add Selected Resort Pin (glowing custom icon)
    const resortIcon = L.divIcon({
      className: 'pulse-marker-container',
      html: `
        <div class="relative flex items-center justify-center">
          <div class="resort-pulse-ring"></div>
          <div class="custom-resort-icon">🏨</div>
        </div>
      `,
      iconSize: [36, 36],
      iconAnchor: [18, 18],
    });

    const resortMarker = L.marker([resort.lat, resort.lng], {
      icon: resortIcon,
      zIndexOffset: 1000,
    });

    resortMarker.bindPopup(`
      <div class="p-1">
        <span class="inline-block px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-100 text-amber-900 border border-amber-300">
          SELECTED BASE RESORT
        </span>
        <h4 class="font-bold text-sm text-stone-900 mt-1">${resort.name}</h4>
        <p class="text-xs text-stone-600 mt-0.5">${'address' in resort ? resort.address : 'Custom Starting Point'}</p>
        <div class="text-[11px] text-stone-500 font-mono mt-1">
          📍 ${resort.lat.toFixed(5)}, ${resort.lng.toFixed(5)}
        </div>
      </div>
    `);
    markersLayerRef.current.addLayer(resortMarker);

    // Map bounds collector
    const latLngsToFit: L.LatLngExpression[] = [[resort.lat, resort.lng]];

    // 3. Map Stop Orders if Itinerary is active
    const stopOrderMap = new Map<string, number>();
    if (itinerary && itinerary.stops.length > 0) {
      itinerary.stops.forEach((s) => {
        stopOrderMap.set(s.attraction.id, s.stop_order);
      });
    }

    // 4. Add Attraction Pins
    const filteredAttractions =
      selectedCategory === 'all'
        ? attractions
        : attractions.filter((a) => a.category_id === selectedCategory);

    filteredAttractions.forEach((attraction) => {
      latLngsToFit.push([attraction.lat, attraction.lng]);
      const stopOrder = stopOrderMap.get(attraction.id);

      const categoryObj = SEED_CATEGORIES.find(
        (c) => c.id === attraction.category_id
      );
      const catColor = categoryObj ? categoryObj.color : '#059669';

      let markerHtml = '';
      if (stopOrder !== undefined) {
        // Numbered Stop Marker
        markerHtml = `
          <div class="custom-stop-icon" style="background: ${catColor};">
            ${stopOrder}
          </div>
        `;
      } else {
        // Standard Categorized Marker
        markerHtml = `
          <div class="custom-attraction-icon" style="background: ${catColor};">
            📍
          </div>
        `;
      }

      const icon = L.divIcon({
        className: 'custom-marker-wrapper',
        html: markerHtml,
        iconSize: [32, 32],
        iconAnchor: [16, 16],
      });

      const marker = L.marker([attraction.lat, attraction.lng], { icon });

      // Build interactive popup
      const popupDiv = document.createElement('div');
      popupDiv.className = 'p-1 min-w-[210px]';
      popupDiv.innerHTML = `
        <div class="flex items-center gap-1.5 mb-1">
          <span class="px-1.5 py-0.5 rounded text-[10px] font-bold text-white uppercase tracking-wider" style="background: ${catColor}">
            ${categoryObj?.name || attraction.category_id}
          </span>
          ${stopOrder !== undefined ? `<span class="px-1.5 py-0.5 rounded text-[10px] font-bold bg-green-100 text-green-800">STOP #${stopOrder}</span>` : ''}
        </div>
        <h4 class="font-bold text-sm text-stone-900 leading-snug">${attraction.name}</h4>
        <div class="text-xs text-stone-600 mt-1 flex items-center gap-2">
          <span>⭐ ${attraction.rating} (${attraction.review_count || 100})</span>
          <span>•</span>
          <span>${attraction.is_free_entry ? 'Free' : `₹${attraction.entry_fee_domestic}`}</span>
        </div>
        ${
          attraction.road_distance_km
            ? `<div class="mt-1 text-xs text-brand-700 font-semibold flex items-center gap-1">
                🚗 ${attraction.road_distance_km} km road distance (~${attraction.travel_time_mins} mins)
              </div>`
            : ''
        }
        <div class="mt-2.5 flex items-center gap-1.5">
          <button id="pop-detail-btn-${attraction.id}" class="flex-1 px-2 py-1 text-xs font-semibold bg-stone-100 hover:bg-stone-200 text-stone-800 rounded transition cursor-pointer">
            Full Details
          </button>
          <button id="pop-route-btn-${attraction.id}" class="flex-1 px-2 py-1 text-xs font-semibold bg-brand-600 hover:bg-brand-700 text-white rounded transition cursor-pointer">
            View Route
          </button>
        </div>
      `;

      marker.bindPopup(popupDiv);
      marker.on('popupopen', () => {
        const detailBtn = document.getElementById(
          `pop-detail-btn-${attraction.id}`
        );
        const routeBtn = document.getElementById(
          `pop-route-btn-${attraction.id}`
        );

        if (detailBtn) {
          detailBtn.onclick = () => onSelectAttraction(attraction);
        }
        if (routeBtn) {
          routeBtn.onclick = () => onCalculateRouteToAttraction(attraction);
        }
      });

      markersLayerRef.current?.addLayer(marker);
    });

    // 5. Draw Active Route Polyline (if user clicked "View Route")
    if (activeRoute && activeRoute.geometry.length > 0) {
      const polyline = L.polyline(activeRoute.geometry, {
        color: '#dc2626',
        weight: 5,
        opacity: 0.9,
        lineCap: 'round',
        lineJoin: 'round',
      });

      polyline.bindPopup(`
        <div class="p-1">
          <div class="text-[10px] font-bold text-red-700 uppercase">DIRECT ROUTE</div>
          <div class="font-bold text-xs text-stone-900 mt-0.5">${activeRoute.origin_name} &rarr; ${activeRoute.destination_name}</div>
          <div class="text-xs text-stone-700 mt-1">
            <strong>${activeRoute.distance_km} km</strong> road driving (~${activeRoute.duration_mins} mins)
          </div>
          <div class="text-[11px] text-stone-500 mt-1">Provider: ${activeRoute.provider.toUpperCase()}</div>
        </div>
      `);

      routeLayerRef.current.addLayer(polyline);
      // Fit to active route
      map.fitBounds(polyline.getBounds(), { padding: [40, 40] });
      return;
    }

    // 6. Draw Full Itinerary Sequence Polylines (if itinerary is active)
    if (itinerary && itinerary.stops.length > 0) {
      const routePoints: [number, number][] = [
        [resort.lat, resort.lng],
        ...itinerary.stops.map((s) => [s.attraction.lat, s.attraction.lng] as [number, number]),
        [resort.lat, resort.lng], // Return to resort loop
      ];

      const tourPolyline = L.polyline(routePoints, {
        color: '#15803d',
        weight: 4,
        dashArray: '6, 6',
        opacity: 0.85,
      });

      tourPolyline.bindPopup(`
        <div class="p-1">
          <div class="text-[10px] font-bold text-green-700 uppercase">FULL DAY CIRCUIT</div>
          <div class="font-bold text-xs text-stone-900">${itinerary.title}</div>
          <div class="text-xs text-stone-700 mt-1">
            Total ${itinerary.total_distance_km} km • ${itinerary.stops.length} stops
          </div>
        </div>
      `);

      routeLayerRef.current.addLayer(tourPolyline);
    }

    // 7. Auto-fit bounds if we have points and not zoomed on single route
    if (latLngsToFit.length > 1 && !activeRoute) {
      const bounds = L.latLngBounds(latLngsToFit as [number, number][]);
      map.fitBounds(bounds, { padding: [35, 35], maxZoom: 14 });
    }
  }, [
    resort,
    attractions,
    itinerary,
    activeRoute,
    selectedCategory,
    radiusKm,
  ]);

  const toggleFullscreen = () => {
    if (!mapContainerRef.current) return;
    if (!isFullscreen) {
      if (mapContainerRef.current.requestFullscreen) {
        mapContainerRef.current.requestFullscreen();
      }
      setIsFullscreen(true);
    } else {
      if (document.exitFullscreen) {
        document.exitFullscreen();
      }
      setIsFullscreen(false);
    }
  };

  const resetView = () => {
    if (mapInstanceRef.current) {
      mapInstanceRef.current.setView([resort.lat, resort.lng], 13);
    }
  };

  return (
    <div
      className={`relative w-full rounded-2xl overflow-hidden border border-stone-200 shadow-md ${
        isFullscreen ? 'fixed inset-0 z-50 rounded-none' : 'h-[620px]'
      }`}
    >
      {/* Leaflet DOM Node */}
      <div ref={mapContainerRef} className="w-full h-full" />

      {/* Top Floating Controls */}
      <div className="absolute top-3 left-3 right-3 z-20 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Category Filter Pills on Map */}
        <div className="flex items-center gap-1.5 bg-white/90 backdrop-blur-md px-2.5 py-1.5 rounded-xl shadow-md border border-stone-200/80 pointer-events-auto overflow-x-auto max-w-full no-scrollbar text-xs">
          <Filter className="w-3.5 h-3.5 text-stone-500 shrink-0 mr-1" />
          <button
            onClick={() => setSelectedCategory('all')}
            className={`px-2 py-0.5 rounded-md transition font-medium ${
              selectedCategory === 'all'
                ? 'bg-stone-900 text-white'
                : 'text-stone-600 hover:bg-stone-100'
            }`}
          >
            All ({attractions.length})
          </button>
          {SEED_CATEGORIES.slice(0, 5).map((cat) => {
            const count = attractions.filter((a) => a.category_id === cat.id).length;
            if (count === 0) return null;
            return (
              <button
                key={cat.id}
                onClick={() => setSelectedCategory(cat.id)}
                className={`px-2 py-0.5 rounded-md transition whitespace-nowrap font-medium ${
                  selectedCategory === cat.id
                    ? 'text-white'
                    : 'text-stone-600 hover:bg-stone-100'
                }`}
                style={{
                  backgroundColor:
                    selectedCategory === cat.id ? cat.color : undefined,
                }}
              >
                {cat.name.split(' ')[0]} ({count})
              </button>
            );
          })}
        </div>

        {/* Action Controls: Tile Style, Recenter, Fullscreen */}
        <div className="flex items-center gap-1.5 bg-white/90 backdrop-blur-md p-1 rounded-xl shadow-md border border-stone-200/80 pointer-events-auto">
          {/* Tile Selector */}
          <select
            value={mapTileStyle}
            onChange={(e) => setMapTileStyle(e.target.value as any)}
            className="text-xs bg-transparent text-stone-700 font-medium px-2 py-1 rounded focus:outline-none cursor-pointer"
          >
            <option value="voyager">Voyager Clean</option>
            <option value="osm">OpenStreetMap</option>
            <option value="satellite">Satellite Imagery</option>
          </select>

          <button
            onClick={resetView}
            className="p-1.5 text-stone-600 hover:text-stone-900 hover:bg-stone-100 rounded-lg transition"
            title="Recenter on Resort"
          >
            <RotateCcw className="w-4 h-4" />
          </button>

          <button
            onClick={toggleFullscreen}
            className="p-1.5 text-stone-600 hover:text-stone-900 hover:bg-stone-100 rounded-lg transition"
            title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Map'}
          >
            {isFullscreen ? (
              <Minimize2 className="w-4 h-4" />
            ) : (
              <Maximize2 className="w-4 h-4" />
            )}
          </button>
        </div>
      </div>

      {/* Active Route Floating Card (When a route is displayed) */}
      {activeRoute && (
        <div className="absolute bottom-4 left-4 z-20 max-w-sm bg-white/95 backdrop-blur-md p-3.5 rounded-xl shadow-xl border border-stone-200">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[10px] font-bold text-red-700 bg-red-100 px-2 py-0.5 rounded-full uppercase">
              Active Driving Route
            </span>
            <span className="text-[11px] text-stone-500 font-mono">
              Via OSRM Road Network
            </span>
          </div>
          <h4 className="font-bold text-sm text-stone-900 mt-1">
            {activeRoute.origin_name} &rarr; {activeRoute.destination_name}
          </h4>
          <div className="flex items-center gap-3 text-xs text-stone-700 mt-2 font-medium">
            <span className="flex items-center gap-1 text-red-600 font-bold">
              <Car className="w-3.5 h-3.5" />
              {activeRoute.distance_km} km
            </span>
            <span className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-stone-400" />
              ~{activeRoute.duration_mins} mins
            </span>
          </div>

          {activeRoute.instructions && activeRoute.instructions.length > 0 && (
            <div className="mt-2.5 pt-2 border-t border-stone-100 max-h-24 overflow-y-auto text-[11px] text-stone-600 space-y-1">
              {activeRoute.instructions.slice(0, 3).map((step, idx) => (
                <div key={idx} className="flex items-start gap-1">
                  <span className="text-stone-400 font-bold">{idx + 1}.</span>
                  <span>{step}</span>
                </div>
              ))}
              {activeRoute.instructions.length > 3 && (
                <div className="text-[10px] text-stone-400 italic">
                  + {activeRoute.instructions.length - 3} more maneuvers
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Map Legend */}
      <div className="absolute bottom-4 right-14 z-20 bg-white/85 backdrop-blur-sm px-2.5 py-1.5 rounded-lg shadow-sm border border-stone-200 text-[11px] text-stone-600 flex items-center gap-3 hidden sm:flex">
        <div className="flex items-center gap-1">
          <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block"></span>
          <span>Resort</span>
        </div>
        <div className="flex items-center gap-1">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-600 inline-block"></span>
          <span>Attractions</span>
        </div>
        {itinerary && (
          <div className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-full bg-green-700 inline-block"></span>
            <span>Trip Stops</span>
          </div>
        )}
      </div>
    </div>
  );
};
