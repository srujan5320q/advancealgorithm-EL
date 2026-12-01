import React, { useState } from 'react';
import {
  Layers,
  RotateCw,
  Car,
  Clock,
  Compass,
  ArrowRight,
  ShieldCheck,
  Navigation,
} from 'lucide-react';
import {
  Resort,
  Attraction,
  RouteMatrix,
  RouteResult,
  TravelMode,
} from '../../types';
import { clearRouteCache, getRouteCacheStats } from '../../services/routingService';

interface RouteMatrixViewProps {
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  attractions: Attraction[];
  matrix: RouteMatrix | null;
  isLoading: boolean;
  onRefreshMatrix: () => void;
  onSelectCellRoute: (
    origin: { id: string; name: string; lat: number; lng: number },
    destination: { id: string; name: string; lat: number; lng: number }
  ) => void;
  activeRoute: RouteResult | null;
  travelMode: TravelMode;
}

export const RouteMatrixView: React.FC<RouteMatrixViewProps> = ({
  resort,
  attractions,
  matrix,
  isLoading,
  onRefreshMatrix,
  onSelectCellRoute,
  activeRoute,
  travelMode,
}) => {
  const [selectedCell, setSelectedCell] = useState<{
    originId: string;
    destId: string;
  } | null>(null);

  // Combine resort with attractions (up to 8 locations for legible NxN matrix)
  const displayLocations = [
    { id: resort.id, name: resort.name, lat: resort.lat, lng: resort.lng, isResort: true },
    ...attractions.slice(0, 7).map((a) => ({
      id: a.id,
      name: a.name,
      lat: a.lat,
      lng: a.lng,
      isResort: false,
    })),
  ];

  const cacheStats = getRouteCacheStats();

  const handleCellClick = (
    origin: (typeof displayLocations)[0],
    dest: (typeof displayLocations)[0]
  ) => {
    if (origin.id === dest.id) return;
    setSelectedCell({ originId: origin.id, destId: dest.id });
    onSelectCellRoute(origin, dest);
  };

  return (
    <div className="space-y-6">
      {/* Header Bar */}
      <div className="bg-white p-5 rounded-2xl border border-stone-200 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-earth-100 text-earth-800">
              <Layers className="w-5 h-5 text-earth-800" />
            </span>
            <h2 className="text-xl font-bold font-serif text-stone-900">
              Full Origin-Destination Route Matrix
            </h2>
          </div>
          <p className="text-xs text-stone-500 mt-1">
            Real road distance (km) and driving duration (mins) computed via <strong>OSRM Routing Engine</strong> across all locations.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-xs text-stone-500 hidden sm:block font-mono">
            {cacheStats.cachedRoutesCount} routes cached in memory
          </div>

          <button
            onClick={() => {
              clearRouteCache();
              onRefreshMatrix();
            }}
            disabled={isLoading}
            className="px-4 py-2 bg-stone-100 hover:bg-stone-200 text-stone-800 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition disabled:opacity-50 cursor-pointer"
          >
            <RotateCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
            {isLoading ? 'Calculating Matrix...' : 'Recalculate Matrix'}
          </button>
        </div>
      </div>

      {/* Interactive Matrix Table */}
      <div className="bg-white rounded-2xl border border-stone-200 shadow-xs overflow-hidden">
        <div className="p-4 border-b border-stone-100 bg-stone-50/50 flex items-center justify-between">
          <span className="text-xs font-bold text-stone-700 uppercase tracking-wider flex items-center gap-2">
            <Car className="w-4 h-4 text-brand-600" />
            Road Distance & Travel Times (Mode: {travelMode.toUpperCase()})
          </span>
          <span className="text-[11px] text-stone-400 italic">
            Click any cell to visualize its driving geometry on the map
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="bg-stone-100/70 border-b border-stone-200">
                <th className="p-3.5 font-bold text-stone-700 min-w-[180px] sticky left-0 bg-stone-100">
                  Origin \ Destination
                </th>
                {displayLocations.map((col) => (
                  <th
                    key={col.id}
                    className="p-3 font-semibold text-stone-800 min-w-[120px] text-center"
                  >
                    <div className="truncate max-w-[120px]" title={col.name}>
                      {col.isResort ? `🏨 ${col.name.split(',')[0]}` : col.name}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-100">
              {displayLocations.map((row) => (
                <tr key={row.id} className="hover:bg-stone-50/70 transition">
                  {/* Row Header (Origin) */}
                  <td className="p-3.5 font-bold text-stone-800 sticky left-0 bg-white/95 backdrop-blur-xs border-r border-stone-200">
                    <div className="flex items-center gap-1.5 truncate max-w-[170px]" title={row.name}>
                      {row.isResort ? (
                        <span className="text-amber-600">🏨</span>
                      ) : (
                        <span className="text-emerald-600">📍</span>
                      )}
                      <span className="truncate">{row.name}</span>
                    </div>
                  </td>

                  {/* Matrix Cells */}
                  {displayLocations.map((col) => {
                    const isDiagonal = row.id === col.id;
                    const cellData = matrix?.matrix?.[row.id]?.[col.id];
                    const isSelected =
                      selectedCell?.originId === row.id &&
                      selectedCell?.destId === col.id;

                    if (isDiagonal) {
                      return (
                        <td
                          key={col.id}
                          className="p-3 text-center bg-stone-50 text-stone-300 font-mono text-[11px]"
                        >
                          —
                        </td>
                      );
                    }

                    const dist = cellData ? cellData.distance_km : '...';
                    const dur = cellData ? cellData.duration_mins : '...';

                    return (
                      <td
                        key={col.id}
                        onClick={() => handleCellClick(row, col)}
                        className={`p-3 text-center cursor-pointer transition ${
                          isSelected
                            ? 'bg-brand-100 ring-2 ring-brand-500 font-bold'
                            : 'hover:bg-earth-100/60'
                        }`}
                        title={`Click to inspect route from ${row.name} to ${col.name}`}
                      >
                        <div className="font-bold text-stone-900">
                          {dist} km
                        </div>
                        <div className="text-[10px] text-stone-500 mt-0.5">
                          ~{dur} mins
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Cell Direct Inspector Card */}
      {activeRoute && (
        <div className="bg-white p-5 rounded-2xl border border-brand-200 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-3 rounded-xl bg-brand-50 text-brand-800 border border-brand-200">
              <Navigation className="w-5 h-5 text-brand-700" />
            </div>
            <div>
              <span className="text-[10px] font-bold text-brand-700 uppercase tracking-wider">
                Direct Route Inspected
              </span>
              <h3 className="font-bold text-sm text-stone-900 mt-0.5 flex items-center gap-2">
                <span>{activeRoute.origin_name}</span>
                <ArrowRight className="w-3.5 h-3.5 text-stone-400" />
                <span>{activeRoute.destination_name}</span>
              </h3>
              <p className="text-xs text-stone-500 mt-0.5">
                Actual road driving: <strong>{activeRoute.distance_km} km</strong> • Estimated duration: <strong>{activeRoute.duration_mins} mins</strong> (Provider: {activeRoute.provider.toUpperCase()})
              </p>
            </div>
          </div>

          <div className="text-xs text-stone-600 bg-stone-50 px-3 py-2 rounded-xl border border-stone-200">
            {activeRoute.instructions?.length || 0} step-by-step turn instructions loaded on Interactive Map.
          </div>
        </div>
      )}
    </div>
  );
};
