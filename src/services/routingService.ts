import { RouteResult, RouteMatrix, TravelMode } from '../types';
import { calculateHaversineDistance } from './geoService';

const OSRM_BASE_URL =
  (typeof import.meta !== 'undefined' && import.meta.env?.VITE_OSRM_API_URL) ||
  'https://router.project-osrm.org';

// In-memory cache for fast lookups
const routeCache = new Map<string, RouteResult>();
const matrixCache = new Map<string, RouteMatrix>();

/**
 * Maps application travel modes to OSRM profiles
 */
function getOsrmProfile(mode: TravelMode): string {
  switch (mode) {
    case 'cycling':
      return 'bike';
    case 'walking':
      return 'foot';
    case 'driving':
    case 'auto':
    case 'van':
    default:
      return 'driving';
  }
}

/**
 * Computes speed modifier based on travel mode
 */
function getSpeedModifier(mode: TravelMode): number {
  switch (mode) {
    case 'walking':
      return 1.0;
    case 'cycling':
      return 1.0;
    case 'auto':
      return 1.15; // Auto rickshaw slightly slower than car on open roads
    case 'van':
      return 1.1;
    case 'driving':
    default:
      return 1.0;
  }
}

/**
 * Generates intermediate curved coordinates for fallback route geometries
 */
function generateSyntheticCurve(
  origin: { lat: number; lng: number },
  dest: { lat: number; lng: number },
  numPoints: number = 8
): [number, number][] {
  const points: [number, number][] = [];
  const midLat = (origin.lat + dest.lat) / 2;
  const midLng = (origin.lng + dest.lng) / 2;
  const perpLat = -(dest.lng - origin.lng) * 0.12;
  const perpLng = (dest.lat - origin.lat) * 0.12;

  for (let i = 0; i <= numPoints; i++) {
    const t = i / numPoints;
    // Quadratic bezier curve
    const lat =
      (1 - t) * (1 - t) * origin.lat +
      2 * (1 - t) * t * (midLat + perpLat) +
      t * t * dest.lat;
    const lng =
      (1 - t) * (1 - t) * origin.lng +
      2 * (1 - t) * t * (midLng + perpLng) +
      t * t * dest.lng;
    points.push([parseFloat(lat.toFixed(6)), parseFloat(lng.toFixed(6))]);
  }
  return points;
}

/**
 * Calculates a single real road route between two points using OSRM with automatic fallback.
 */
export async function calculateRoute(
  origin: { id: string; name: string; lat: number; lng: number },
  destination: { id: string; name: string; lat: number; lng: number },
  travelMode: TravelMode = 'driving'
): Promise<RouteResult> {
  const cacheKey = `${origin.lat.toFixed(5)},${origin.lng.toFixed(5)}->${destination.lat.toFixed(5)},${destination.lng.toFixed(5)}_${travelMode}`;

  if (routeCache.has(cacheKey)) {
    const cached = routeCache.get(cacheKey)!;
    return {
      ...cached,
      origin_id: origin.id,
      destination_id: destination.id,
      origin_name: origin.name,
      destination_name: destination.name,
    };
  }

  const profile = getOsrmProfile(travelMode);
  const coords = `${origin.lng},${origin.lat};${destination.lng},${destination.lat}`;
  const url = `${OSRM_BASE_URL}/route/v1/${profile}/${coords}?overview=full&geometries=geojson&steps=true`;

  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 6500);

    const response = await fetch(url, { signal: controller.signal });
    clearTimeout(timeoutId);

    if (response.ok) {
      const data = await response.json();
      if (data.code === 'Ok' && data.routes && data.routes.length > 0) {
        const primaryRoute = data.routes[0];
        const distanceKm = parseFloat((primaryRoute.distance / 1000).toFixed(2));
        const rawMins = Math.round(primaryRoute.duration / 60);
        const durationMins = Math.max(
          1,
          Math.round(rawMins * getSpeedModifier(travelMode))
        );

        // Convert GeoJSON [lng, lat] to Leaflet [lat, lng]
        const geometry: [number, number][] = (
          primaryRoute.geometry.coordinates as [number, number][]
        ).map(([lng, lat]) => [lat, lng]);

        // Extract human-readable turn instructions
        const instructions: string[] = [];
        if (primaryRoute.legs && primaryRoute.legs[0]?.steps) {
          primaryRoute.legs[0].steps.forEach((step: any) => {
            if (step.maneuver && step.maneuver.type) {
              const modifier = step.maneuver.modifier
                ? ` ${step.maneuver.modifier}`
                : '';
              const roadName = step.name ? ` onto ${step.name}` : '';
              const distText =
                step.distance > 0 ? ` (${Math.round(step.distance)}m)` : '';
              const instruction = `${step.maneuver.type}${modifier}${roadName}${distText}`;
              instructions.push(
                instruction.charAt(0).toUpperCase() + instruction.slice(1)
              );
            }
          });
        }

        const result: RouteResult = {
          origin_id: origin.id,
          destination_id: destination.id,
          origin_name: origin.name,
          destination_name: destination.name,
          distance_km: distanceKm,
          duration_mins: durationMins,
          geometry,
          instructions:
            instructions.length > 0
              ? instructions
              : [`Head towards ${destination.name}`],
          travel_mode: travelMode,
          provider: 'osrm',
        };

        routeCache.set(cacheKey, result);
        return result;
      }
    }
  } catch (err) {
    console.warn(`OSRM call failed for ${origin.name} -> ${destination.name}, using road curve model:`, err);
  }

  // Realistic Fallback: road factor 1.28x Great Circle distance
  const straightDist = calculateHaversineDistance(
    origin.lat,
    origin.lng,
    destination.lat,
    destination.lng
  );
  const roadDist = parseFloat((straightDist * 1.28).toFixed(2));

  // Speed estimation based on mode
  let avgSpeedKmh = 40; // car
  if (travelMode === 'walking') avgSpeedKmh = 4.5;
  else if (travelMode === 'cycling') avgSpeedKmh = 14;
  else if (travelMode === 'auto') avgSpeedKmh = 32;

  const durationMins = Math.max(1, Math.round((roadDist / avgSpeedKmh) * 60));
  const syntheticGeometry = generateSyntheticCurve(origin, destination, 10);

  const fallbackResult: RouteResult = {
    origin_id: origin.id,
    destination_id: destination.id,
    origin_name: origin.name,
    destination_name: destination.name,
    distance_km: roadDist,
    duration_mins: durationMins,
    geometry: syntheticGeometry,
    instructions: [
      `Depart from ${origin.name}`,
      `Follow regional connecting road towards ${destination.name} (${roadDist} km)`,
      `Arrive at ${destination.name}`,
    ],
    travel_mode: travelMode,
    provider: 'fallback',
  };

  routeCache.set(cacheKey, fallbackResult);
  return fallbackResult;
}

/**
 * Calculates complete NxN Origin-Destination Route Matrix for a set of locations.
 * Uses OSRM Table API when possible, supplemented by pairwise routes to guarantee full geometry.
 */
export async function calculateRouteMatrix(
  locations: { id: string; name: string; lat: number; lng: number }[],
  travelMode: TravelMode = 'driving'
): Promise<RouteMatrix> {
  const locationIds = locations.map((l) => l.id);
  const cacheKey = `matrix_${locationIds.sort().join('_')}_${travelMode}`;

  if (matrixCache.has(cacheKey)) {
    return matrixCache.get(cacheKey)!;
  }

  const matrix: RouteMatrix['matrix'] = {};

  // Initialize matrix structure
  for (const origin of locations) {
    matrix[origin.id] = {};
    for (const dest of locations) {
      if (origin.id === dest.id) {
        matrix[origin.id][dest.id] = {
          distance_km: 0,
          duration_mins: 0,
          geometry: [[origin.lat, origin.lng]],
        };
      }
    }
  }

  // Attempt OSRM Table API if fewer than 15 locations for batch calculation
  const profile = getOsrmProfile(travelMode);
  let tableSuccess = false;

  if (locations.length <= 15) {
    try {
      const coordsString = locations
        .map((loc) => `${loc.lng},${loc.lat}`)
        .join(';');
      const tableUrl = `${OSRM_BASE_URL}/table/v1/${profile}/${coordsString}?annotations=distance,duration`;

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 7000);
      const res = await fetch(tableUrl, { signal: controller.signal });
      clearTimeout(timeoutId);

      if (res.ok) {
        const data = await res.json();
        if (data.code === 'Ok' && data.distances && data.durations) {
          const speedMod = getSpeedModifier(travelMode);
          for (let i = 0; i < locations.length; i++) {
            const origin = locations[i];
            for (let j = 0; j < locations.length; j++) {
              const dest = locations[j];
              if (i === j) continue;

              const distMeters = data.distances[i][j];
              const durSeconds = data.durations[i][j];

              if (distMeters !== null && durSeconds !== null) {
                const distKm = parseFloat((distMeters / 1000).toFixed(2));
                const durMins = Math.max(
                  1,
                  Math.round((durSeconds / 60) * speedMod)
                );
                matrix[origin.id][dest.id] = {
                  distance_km: distKm,
                  duration_mins: durMins,
                };
              }
            }
          }
          tableSuccess = true;
        }
      }
    } catch (e) {
      console.warn('OSRM Table API unavailable, falling back to pairwise computation', e);
    }
  }

  // Fill in any missing pairs and compute geometries on demand
  for (const origin of locations) {
    for (const dest of locations) {
      if (origin.id === dest.id) continue;

      if (!matrix[origin.id][dest.id] || !matrix[origin.id][dest.id].geometry) {
        // Compute pairwise route
        const route = await calculateRoute(origin, dest, travelMode);
        matrix[origin.id][dest.id] = {
          distance_km: route.distance_km,
          duration_mins: route.duration_mins,
          geometry: route.geometry,
        };
      }
    }
  }

  const result: RouteMatrix = {
    location_ids: locationIds,
    matrix,
  };

  matrixCache.set(cacheKey, result);
  return result;
}

/**
 * Clears the routing cache (useful for admin or recalculation)
 */
export function clearRouteCache(): void {
  routeCache.clear();
  matrixCache.clear();
}

/**
 * Returns cache size statistics for dashboard observability
 */
export function getRouteCacheStats(): {
  cachedRoutesCount: number;
  cachedMatricesCount: number;
} {
  return {
    cachedRoutesCount: routeCache.size,
    cachedMatricesCount: matrixCache.size,
  };
}
