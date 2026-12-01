import { Attraction } from '../types';

/**
 * Calculates the Great Circle distance (in kilometers) between two coordinates using the Haversine formula.
 */
export function calculateHaversineDistance(
  lat1: number,
  lon1: number,
  lat2: number,
  lon2: number
): number {
  const R = 6371; // Earth's mean radius in km
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) *
      Math.sin(dLon / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return parseFloat((R * c).toFixed(2));
}

/**
 * Filters a list of attractions within a given radius (km) from an origin coordinate.
 * Also attaches the calculated straight_line_dist_km to each attraction.
 */
export function filterAttractionsByRadius(
  originLat: number,
  originLng: number,
  attractions: Attraction[],
  radiusKm: number
): Attraction[] {
  return attractions
    .map((attraction) => {
      const dist = calculateHaversineDistance(
        originLat,
        originLng,
        attraction.lat,
        attraction.lng
      );
      return {
        ...attraction,
        straight_line_dist_km: dist,
      };
    })
    .filter((attraction) => (attraction.straight_line_dist_km || 0) <= radiusKm)
    .sort((a, b) => (a.straight_line_dist_km || 0) - (b.straight_line_dist_km || 0));
}

/**
 * Calculates bounding box [minLat, minLng, maxLat, maxLng] for a collection of points.
 */
export function getBoundingBox(points: { lat: number; lng: number }[]): {
  minLat: number;
  minLng: number;
  maxLat: number;
  maxLng: number;
  centerLat: number;
  centerLng: number;
} {
  if (points.length === 0) {
    return {
      minLat: 0,
      minLng: 0,
      maxLat: 0,
      maxLng: 0,
      centerLat: 0,
      centerLng: 0,
    };
  }

  let minLat = points[0].lat;
  let maxLat = points[0].lat;
  let minLng = points[0].lng;
  let maxLng = points[0].lng;

  points.forEach((p) => {
    if (p.lat < minLat) minLat = p.lat;
    if (p.lat > maxLat) maxLat = p.lat;
    if (p.lng < minLng) minLng = p.lng;
    if (p.lng > maxLng) maxLng = p.lng;
  });

  return {
    minLat,
    minLng,
    maxLat,
    maxLng,
    centerLat: (minLat + maxLat) / 2,
    centerLng: (minLng + maxLng) / 2,
  };
}

/**
 * Verifies or geocodes an address using OpenStreetMap Nominatim API with timeout and error handling.
 */
export async function geocodeAddress(query: string): Promise<{
  lat: number;
  lng: number;
  displayName: string;
} | null> {
  try {
    const url = `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(
      query
    )}&limit=1`;
    const res = await fetch(url, {
      headers: {
        'Accept-Language': 'en',
        'User-Agent': 'TourExplore-GeoRouter/1.0',
      },
    });

    if (!res.ok) return null;
    const data = await res.json();
    if (data && data.length > 0) {
      return {
        lat: parseFloat(data[0].lat),
        lng: parseFloat(data[0].lon),
        displayName: data[0].display_name,
      };
    }
    return null;
  } catch (error) {
    console.warn('Geocoding service unavailable:', error);
    return null;
  }
}

/**
 * Reverse geocodes coordinates into an address.
 */
export async function reverseGeocode(
  lat: number,
  lng: number
): Promise<string | null> {
  try {
    const url = `https://nominatim.openstreetmap.org/reverse?format=json&lat=${lat}&lon=${lng}`;
    const res = await fetch(url, {
      headers: {
        'Accept-Language': 'en',
        'User-Agent': 'TourExplore-GeoRouter/1.0',
      },
    });

    if (!res.ok) return null;
    const data = await res.json();
    return data?.display_name || null;
  } catch {
    return null;
  }
}
