import {
  Attraction,
  Resort,
  RouteMatrix,
  Itinerary,
  ItineraryStop,
  TravelMode,
  TravelPreference,
} from '../types';

/**
 * Converts a "HH:MM" string (24-hour) to minutes from midnight
 */
export function timeToMinutes(timeStr: string): number {
  if (!timeStr) return 0;
  const parts = timeStr.split(':');
  const hours = parseInt(parts[0], 10) || 0;
  const minutes = parseInt(parts[1], 10) || 0;
  return hours * 60 + minutes;
}

/**
 * Converts minutes from midnight into 12-hour AM/PM format (e.g. "09:45 AM")
 */
export function minutesToTimeString(totalMinutes: number): string {
  const normMinutes = Math.floor(totalMinutes) % (24 * 60);
  const hours24 = Math.floor(normMinutes / 60);
  const mins = normMinutes % 60;
  const period = hours24 >= 12 ? 'PM' : 'AM';
  const hours12 = hours24 % 12 === 0 ? 12 : hours24 % 12;
  const minsStr = mins < 10 ? `0${mins}` : `${mins}`;
  return `${hours12}:${minsStr} ${period}`;
}

/**
 * Adjusts visiting duration in minutes based on user preference and category
 */
export function getAdjustedVisitDuration(
  attraction: Attraction,
  preference: TravelPreference
): number {
  let base = attraction.recommended_duration_mins || 60;
  switch (preference) {
    case 'relaxed':
      return Math.round(base * 1.3);
    case 'maximum':
      return Math.max(25, Math.round(base * 0.7));
    case 'historical':
      if (
        attraction.category_id === 'monuments' ||
        attraction.category_id === 'museums' ||
        attraction.category_id === 'temples'
      ) {
        return Math.round(base * 1.35);
      }
      return Math.round(base * 0.9);
    case 'nature':
      if (
        attraction.category_id === 'nature' ||
        attraction.category_id === 'waterfalls' ||
        attraction.category_id === 'adventure' ||
        attraction.category_id === 'beaches'
      ) {
        return Math.round(base * 1.35);
      }
      return Math.round(base * 0.9);
    case 'family':
      return Math.round(base * 1.15);
    case 'balanced':
    default:
      return base;
  }
}

/**
 * Calculates total road distance for a specific visiting sequence
 */
function calculateSequenceDistance(
  resortId: string,
  attractionIds: string[],
  matrix: RouteMatrix['matrix']
): number {
  if (attractionIds.length === 0) return 0;
  let dist = 0;

  // Resort -> First Attraction
  dist += matrix[resortId]?.[attractionIds[0]]?.distance_km || 0;

  // Between attractions
  for (let i = 0; i < attractionIds.length - 1; i++) {
    const fromId = attractionIds[i];
    const toId = attractionIds[i + 1];
    dist += matrix[fromId]?.[toId]?.distance_km || 0;
  }

  // Last Attraction -> Return to Resort
  const lastId = attractionIds[attractionIds.length - 1];
  dist += matrix[lastId]?.[resortId]?.distance_km || 0;

  return parseFloat(dist.toFixed(2));
}

/**
 * Nearest-Neighbor TSP Heuristic
 */
function nearestNeighborSequence(
  resortId: string,
  attractionIds: string[],
  matrix: RouteMatrix['matrix']
): string[] {
  if (attractionIds.length <= 1) return [...attractionIds];

  const unvisited = new Set(attractionIds);
  const sequence: string[] = [];
  let current = resortId;

  while (unvisited.size > 0) {
    let nearestId = '';
    let minDistance = Infinity;

    for (const candidateId of unvisited) {
      const dist = matrix[current]?.[candidateId]?.distance_km ?? Infinity;
      if (dist < minDistance) {
        minDistance = dist;
        nearestId = candidateId;
      }
    }

    if (nearestId) {
      sequence.push(nearestId);
      unvisited.delete(nearestId);
      current = nearestId;
    } else {
      // Fallback in case of disconnected entry
      const remaining = Array.from(unvisited);
      sequence.push(remaining[0]);
      unvisited.delete(remaining[0]);
    }
  }

  return sequence;
}

/**
 * 2-Opt Edge Exchange Optimization
 * Untangles crossings and shortens route circuit
 */
function twoOptOptimize(
  resortId: string,
  initialSequence: string[],
  matrix: RouteMatrix['matrix']
): string[] {
  let bestSequence = [...initialSequence];
  let bestDist = calculateSequenceDistance(resortId, bestSequence, matrix);
  let improved = true;
  let iteration = 0;
  const maxIterations = 60;

  while (improved && iteration < maxIterations) {
    improved = false;
    iteration++;

    for (let i = 0; i < bestSequence.length - 1; i++) {
      for (let k = i + 1; k < bestSequence.length; k++) {
        // Construct 2-opt reversed subsegment
        const candidateSequence = [
          ...bestSequence.slice(0, i),
          ...bestSequence.slice(i, k + 1).reverse(),
          ...bestSequence.slice(k + 1),
        ];

        const candidateDist = calculateSequenceDistance(
          resortId,
          candidateSequence,
          matrix
        );

        if (candidateDist < bestDist - 0.05) {
          bestSequence = candidateSequence;
          bestDist = candidateDist;
          improved = true;
          break;
        }
      }
      if (improved) break;
    }
  }

  return bestSequence;
}

/**
 * Assembles a complete time-based itinerary from an ordered sequence of attractions
 */
export function buildItineraryFromSequence(
  resort: Resort | { id: string; name: string; lat: number; lng: number },
  orderedAttractions: Attraction[],
  matrix: RouteMatrix['matrix'],
  options: {
    travelDate: string;
    departureTime: string; // "08:30"
    travelMode: TravelMode;
    travelPreference: TravelPreference;
    partySize: number;
    isOptimized: boolean;
  }
): Itinerary {
  const departureMinutes = timeToMinutes(options.departureTime || '08:30');
  let currentMinutes = departureMinutes;
  let prevLocationId = resort.id;
  const stops: ItineraryStop[] = [];

  let totalTravelTimeMins = 0;
  let totalSightseeingTimeMins = 0;
  let totalDistanceKm = 0;

  for (let i = 0; i < orderedAttractions.length; i++) {
    const attraction = orderedAttractions[i];
    const roadDist =
      matrix[prevLocationId]?.[attraction.id]?.distance_km || 5.0;
    const travelTime =
      matrix[prevLocationId]?.[attraction.id]?.duration_mins || 15;

    totalDistanceKm += roadDist;
    totalTravelTimeMins += travelTime;

    // Travel to stop
    currentMinutes += travelTime;
    const arrivalTimeStr = minutesToTimeString(currentMinutes);

    // Opening hours validation
    const openingMins = timeToMinutes(attraction.opening_time || '08:00');
    const closingMins = timeToMinutes(attraction.closing_time || '18:00');

    let isClosed = false;
    let warningMsg: string | undefined;

    if (currentMinutes < openingMins) {
      isClosed = true;
      warningMsg = `Arriving before opening (${attraction.opening_time}). Gate opens in ${
        openingMins - currentMinutes
      } mins.`;
      // Tourists wait until opening
      currentMinutes = openingMins;
    } else if (currentMinutes >= closingMins) {
      isClosed = true;
      warningMsg = `Arriving after closing hours (${attraction.closing_time})!`;
    }

    // Midday Lunch Break Insertion (If passing 1:00 PM and not yet had lunch)
    if (currentMinutes >= 780 && currentMinutes <= 840 && i > 0 && i < orderedAttractions.length - 1) {
      // Insert a 45 min relaxed food pause
      currentMinutes += 45;
    }

    const durationMins = getAdjustedVisitDuration(
      attraction,
      options.travelPreference
    );
    totalSightseeingTimeMins += durationMins;

    // Sightseeing at stop
    currentMinutes += durationMins;
    const departureTimeStr = minutesToTimeString(currentMinutes);

    if (currentMinutes > closingMins && !isClosed) {
      isClosed = true;
      warningMsg = `Visit concludes after closing time (${attraction.closing_time}). Consider shortening duration.`;
    }

    stops.push({
      stop_order: i + 1,
      attraction,
      arrival_time: arrivalTimeStr,
      visiting_duration_mins: durationMins,
      departure_time: departureTimeStr,
      distance_from_prev_km: roadDist,
      travel_time_from_prev_mins: travelTime,
      is_closed_warning: isClosed,
      warning_message: warningMsg,
    });

    prevLocationId = attraction.id;
  }

  // Return journey back to selected resort
  const returnDist = matrix[prevLocationId]?.[resort.id]?.distance_km || 5.0;
  const returnTravelTime =
    matrix[prevLocationId]?.[resort.id]?.duration_mins || 15;

  totalDistanceKm += returnDist;
  totalTravelTimeMins += returnTravelTime;
  currentMinutes += returnTravelTime;
  const returnArrivalStr = minutesToTimeString(currentMinutes);

  return {
    id: `itin_${Date.now()}_${Math.random().toString(36).substring(2, 7)}`,
    title: `${orderedAttractions.length}-Stop Exploration from ${resort.name}`,
    resort_id: resort.id,
    resort_name: resort.name,
    start_lat: resort.lat,
    start_lng: resort.lng,
    travel_date: options.travelDate,
    departure_time: options.departureTime,
    travel_mode: options.travelMode,
    travel_preference: options.travelPreference,
    travelPreference: options.travelPreference,
    party_size: options.partySize,
    stops,
    return_stop: {
      arrival_time: returnArrivalStr,
      distance_km: returnDist,
      duration_mins: returnTravelTime,
    },
    total_distance_km: parseFloat(totalDistanceKm.toFixed(2)),
    total_travel_time_mins: totalTravelTimeMins,
    total_sightseeing_time_mins: totalSightseeingTimeMins,
    estimated_budget: 0, // Computed in budget service
    is_optimized: options.isOptimized,
  };
}

/**
 * Optimizes a tour by solving the TSP (Nearest Neighbor + 2-Opt)
 */
export function optimizeAttractionOrder(
  resort: Resort | { id: string; name: string; lat: number; lng: number },
  attractions: Attraction[],
  matrix: RouteMatrix['matrix'],
  options: {
    travelDate: string;
    departureTime: string;
    travelMode: TravelMode;
    travelPreference: TravelPreference;
    partySize: number;
  }
): {
  userItinerary: Itinerary;
  optimizedItinerary: Itinerary;
  distanceSavedKm: number;
  timeSavedMins: number;
  percentImprovement: number;
} {
  const attractionMap = new Map(attractions.map((a) => [a.id, a]));
  const attractionIds = attractions.map((a) => a.id);

  // 1. Build original user-selected itinerary
  const userItinerary = buildItineraryFromSequence(
    resort,
    attractions,
    matrix,
    { ...options, isOptimized: false }
  );

  // 2. Perform Nearest Neighbor + 2-Opt TSP optimization
  const nnSequence = nearestNeighborSequence(resort.id, attractionIds, matrix);
  const optSequenceIds = twoOptOptimize(resort.id, nnSequence, matrix);
  const optAttractions = optSequenceIds
    .map((id) => attractionMap.get(id))
    .filter((a): a is Attraction => a !== undefined);

  // 3. Build optimized itinerary
  const optimizedItinerary = buildItineraryFromSequence(
    resort,
    optAttractions,
    matrix,
    { ...options, isOptimized: true }
  );

  const distanceSaved = Math.max(
    0,
    parseFloat(
      (userItinerary.total_distance_km - optimizedItinerary.total_distance_km).toFixed(2)
    )
  );

  const timeSaved = Math.max(
    0,
    userItinerary.total_travel_time_mins -
      optimizedItinerary.total_travel_time_mins
  );

  const percentImprovement =
    userItinerary.total_distance_km > 0
      ? parseFloat(
          (
            (distanceSaved / userItinerary.total_distance_km) *
            100
          ).toFixed(1)
        )
      : 0;

  return {
    userItinerary,
    optimizedItinerary,
    distanceSavedKm: distanceSaved,
    timeSavedMins: timeSaved,
    percentImprovement,
  };
}
