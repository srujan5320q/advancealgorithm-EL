// ==============================================================================
// TOUR EXPLORE TYPES
// ==============================================================================

export interface Destination {
  id: string;
  name: string;
  state: string;
  country: string;
  center_lat: number;
  center_lng: number;
  description: string;
  image_url: string;
}

export type CategoryId =
  | 'monuments'
  | 'temples'
  | 'nature'
  | 'waterfalls'
  | 'adventure'
  | 'beaches'
  | 'museums'
  | 'parks'
  | 'shopping'
  | 'restaurants'
  | 'entertainment'
  | 'other';

export interface AttractionCategory {
  id: CategoryId;
  name: string;
  icon: string;
  color: string;
  description: string;
}

export interface Resort {
  id: string;
  destination_id: string;
  name: string;
  address: string;
  locality: string;
  city: string;
  district: string;
  state: string;
  country: string;
  postal_code: string;
  lat: number;
  lng: number;
  description: string;
  images: string[];
  contact_phone: string;
  contact_email: string;
  website?: string;
  facilities: string[];
  accommodation_types: string[];
  price_range: string; // e.g. '₹₹₹₹' or '$120 - $240'
  rating: number;
  source: string;
  verified_at: string;
}

export interface Attraction {
  id: string;
  destination_id: string;
  category_id: CategoryId;
  name: string;
  address: string;
  locality: string;
  city: string;
  district: string;
  state: string;
  lat: number;
  lng: number;
  description: string;
  historical_significance?: string;
  highlights: string[];
  images: string[];
  opening_time: string; // "06:00"
  closing_time: string; // "18:00"
  days_open: string[];
  entry_fee_domestic: number;
  entry_fee_foreign: number;
  is_free_entry: boolean;
  recommended_duration_mins: number;
  rating: number;
  review_count: number;
  facilities: string[];
  accessibility: string[];
  contact_phone?: string;
  source: string;
  last_verified: string;
  // Computed dynamically relative to selected resort
  road_distance_km?: number;
  travel_time_mins?: number;
  straight_line_dist_km?: number;
}

export type TravelMode = 'driving' | 'cycling' | 'walking' | 'auto' | 'van';

export type TravelPreference =
  | 'relaxed'
  | 'balanced'
  | 'maximum'
  | 'historical'
  | 'nature'
  | 'family';

export interface RouteStep {
  instruction: string;
  distance_m: number;
  duration_s: number;
}

export interface RouteResult {
  origin_id: string;
  destination_id: string;
  origin_name: string;
  destination_name: string;
  distance_km: number;
  duration_mins: number;
  geometry: [number, number][]; // [lat, lng] array
  instructions?: string[];
  travel_mode: TravelMode;
  provider: 'osrm' | 'fallback';
}

export interface RouteMatrix {
  location_ids: string[];
  matrix: Record<
    string,
    Record<
      string,
      {
        distance_km: number;
        duration_mins: number;
        geometry?: [number, number][];
      }
    >
  >;
}

export interface ItineraryStop {
  stop_order: number;
  attraction: Attraction;
  arrival_time: string; // "09:30 AM"
  visiting_duration_mins: number;
  departure_time: string; // "10:45 AM"
  distance_from_prev_km: number;
  travel_time_from_prev_mins: number;
  is_closed_warning?: boolean;
  warning_message?: string;
}

export interface Itinerary {
  id: string;
  title: string;
  resort_id: string;
  resort_name: string;
  start_lat: number;
  start_lng: number;
  travel_date: string;
  departure_time: string; // "08:30"
  travel_mode: TravelMode;
  travel_preference: TravelPreference;
  travelPreference?: TravelPreference;
  party_size: number;
  stops: ItineraryStop[];
  return_stop: {
    arrival_time: string;
    distance_km: number;
    duration_mins: number;
  };
  total_distance_km: number;
  total_travel_time_mins: number;
  total_sightseeing_time_mins: number;
  estimated_budget: number;
  is_optimized: boolean;
  saved_at?: string;
}

export interface BudgetBreakdown {
  vehicle_type: string;
  fuel_price_per_liter: number;
  vehicle_mileage_kmpl: number;
  fuel_cost: number;
  rental_cost: number;
  entry_fees_total: number;
  parking_fees: number;
  food_budget: number;
  activity_budget: number;
  misc_budget: number;
  total_cost: number;
  is_foreign_tourist: boolean;
}

export interface UserProfile {
  id: string;
  email: string;
  name: string;
  role: 'tourist' | 'admin';
}

export interface ChatMessage {
  id: string;
  sender: 'user' | 'assistant';
  text: string;
  timestamp: string;
  suggested_action?: {
    type: 'add_attraction' | 'set_radius' | 'select_resort' | 'optimize_trip';
    payload: any;
    label: string;
  };
}
