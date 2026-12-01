import { createClient, SupabaseClient } from '@supabase/supabase-js';
import { Resort, Attraction, Itinerary, UserProfile } from '../types';
import { SEED_RESORTS, SEED_ATTRACTIONS } from '../data/seedData';

const supabaseUrl =
  typeof import.meta !== 'undefined' ? import.meta.env?.VITE_SUPABASE_URL : undefined;
const supabaseKey =
  typeof import.meta !== 'undefined' ? import.meta.env?.VITE_SUPABASE_ANON_KEY : undefined;

export const supabase: SupabaseClient | null =
  supabaseUrl && supabaseKey && !supabaseUrl.includes('your-project')
    ? createClient(supabaseUrl, supabaseKey)
    : null;

const STORAGE_KEYS = {
  RESORTS: 'tour_explore_resorts',
  ATTRACTIONS: 'tour_explore_attractions',
  SAVED_ITINERARIES: 'tour_explore_itineraries',
  SAVED_BOOKMARKS: 'tour_explore_bookmarks',
  USER_PROFILE: 'tour_explore_user',
};

// ============================================================================
// RESORTS & ATTRACTIONS PERSISTENCE
// ============================================================================

export function getStoredResorts(): Resort[] {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(STORAGE_KEYS.RESORTS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    }
  } catch (e) {
    console.warn('Failed to load resorts from localStorage', e);
  }
  // Initialize with seed data
  saveStoredResorts(SEED_RESORTS);
  return SEED_RESORTS;
}

export function saveStoredResorts(resorts: Resort[]): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(STORAGE_KEYS.RESORTS, JSON.stringify(resorts));
    }
  } catch (e) {
    console.error('Failed to save resorts', e);
  }
}

export function addOrUpdateResort(resort: Resort): void {
  const current = getStoredResorts();
  const index = current.findIndex((r) => r.id === resort.id);
  if (index >= 0) {
    current[index] = resort;
  } else {
    current.unshift(resort);
  }
  saveStoredResorts(current);
}

export function deleteStoredResort(resortId: string): void {
  const current = getStoredResorts().filter((r) => r.id !== resortId);
  saveStoredResorts(current);
}

export function getStoredAttractions(): Attraction[] {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(STORAGE_KEYS.ATTRACTIONS);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    }
  } catch (e) {
    console.warn('Failed to load attractions from localStorage', e);
  }
  saveStoredAttractions(SEED_ATTRACTIONS);
  return SEED_ATTRACTIONS;
}

export function saveStoredAttractions(attractions: Attraction[]): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(STORAGE_KEYS.ATTRACTIONS, JSON.stringify(attractions));
    }
  } catch (e) {
    console.error('Failed to save attractions', e);
  }
}

export function addOrUpdateAttraction(attraction: Attraction): void {
  const current = getStoredAttractions();
  const index = current.findIndex((a) => a.id === attraction.id);
  if (index >= 0) {
    current[index] = attraction;
  } else {
    current.unshift(attraction);
  }
  saveStoredAttractions(current);
}

export function deleteStoredAttraction(attractionId: string): void {
  const current = getStoredAttractions().filter((a) => a.id !== attractionId);
  saveStoredAttractions(current);
}

// ============================================================================
// ITINERARY PERSISTENCE
// ============================================================================

export function getSavedItineraries(): Itinerary[] {
  try {
    if (typeof localStorage !== 'undefined') {
      const raw = localStorage.getItem(STORAGE_KEYS.SAVED_ITINERARIES);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    }
  } catch (e) {
    console.warn('Failed to load itineraries from localStorage', e);
  }
  return [];
}

export function saveItinerary(itinerary: Itinerary): void {
  const current = getSavedItineraries();
  const index = current.findIndex((item) => item.id === itinerary.id);
  const updatedItinerary = {
    ...itinerary,
    saved_at: new Date().toISOString(),
  };

  if (index >= 0) {
    current[index] = updatedItinerary;
  } else {
    current.unshift(updatedItinerary);
  }

  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(
        STORAGE_KEYS.SAVED_ITINERARIES,
        JSON.stringify(current)
      );
    }
  } catch (e) {
    console.error('Failed to save itinerary', e);
  }
}

export function deleteSavedItinerary(itineraryId: string): void {
  const current = getSavedItineraries().filter((item) => item.id !== itineraryId);
  try {
    localStorage.setItem(
      STORAGE_KEYS.SAVED_ITINERARIES,
      JSON.stringify(current)
    );
  } catch (e) {
    console.error('Failed to delete itinerary', e);
  }
}

// ============================================================================
// USER AUTH & PROFILE
// ============================================================================

export function getStoredUser(): UserProfile {
  try {
    const raw = localStorage.getItem(STORAGE_KEYS.USER_PROFILE);
    if (raw) {
      return JSON.parse(raw);
    }
  } catch (e) {
    console.warn('Failed to load user', e);
  }
  return {
    id: 'guest_user',
    name: 'Explorer Guest',
    email: 'guest@tourexplore.io',
    role: 'tourist',
  };
}

export function saveStoredUser(user: UserProfile): void {
  try {
    localStorage.setItem(STORAGE_KEYS.USER_PROFILE, JSON.stringify(user));
  } catch (e) {
    console.error('Failed to save user', e);
  }
}
