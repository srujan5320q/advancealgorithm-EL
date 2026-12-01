import React, { useState, useEffect, useMemo } from 'react';
import {
  Destination,
  Resort,
  Attraction,
  Itinerary,
  RouteResult,
  RouteMatrix,
  UserProfile,
} from './types';
import { SEED_DESTINATIONS } from './data/seedData';
import {
  getStoredResorts,
  getStoredAttractions,
  getStoredUser,
  getSavedItineraries,
} from './services/storageService';
import { filterAttractionsByRadius } from './services/geoService';
import {
  calculateRoute,
  calculateRouteMatrix,
} from './services/routingService';

// UI Components
import { Navbar, ActiveTab } from './components/common/Navbar';
import { InteractiveMap } from './components/map/InteractiveMap';
import { ResortSelector } from './components/resort/ResortSelector';
import { ResortDetailsModal } from './components/resort/ResortDetailsModal';
import { AttractionDiscovery } from './components/attractions/AttractionDiscovery';
import { AttractionDetailModal } from './components/attractions/AttractionDetailModal';
import { RouteMatrixView } from './components/routes/RouteMatrixView';
import { TripPlanner } from './components/trip/TripPlanner';
import { ItineraryView } from './components/itinerary/ItineraryView';
import { BudgetCalculator } from './components/budget/BudgetCalculator';
import { AiTravelAssistant } from './components/ai/AiTravelAssistant';
import { AdminDashboard } from './components/admin/AdminDashboard';
import { AuthModal } from './components/auth/AuthModal';
import { SavedTripsView } from './components/trips/SavedTripsView';

export function App() {
  // Global State
  const [activeTab, setActiveTab] = useState<ActiveTab>('explore');
  const [selectedDestination, setSelectedDestination] = useState<Destination>(
    SEED_DESTINATIONS[0] // Hampi
  );

  const [resorts, setResorts] = useState<Resort[]>(() => getStoredResorts());
  const [allAttractions, setAllAttractions] = useState<Attraction[]>(() =>
    getStoredAttractions()
  );
  const [user, setUser] = useState<UserProfile>(() => getStoredUser());
  const [savedItineraries, setSavedItineraries] = useState<Itinerary[]>(() =>
    getSavedItineraries()
  );

  // Active Base Resort (Filtered by destination)
  const destinationResorts = useMemo(
    () => resorts.filter((r) => r.destination_id === selectedDestination.id),
    [resorts, selectedDestination]
  );

  const [selectedResort, setSelectedResort] = useState<
    Resort | { id: string; name: string; lat: number; lng: number }
  >(() => destinationResorts[0] || resorts[0]);

  // When destination changes, update active resort if not in new destination
  useEffect(() => {
    if (destinationResorts.length > 0) {
      const match = destinationResorts.find((r) => r.id === selectedResort.id);
      if (!match) {
        setSelectedResort(destinationResorts[0]);
      }
    }
  }, [selectedDestination, destinationResorts]);

  // Radius discovery (default: 20 km)
  const [radiusKm, setRadiusKm] = useState(20);

  // Discovered nearby attractions relative to selected resort
  const [discoveredAttractions, setDiscoveredAttractions] = useState<Attraction[]>(
    []
  );

  // My Trip selection
  const [tripAttractions, setTripAttractions] = useState<Attraction[]>([]);
  const tripAttractionIds = useMemo(
    () => new Set(tripAttractions.map((a) => a.id)),
    [tripAttractions]
  );

  // Routing State
  const [activeRoute, setActiveRoute] = useState<RouteResult | null>(null);
  const [matrix, setMatrix] = useState<RouteMatrix | null>(null);
  const [isMatrixLoading, setIsMatrixLoading] = useState(false);

  // Active Itinerary
  const [activeItinerary, setActiveItinerary] = useState<Itinerary | null>(null);

  // Modals
  const [isResortSelectorOpen, setIsResortSelectorOpen] = useState(false);
  const [activeResortModal, setActiveResortModal] = useState<Resort | null>(null);
  const [activeAttractionModal, setActiveAttractionModal] =
    useState<Attraction | null>(null);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);

  // 1. Calculate Nearby Attractions & Resort-To-Attraction Road Distances
  useEffect(() => {
    // Filter by destination first
    const destAttractions = allAttractions.filter(
      (a) => a.destination_id === selectedDestination.id
    );

    // Filter by radius from selected resort
    const withinRadius = filterAttractionsByRadius(
      selectedResort.lat,
      selectedResort.lng,
      destAttractions,
      radiusKm
    );

    // Compute pairwise road distances from resort to each discovered attraction
    let isCancelled = false;
    const computeRoadDistances = async () => {
      const updated: Attraction[] = [];

      for (const attraction of withinRadius) {
        if (isCancelled) return;
        try {
          const route = await calculateRoute(
            {
              id: selectedResort.id,
              name: selectedResort.name,
              lat: selectedResort.lat,
              lng: selectedResort.lng,
            },
            {
              id: attraction.id,
              name: attraction.name,
              lat: attraction.lat,
              lng: attraction.lng,
            },
            'driving'
          );

          updated.push({
            ...attraction,
            road_distance_km: route.distance_km,
            travel_time_mins: route.duration_mins,
          });
        } catch {
          updated.push(attraction);
        }
      }

      if (!isCancelled) {
        setDiscoveredAttractions(updated);
      }
    };

    // Instant set with straight-line distance, then update with road distances
    setDiscoveredAttractions(withinRadius);
    computeRoadDistances();

    return () => {
      isCancelled = true;
    };
  }, [selectedResort, radiusKm, selectedDestination, allAttractions]);

  // 2. Compute Route Matrix when trip attractions or selected resort change
  const refreshRouteMatrix = async () => {
    setIsMatrixLoading(true);
    const locations = [
      {
        id: selectedResort.id,
        name: selectedResort.name,
        lat: selectedResort.lat,
        lng: selectedResort.lng,
      },
      ...tripAttractions.map((a) => ({
        id: a.id,
        name: a.name,
        lat: a.lat,
        lng: a.lng,
      })),
    ];

    try {
      const mat = await calculateRouteMatrix(locations, 'driving');
      setMatrix(mat);
    } catch (e) {
      console.warn('Matrix calculation error', e);
    } finally {
      setIsMatrixLoading(false);
    }
  };

  useEffect(() => {
    refreshRouteMatrix();
  }, [selectedResort, tripAttractions]);

  // Toggle Attraction in Trip
  const handleToggleTripAttraction = (attraction: Attraction) => {
    if (tripAttractionIds.has(attraction.id)) {
      setTripAttractions((prev) => prev.filter((a) => a.id !== attraction.id));
    } else {
      setTripAttractions((prev) => [...prev, attraction]);
    }
  };

  // Add multiple attractions (e.g. from AI assistant)
  const handleAddMultipleAttractions = (attractionsToAdd: Attraction[]) => {
    setTripAttractions((prev) => {
      const existingIds = new Set(prev.map((a) => a.id));
      const newItems = attractionsToAdd.filter((a) => !existingIds.has(a.id));
      return [...prev, ...newItems];
    });
  };

  // Calculate & Highlight direct route to an attraction
  const handleCalculateRouteToAttraction = async (attraction: Attraction) => {
    const route = await calculateRoute(
      {
        id: selectedResort.id,
        name: selectedResort.name,
        lat: selectedResort.lat,
        lng: selectedResort.lng,
      },
      {
        id: attraction.id,
        name: attraction.name,
        lat: attraction.lat,
        lng: attraction.lng,
      },
      'driving'
    );
    setActiveRoute(route);
    setActiveTab('map');
  };

  // Select pairwise route from Matrix cell
  const handleSelectMatrixCellRoute = async (
    origin: { id: string; name: string; lat: number; lng: number },
    destination: { id: string; name: string; lat: number; lng: number }
  ) => {
    const route = await calculateRoute(origin, destination, 'driving');
    setActiveRoute(route);
  };

  const handleDataModified = () => {
    setResorts(getStoredResorts());
    setAllAttractions(getStoredAttractions());
    setSavedItineraries(getSavedItineraries());
  };

  return (
    <div className="min-h-screen flex flex-col bg-earth-50 text-stone-800 font-sans">
      {/* Top Navigation */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        selectedDestination={selectedDestination}
        setSelectedDestination={setSelectedDestination}
        selectedResort={selectedResort}
        onOpenResortSelector={() => setIsResortSelectorOpen(true)}
        tripAttractionsCount={tripAttractions.length}
        user={user}
        onOpenAuthModal={() => setIsAuthModalOpen(true)}
      />

      {/* Main Body View Tabs */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {/* Tab 1: Explore Attractions */}
        {activeTab === 'explore' && (
          <AttractionDiscovery
            resort={selectedResort}
            attractions={discoveredAttractions}
            radiusKm={radiusKm}
            onRadiusChange={setRadiusKm}
            tripAttractionIds={tripAttractionIds}
            onToggleTripAttraction={handleToggleTripAttraction}
            onViewAttractionDetails={(a) => setActiveAttractionModal(a)}
            onCalculateRoute={handleCalculateRouteToAttraction}
          />
        )}

        {/* Tab 2: Interactive Map */}
        {activeTab === 'map' && (
          <div className="space-y-4">
            <InteractiveMap
              resort={selectedResort}
              attractions={discoveredAttractions}
              itinerary={activeItinerary}
              activeRoute={activeRoute}
              onSelectAttraction={(a) => setActiveAttractionModal(a)}
              onCalculateRouteToAttraction={handleCalculateRouteToAttraction}
              radiusKm={radiusKm}
            />
          </div>
        )}

        {/* Tab 3: Route Matrix */}
        {activeTab === 'matrix' && (
          <RouteMatrixView
            resort={selectedResort}
            attractions={
              tripAttractions.length > 0 ? tripAttractions : discoveredAttractions
            }
            matrix={matrix}
            isLoading={isMatrixLoading}
            onRefreshMatrix={refreshRouteMatrix}
            onSelectCellRoute={handleSelectMatrixCellRoute}
            activeRoute={activeRoute}
            travelMode="driving"
          />
        )}

        {/* Tab 4: My Trip */}
        {activeTab === 'trip' && (
          <TripPlanner
            resort={selectedResort}
            tripAttractions={tripAttractions}
            onRemoveAttraction={(id) =>
              setTripAttractions((prev) => prev.filter((a) => a.id !== id))
            }
            onReorderAttractions={setTripAttractions}
            matrix={matrix}
            onGenerateItinerary={(itin) => {
              setActiveItinerary(itin);
              setActiveTab('itinerary');
            }}
            activeItinerary={activeItinerary}
          />
        )}

        {/* Tab 5: Itinerary Schedule */}
        {activeTab === 'itinerary' && (
          <ItineraryView
            itinerary={activeItinerary}
            resort={selectedResort}
            onNavigateToMap={() => setActiveTab('map')}
            onSaveSuccess={() => setSavedItineraries(getSavedItineraries())}
          />
        )}

        {/* Tab 6: Travel Budget Calculator */}
        {activeTab === 'budget' && (
          <BudgetCalculator itinerary={activeItinerary} />
        )}

        {/* Tab 7: AI Travel Assistant */}
        {activeTab === 'assistant' && (
          <AiTravelAssistant
            destinationName={selectedDestination.name}
            resort={selectedResort}
            nearbyAttractions={discoveredAttractions}
            radiusKm={radiusKm}
            tripAttractions={tripAttractions}
            itinerary={activeItinerary}
            matrix={matrix}
            onAddAttractionsToTrip={handleAddMultipleAttractions}
            onTriggerOptimization={() => setActiveTab('trip')}
          />
        )}

        {/* Tab 8: Saved Trips */}
        {activeTab === 'saved' && (
          <SavedTripsView
            savedItineraries={savedItineraries}
            onOpenItinerary={(itin) => {
              setActiveItinerary(itin);
              setActiveTab('itinerary');
            }}
            onRefreshSavedTrips={() => setSavedItineraries(getSavedItineraries())}
            onStartNewTrip={() => setActiveTab('explore')}
          />
        )}

        {/* Tab 9: Administrator Portal */}
        {activeTab === 'admin' && (
          <AdminDashboard
            resorts={destinationResorts}
            attractions={discoveredAttractions}
            onDataModified={handleDataModified}
            activeDestinationId={selectedDestination.id}
          />
        )}
      </main>

      {/* Modals & Dialogs */}
      {isResortSelectorOpen && (
        <ResortSelector
          resorts={destinationResorts}
          selectedResort={selectedResort}
          onSelectResort={(r) => setSelectedResort(r)}
          onViewResortDetails={(r) => setActiveResortModal(r)}
          onClose={() => setIsResortSelectorOpen(false)}
        />
      )}

      {activeResortModal && (
        <ResortDetailsModal
          resort={activeResortModal}
          isSelected={selectedResort.id === activeResortModal.id}
          onSelectAsBase={(r) => setSelectedResort(r)}
          onClose={() => setActiveResortModal(null)}
        />
      )}

      {activeAttractionModal && (
        <AttractionDetailModal
          attraction={activeAttractionModal}
          resort={selectedResort}
          isInTrip={tripAttractionIds.has(activeAttractionModal.id)}
          onToggleTrip={handleToggleTripAttraction}
          onCalculateRoute={handleCalculateRouteToAttraction}
          onClose={() => setActiveAttractionModal(null)}
        />
      )}

      {isAuthModalOpen && (
        <AuthModal
          currentUser={user}
          onUpdateUser={setUser}
          onClose={() => setIsAuthModalOpen(false)}
        />
      )}

      {/* Footer */}
      <footer className="bg-white border-t border-stone-200 py-6 text-xs text-stone-500 mt-auto">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <span className="font-serif font-bold text-stone-900">
              TOUR EXPLORE
            </span>
            <span>•</span>
            <span>Resort-Centred Tourist Exploration & Route Planning System</span>
          </div>

          <div className="flex items-center gap-4 text-stone-400">
            <span>Powered by OSRM Road Routing & PostGIS</span>
            <span>•</span>
            <span>UNESCO Heritage Geodata</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
