import React, { useState } from 'react';
import {
  Calendar,
  Clock,
  Users,
  Car,
  Sparkles,
  ArrowUp,
  ArrowDown,
  Trash2,
  Compass,
  CheckCircle,
  TrendingDown,
  AlertTriangle,
  Zap,
} from 'lucide-react';
import confetti from 'canvas-confetti';
import {
  Attraction,
  Resort,
  RouteMatrix,
  Itinerary,
  TravelMode,
  TravelPreference,
} from '../../types';
import { optimizeAttractionOrder } from '../../services/optimizationService';
import { SEED_CATEGORIES } from '../../data/seedData';

interface TripPlannerProps {
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  tripAttractions: Attraction[];
  onRemoveAttraction: (attractionId: string) => void;
  onReorderAttractions: (newOrder: Attraction[]) => void;
  matrix: RouteMatrix | null;
  onGenerateItinerary: (itinerary: Itinerary) => void;
  activeItinerary: Itinerary | null;
}

export const TripPlanner: React.FC<TripPlannerProps> = ({
  resort,
  tripAttractions,
  onRemoveAttraction,
  onReorderAttractions,
  matrix,
  onGenerateItinerary,
  activeItinerary,
}) => {
  const [travelDate, setTravelDate] = useState(
    new Date().toISOString().split('T')[0]
  );
  const [departureTime, setDepartureTime] = useState('08:30');
  const [partySize, setPartySize] = useState(2);
  const [travelMode, setTravelMode] = useState<TravelMode>('driving');
  const [travelPreference, setTravelPreference] =
    useState<TravelPreference>('balanced');

  // Comparison Modal state
  const [comparisonData, setComparisonData] = useState<{
    userItinerary: Itinerary;
    optimizedItinerary: Itinerary;
    distanceSavedKm: number;
    timeSavedMins: number;
    percentImprovement: number;
  } | null>(null);

  const moveUp = (index: number) => {
    if (index === 0) return;
    const newItems = [...tripAttractions];
    const temp = newItems[index];
    newItems[index] = newItems[index - 1];
    newItems[index - 1] = temp;
    onReorderAttractions(newItems);
  };

  const moveDown = (index: number) => {
    if (index === tripAttractions.length - 1) return;
    const newItems = [...tripAttractions];
    const temp = newItems[index];
    newItems[index] = newItems[index + 1];
    newItems[index + 1] = temp;
    onReorderAttractions(newItems);
  };

  const handleRunOptimization = () => {
    if (tripAttractions.length < 2 || !matrix) return;

    const result = optimizeAttractionOrder(
      resort,
      tripAttractions,
      matrix.matrix,
      {
        travelDate,
        departureTime,
        travelMode,
        travelPreference,
        partySize,
      }
    );

    setComparisonData(result);

    // Trigger subtle celebratory confetti
    try {
      confetti({
        particleCount: 40,
        spread: 60,
        origin: { y: 0.7 },
        colors: ['#059669', '#d97706', '#2563eb'],
      });
    } catch {}
  };

  const handleApplyOptimized = () => {
    if (!comparisonData) return;
    onGenerateItinerary(comparisonData.optimizedItinerary);
    // Also update order in the trip list
    const newOrder = comparisonData.optimizedItinerary.stops.map(
      (s) => s.attraction
    );
    onReorderAttractions(newOrder);
    setComparisonData(null);
  };

  const handleApplyUserOrder = () => {
    if (!comparisonData) return;
    onGenerateItinerary(comparisonData.userItinerary);
    setComparisonData(null);
  };

  const handleDirectGenerate = () => {
    if (tripAttractions.length === 0 || !matrix) return;
    const result = optimizeAttractionOrder(
      resort,
      tripAttractions,
      matrix.matrix,
      {
        travelDate,
        departureTime,
        travelMode,
        travelPreference,
        partySize,
      }
    );
    onGenerateItinerary(result.userItinerary);
  };

  return (
    <div className="space-y-6">
      {/* Top Header */}
      <div className="bg-white p-5 rounded-2xl border border-stone-200 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-earth-100 text-earth-800">
              <Calendar className="w-5 h-5 text-earth-800" />
            </span>
            <h2 className="text-xl font-bold font-serif text-stone-900">
              My Trip Planner
            </h2>
          </div>
          <p className="text-xs text-stone-500 mt-1">
            Curate your destinations from <strong>{resort.name}</strong>, customize travel parameters, and optimize visiting sequences.
          </p>
        </div>

        {tripAttractions.length >= 2 && (
          <button
            onClick={handleRunOptimization}
            className="px-5 py-2.5 bg-gradient-to-r from-amber-600 via-brand-600 to-emerald-600 hover:from-amber-700 hover:to-emerald-700 text-white font-bold text-xs rounded-xl shadow-md transition flex items-center gap-2 cursor-pointer shrink-0"
          >
            <Sparkles className="w-4 h-4 text-amber-200" />
            Optimize Route (2-Opt TSP)
          </button>
        )}
      </div>

      {/* Trip Configuration Parameters Bar */}
      <div className="bg-white p-5 rounded-2xl border border-stone-200 shadow-xs grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {/* Travel Date */}
        <div>
          <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
            <Calendar className="w-3.5 h-3.5 text-stone-400" /> Date
          </label>
          <input
            type="date"
            value={travelDate}
            onChange={(e) => setTravelDate(e.target.value)}
            className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:ring-2 focus:ring-brand-500 cursor-pointer font-medium"
          />
        </div>

        {/* Departure Time */}
        <div>
          <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
            <Clock className="w-3.5 h-3.5 text-stone-400" /> Departure Time
          </label>
          <input
            type="time"
            value={departureTime}
            onChange={(e) => setDepartureTime(e.target.value)}
            className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:ring-2 focus:ring-brand-500 cursor-pointer font-medium"
          />
        </div>

        {/* Party Size */}
        <div>
          <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
            <Users className="w-3.5 h-3.5 text-stone-400" /> Travelers
          </label>
          <select
            value={partySize}
            onChange={(e) => setPartySize(parseInt(e.target.value, 10))}
            className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:ring-2 focus:ring-brand-500 cursor-pointer font-medium"
          >
            {[1, 2, 3, 4, 5, 6, 8, 10, 15].map((n) => (
              <option key={n} value={n}>
                {n} {n === 1 ? 'Traveler' : 'Travelers'}
              </option>
            ))}
          </select>
        </div>

        {/* Travel Mode */}
        <div>
          <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
            <Car className="w-3.5 h-3.5 text-stone-400" /> Transport Mode
          </label>
          <select
            value={travelMode}
            onChange={(e) => setTravelMode(e.target.value as TravelMode)}
            className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:ring-2 focus:ring-brand-500 cursor-pointer font-medium"
          >
            <option value="driving">🚗 Private Car / Sedan</option>
            <option value="auto">🛺 Auto-rickshaw (Tuk-Tuk)</option>
            <option value="cycling">🚲 Rental Bicycle / E-Bike</option>
            <option value="walking">🚶 Walking Exploration</option>
            <option value="van">🚐 Tempo Traveller / Van</option>
          </select>
        </div>

        {/* Travel Preference */}
        <div>
          <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
            <Compass className="w-3.5 h-3.5 text-stone-400" /> Travel Pace
          </label>
          <select
            value={travelPreference}
            onChange={(e) => setTravelPreference(e.target.value as TravelPreference)}
            className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:ring-2 focus:ring-brand-500 cursor-pointer font-medium"
          >
            <option value="balanced">⚖️ Balanced Exploration</option>
            <option value="relaxed">🌿 Relaxed & Leisurely</option>
            <option value="maximum">⚡ Maximum Attractions</option>
            <option value="historical">🏛️ Historical & Culture Focus</option>
            <option value="nature">🌲 Nature & Scenic Focus</option>
            <option value="family">👨‍👩‍👧 Family-Friendly (+Lunch Pause)</option>
          </select>
        </div>
      </div>

      {/* Selected Attractions Ordered List */}
      <div className="bg-white rounded-2xl border border-stone-200 shadow-xs overflow-hidden">
        <div className="p-4 border-b border-stone-100 bg-stone-50/50 flex items-center justify-between">
          <span className="text-xs font-bold text-stone-700 uppercase tracking-wider">
            Selected Destinations ({tripAttractions.length})
          </span>
          <span className="text-xs text-stone-500">
            Trip circuit starts and returns to: <strong>{resort.name}</strong>
          </span>
        </div>

        {tripAttractions.length === 0 ? (
          <div className="p-12 text-center text-stone-500 space-y-3">
            <p className="text-sm">
              You haven't added any attractions to your trip yet.
            </p>
            <p className="text-xs text-stone-400">
              Browse the <strong>Explore Attractions</strong> tab to add monuments, temples, and lakes to your itinerary!
            </p>
          </div>
        ) : (
          <div className="divide-y divide-stone-100 p-2">
            {/* Starting Point (Resort) */}
            <div className="p-3 bg-amber-50/60 rounded-xl flex items-center justify-between border border-amber-200/60 my-1">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-full bg-amber-600 text-white flex items-center justify-center font-bold text-xs shrink-0">
                  🏨
                </span>
                <div>
                  <div className="text-[10px] font-bold text-amber-800 uppercase">
                    TRIP START POINT
                  </div>
                  <div className="font-bold text-sm text-stone-900">
                    {resort.name}
                  </div>
                  <div className="text-[11px] text-stone-500">
                    Departing at {departureTime}
                  </div>
                </div>
              </div>
              <span className="text-xs font-mono text-stone-500">
                📍 {resort.lat.toFixed(4)}, {resort.lng.toFixed(4)}
              </span>
            </div>

            {/* Stops */}
            {tripAttractions.map((attraction, index) => {
              const categoryObj = SEED_CATEGORIES.find(
                (c) => c.id === attraction.category_id
              );

              return (
                <div
                  key={attraction.id}
                  className="p-3 hover:bg-stone-50/80 rounded-xl transition flex items-center justify-between gap-3 group"
                >
                  <div className="flex items-center gap-3 flex-1 min-w-0">
                    {/* Number Badge */}
                    <span className="w-7 h-7 rounded-full bg-brand-600 text-white flex items-center justify-center font-bold text-xs shrink-0">
                      {index + 1}
                    </span>

                    <img
                      src={attraction.images[0]}
                      alt={attraction.name}
                      className="w-12 h-12 rounded-lg object-cover shrink-0"
                    />

                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span
                          className="px-2 py-0.2 rounded text-[9px] font-bold text-white uppercase"
                          style={{
                            backgroundColor: categoryObj?.color || '#059669',
                          }}
                        >
                          {categoryObj?.name || attraction.category_id}
                        </span>
                        <span className="text-[11px] text-stone-400">
                          ⏱️ ~{attraction.recommended_duration_mins} mins
                        </span>
                      </div>
                      <h4 className="font-bold text-sm text-stone-900 truncate mt-0.5">
                        {attraction.name}
                      </h4>
                      <p className="text-[11px] text-stone-500 truncate">
                        {attraction.locality} • Hours: {attraction.opening_time} - {attraction.closing_time} • {attraction.is_free_entry ? 'Free' : `₹${attraction.entry_fee_domestic}`}
                      </p>
                    </div>
                  </div>

                  {/* Reorder and Delete Actions */}
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      onClick={() => moveUp(index)}
                      disabled={index === 0}
                      className="p-1.5 text-stone-500 hover:text-stone-900 hover:bg-stone-200 rounded-lg disabled:opacity-30 transition"
                      title="Move earlier"
                    >
                      <ArrowUp className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => moveDown(index)}
                      disabled={index === tripAttractions.length - 1}
                      className="p-1.5 text-stone-500 hover:text-stone-900 hover:bg-stone-200 rounded-lg disabled:opacity-30 transition"
                      title="Move later"
                    >
                      <ArrowDown className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => onRemoveAttraction(attraction.id)}
                      className="p-1.5 text-red-500 hover:text-red-700 hover:bg-red-50 rounded-lg transition ml-1"
                      title="Remove from trip"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}

            {/* Return Point (Resort) */}
            <div className="p-3 bg-stone-50 rounded-xl flex items-center justify-between border border-stone-200/80 my-1">
              <div className="flex items-center gap-3">
                <span className="w-7 h-7 rounded-full bg-stone-700 text-white flex items-center justify-center font-bold text-xs shrink-0">
                  🏁
                </span>
                <div>
                  <div className="text-[10px] font-bold text-stone-500 uppercase">
                    RETURN JOURNEY
                  </div>
                  <div className="font-bold text-sm text-stone-900">
                    Return to {resort.name}
                  </div>
                </div>
              </div>
              <span className="text-xs text-stone-500">
                Circuit Completed
              </span>
            </div>
          </div>
        )}

        {/* Footer Action Bar */}
        {tripAttractions.length > 0 && (
          <div className="p-4 border-t border-stone-200 bg-stone-50/80 flex flex-col sm:flex-row items-center justify-between gap-3">
            <span className="text-xs text-stone-500">
              Total {tripAttractions.length} destinations selected
            </span>

            <div className="flex items-center gap-2">
              <button
                onClick={handleDirectGenerate}
                className="px-4 py-2 text-xs font-semibold bg-stone-200 hover:bg-stone-300 text-stone-800 rounded-xl transition cursor-pointer"
              >
                Use Current Order
              </button>
              {tripAttractions.length >= 2 && (
                <button
                  onClick={handleRunOptimization}
                  className="px-5 py-2 text-xs font-bold bg-brand-600 hover:bg-brand-700 text-white rounded-xl shadow-xs transition flex items-center gap-1.5 cursor-pointer"
                >
                  <Sparkles className="w-4 h-4 text-amber-200" />
                  Compare & Optimize Sequence
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Comparison Modal: User Order vs Optimized Order */}
      {comparisonData && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-xs">
          <div className="bg-white rounded-2xl shadow-2xl max-w-4xl w-full max-h-[92vh] flex flex-col overflow-hidden border border-stone-200">
            {/* Header */}
            <div className="p-5 border-b border-stone-200 bg-gradient-to-r from-brand-50 to-emerald-50 flex items-center justify-between">
              <div>
                <div className="flex items-center gap-2">
                  <Sparkles className="w-5 h-5 text-amber-600" />
                  <h3 className="font-serif font-bold text-lg text-stone-900">
                    Route Optimization Comparison
                  </h3>
                </div>
                <p className="text-xs text-stone-600 mt-0.5">
                  Our 2-Opt TSP engine evaluated road matrix permutations starting and ending at <strong>{resort.name}</strong>.
                </p>
              </div>

              <button
                onClick={() => setComparisonData(null)}
                className="text-stone-400 hover:text-stone-700 text-sm font-semibold p-1.5 rounded-lg"
              >
                ✕
              </button>
            </div>

            {/* Savings Scorecard Banner */}
            <div className="grid grid-cols-3 gap-4 p-4 bg-stone-50 border-b border-stone-200 text-center">
              <div className="p-2.5 bg-white rounded-xl border border-emerald-200 shadow-2xs">
                <span className="text-[10px] font-bold text-stone-500 uppercase">
                  Road Distance Saved
                </span>
                <div className="text-lg font-bold text-emerald-700 mt-0.5 flex items-center justify-center gap-1">
                  <TrendingDown className="w-4 h-4" />
                  {comparisonData.distanceSavedKm} km
                </div>
              </div>

              <div className="p-2.5 bg-white rounded-xl border border-emerald-200 shadow-2xs">
                <span className="text-[10px] font-bold text-stone-500 uppercase">
                  Driving Time Saved
                </span>
                <div className="text-lg font-bold text-emerald-700 mt-0.5">
                  ~{comparisonData.timeSavedMins} minutes
                </div>
              </div>

              <div className="p-2.5 bg-white rounded-xl border border-emerald-200 shadow-2xs">
                <span className="text-[10px] font-bold text-stone-500 uppercase">
                  Circuit Efficiency
                </span>
                <div className="text-lg font-bold text-emerald-700 mt-0.5">
                  +{comparisonData.percentImprovement}%
                </div>
              </div>
            </div>

            {/* Side-by-Side Comparison Columns */}
            <div className="flex-1 overflow-y-auto p-5 grid grid-cols-1 md:grid-cols-2 gap-5">
              {/* Option A: User-Selected Order */}
              <div className="bg-stone-50 p-4 rounded-xl border border-stone-200 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between pb-2 border-b border-stone-200 mb-3">
                    <span className="font-bold text-xs text-stone-700 uppercase">
                      Option A: Your Selected Order
                    </span>
                    <span className="text-xs font-mono font-bold text-stone-800">
                      {comparisonData.userItinerary.total_distance_km} km
                    </span>
                  </div>

                  <div className="space-y-2 text-xs">
                    <div className="p-2 bg-white rounded-lg border border-stone-200 font-medium text-stone-700">
                      🏨 Start: {resort.name} ({comparisonData.userItinerary.departure_time})
                    </div>
                    {comparisonData.userItinerary.stops.map((stop) => (
                      <div
                        key={stop.stop_order}
                        className="p-2 bg-white rounded-lg border border-stone-200 flex items-center justify-between"
                      >
                        <span className="font-medium text-stone-800">
                          {stop.stop_order}. {stop.attraction.name}
                        </span>
                        <span className="text-[11px] text-stone-400">
                          {stop.arrival_time}
                        </span>
                      </div>
                    ))}
                    <div className="p-2 bg-white rounded-lg border border-stone-200 font-medium text-stone-700">
                      🏁 Return: {resort.name} ({comparisonData.userItinerary.return_stop.arrival_time})
                    </div>
                  </div>
                </div>

                <button
                  onClick={handleApplyUserOrder}
                  className="mt-4 w-full py-2 text-xs font-semibold bg-stone-200 hover:bg-stone-300 text-stone-800 rounded-xl transition"
                >
                  Keep My Selected Order
                </button>
              </div>

              {/* Option B: Optimized Sequence */}
              <div className="bg-emerald-50/70 p-4 rounded-xl border-2 border-emerald-500 flex flex-col justify-between relative shadow-sm">
                <span className="absolute -top-3 right-4 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-600 text-white uppercase tracking-wider">
                  Recommended Sequence
                </span>

                <div>
                  <div className="flex items-center justify-between pb-2 border-b border-emerald-200 mb-3">
                    <span className="font-bold text-xs text-emerald-900 uppercase">
                      Option B: Optimized Circuit (2-Opt)
                    </span>
                    <span className="text-xs font-mono font-bold text-emerald-800">
                      {comparisonData.optimizedItinerary.total_distance_km} km
                    </span>
                  </div>

                  <div className="space-y-2 text-xs">
                    <div className="p-2 bg-white rounded-lg border border-emerald-200 font-medium text-stone-700">
                      🏨 Start: {resort.name} ({comparisonData.optimizedItinerary.departure_time})
                    </div>
                    {comparisonData.optimizedItinerary.stops.map((stop) => (
                      <div
                        key={stop.stop_order}
                        className="p-2 bg-white rounded-lg border border-emerald-200 flex items-center justify-between"
                      >
                        <span className="font-bold text-stone-900">
                          {stop.stop_order}. {stop.attraction.name}
                        </span>
                        <span className="text-[11px] text-emerald-700 font-semibold">
                          {stop.arrival_time}
                        </span>
                      </div>
                    ))}
                    <div className="p-2 bg-white rounded-lg border border-emerald-200 font-medium text-stone-700">
                      🏁 Return: {resort.name} ({comparisonData.optimizedItinerary.return_stop.arrival_time})
                    </div>
                  </div>
                </div>

                <button
                  onClick={handleApplyOptimized}
                  className="mt-4 w-full py-2.5 text-xs font-bold bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl shadow-xs transition flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <CheckCircle className="w-4 h-4" />
                  Apply Optimized Order & Generate Schedule
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
