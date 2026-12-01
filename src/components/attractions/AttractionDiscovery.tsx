import React, { useState } from 'react';
import {
  Compass,
  MapPin,
  Clock,
  Car,
  Star,
  Plus,
  Check,
  Search,
  Filter,
  Grid,
  List,
  ExternalLink,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import {
  Attraction,
  Resort,
  CategoryId,
  RouteResult,
} from '../../types';
import { SEED_CATEGORIES } from '../../data/seedData';

interface AttractionDiscoveryProps {
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  attractions: Attraction[];
  radiusKm: number;
  onRadiusChange: (radius: number) => void;
  tripAttractionIds: Set<string>;
  onToggleTripAttraction: (attraction: Attraction) => void;
  onViewAttractionDetails: (attraction: Attraction) => void;
  onCalculateRoute: (attraction: Attraction) => void;
}

export const AttractionDiscovery: React.FC<AttractionDiscoveryProps> = ({
  resort,
  attractions,
  radiusKm,
  onRadiusChange,
  tripAttractionIds,
  onToggleTripAttraction,
  onViewAttractionDetails,
  onCalculateRoute,
}) => {
  const [selectedCategory, setSelectedCategory] = useState<CategoryId | 'all'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [sortBy, setSortBy] = useState<'distance' | 'rating' | 'duration' | 'name'>('distance');
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');
  const [customRadiusInput, setCustomRadiusInput] = useState('');
  const [showCustomRadius, setShowCustomRadius] = useState(false);

  const radiusPresets = [5, 10, 20, 30, 50];

  // Filtering
  const filtered = attractions.filter((attraction) => {
    const matchesCategory =
      selectedCategory === 'all' || attraction.category_id === selectedCategory;
    const matchesSearch =
      attraction.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      attraction.locality.toLowerCase().includes(searchQuery.toLowerCase()) ||
      attraction.description.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCategory && matchesSearch;
  });

  // Sorting
  const sorted = [...filtered].sort((a, b) => {
    if (sortBy === 'distance') {
      const distA = a.road_distance_km ?? a.straight_line_dist_km ?? 0;
      const distB = b.road_distance_km ?? b.straight_line_dist_km ?? 0;
      return distA - distB;
    }
    if (sortBy === 'rating') {
      return (b.rating || 0) - (a.rating || 0);
    }
    if (sortBy === 'duration') {
      return (a.recommended_duration_mins || 60) - (b.recommended_duration_mins || 60);
    }
    return a.name.localeCompare(b.name);
  });

  const handleApplyCustomRadius = () => {
    const r = parseFloat(customRadiusInput);
    if (!isNaN(r) && r > 0 && r <= 150) {
      onRadiusChange(r);
      setShowCustomRadius(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Discovery Control Center */}
      <div className="bg-white rounded-2xl p-5 border border-stone-200 shadow-xs">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-stone-100">
          <div>
            <div className="flex items-center gap-2">
              <span className="p-1.5 rounded-lg bg-brand-100 text-brand-800">
                <Compass className="w-5 h-5 text-brand-700" />
              </span>
              <h2 className="text-xl font-bold font-serif text-stone-900">
                Tourist Attractions Around {resort.name}
              </h2>
            </div>
            <p className="text-xs text-stone-500 mt-1">
              Automatically discovered within <strong>{radiusKm} km</strong> geographical perimeter with real road network distances.
            </p>
          </div>

          {/* Radius Selector Pills */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-xs font-semibold text-stone-600 mr-1 flex items-center gap-1">
              <Sliders className="w-3.5 h-3.5" /> Radius:
            </span>
            {radiusPresets.map((r) => (
              <button
                key={r}
                onClick={() => onRadiusChange(r)}
                className={`px-2.5 py-1 text-xs font-semibold rounded-lg transition cursor-pointer ${
                  radiusKm === r
                    ? 'bg-brand-600 text-white shadow-xs'
                    : 'bg-stone-100 text-stone-700 hover:bg-stone-200'
                }`}
              >
                {r} km
              </button>
            ))}
            <button
              onClick={() => setShowCustomRadius(!showCustomRadius)}
              className={`px-2.5 py-1 text-xs font-semibold rounded-lg transition cursor-pointer ${
                !radiusPresets.includes(radiusKm)
                  ? 'bg-brand-600 text-white'
                  : 'bg-stone-100 text-stone-700 hover:bg-stone-200'
              }`}
            >
              {!radiusPresets.includes(radiusKm) ? `${radiusKm} km (Custom)` : 'Custom'}
            </button>
          </div>
        </div>

        {/* Custom Radius Input Popover */}
        {showCustomRadius && (
          <div className="py-3 px-4 my-2 bg-stone-50 rounded-xl border border-stone-200 flex items-center gap-3">
            <span className="text-xs font-medium text-stone-700">Set Custom Radius:</span>
            <input
              type="number"
              min="1"
              max="150"
              placeholder="e.g. 15"
              value={customRadiusInput}
              onChange={(e) => setCustomRadiusInput(e.target.value)}
              className="w-24 px-2.5 py-1 text-xs border border-stone-300 rounded-lg bg-white"
            />
            <span className="text-xs text-stone-500">km</span>
            <button
              onClick={handleApplyCustomRadius}
              className="px-3 py-1 bg-brand-600 text-white text-xs font-semibold rounded-lg hover:bg-brand-700"
            >
              Apply
            </button>
          </div>
        )}

        {/* 12 Categories Horizontal Filter Bar */}
        <div className="pt-4 flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1 text-xs">
          <button
            onClick={() => setSelectedCategory('all')}
            className={`px-3 py-1.5 rounded-xl font-medium shrink-0 transition cursor-pointer ${
              selectedCategory === 'all'
                ? 'bg-stone-900 text-white font-semibold'
                : 'bg-stone-100 text-stone-700 hover:bg-stone-200'
            }`}
          >
            All Categories ({attractions.length})
          </button>
          {SEED_CATEGORIES.map((cat) => {
            const count = attractions.filter((a) => a.category_id === cat.id).length;
            const isSelected = selectedCategory === cat.id;
            return (
              <button
                key={cat.id}
                onClick={() => setSelectedCategory(cat.id)}
                className={`px-3 py-1.5 rounded-xl font-medium shrink-0 transition flex items-center gap-1.5 cursor-pointer ${
                  isSelected
                    ? 'text-white font-semibold shadow-xs'
                    : 'bg-stone-100 text-stone-700 hover:bg-stone-200'
                }`}
                style={{
                  backgroundColor: isSelected ? cat.color : undefined,
                }}
              >
                <span>{cat.name}</span>
                <span
                  className={`px-1.5 py-0.2 rounded-full text-[10px] font-bold ${
                    isSelected ? 'bg-white/25 text-white' : 'bg-stone-200 text-stone-600'
                  }`}
                >
                  {count}
                </span>
              </button>
            );
          })}
        </div>

        {/* Search, Sort & View Mode Row */}
        <div className="mt-4 pt-3 border-t border-stone-100 flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="relative w-full sm:w-72">
            <Search className="w-4 h-4 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Search attractions by name or history..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-9 pr-3 py-1.5 text-xs border border-stone-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
          </div>

          <div className="flex items-center gap-3 w-full sm:w-auto justify-end">
            <div className="flex items-center gap-1.5 text-xs text-stone-600">
              <span className="font-medium text-stone-500">Sort:</span>
              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as any)}
                className="bg-stone-100 border border-stone-300 rounded-lg px-2.5 py-1 text-xs font-medium text-stone-800 focus:outline-none cursor-pointer"
              >
                <option value="distance">Road Distance (Closest)</option>
                <option value="rating">Top Rated</option>
                <option value="duration">Visiting Duration</option>
                <option value="name">Alphabetical</option>
              </select>
            </div>

            {/* View Mode Toggle */}
            <div className="flex items-center p-0.5 bg-stone-100 rounded-lg border border-stone-200">
              <button
                onClick={() => setViewMode('grid')}
                className={`p-1.5 rounded-md transition ${
                  viewMode === 'grid'
                    ? 'bg-white text-stone-900 shadow-xs'
                    : 'text-stone-400 hover:text-stone-700'
                }`}
                title="Grid View"
              >
                <Grid className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => setViewMode('list')}
                className={`p-1.5 rounded-md transition ${
                  viewMode === 'list'
                    ? 'bg-white text-stone-900 shadow-xs'
                    : 'text-stone-400 hover:text-stone-700'
                }`}
                title="List View"
              >
                <List className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Attractions Display Area */}
      {sorted.length === 0 ? (
        <div className="p-12 text-center bg-white rounded-2xl border border-stone-200">
          <p className="text-stone-500 text-sm">
            No attractions found matching the selected filters.
          </p>
          <button
            onClick={() => {
              setSelectedCategory('all');
              setSearchQuery('');
              onRadiusChange(30);
            }}
            className="mt-3 px-4 py-2 text-xs font-semibold bg-stone-100 hover:bg-stone-200 text-stone-800 rounded-xl"
          >
            Reset Filters & Expand Radius
          </button>
        </div>
      ) : viewMode === 'grid' ? (
        /* Grid View */
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {sorted.map((attraction) => {
            const inTrip = tripAttractionIds.has(attraction.id);
            const categoryObj = SEED_CATEGORIES.find(
              (c) => c.id === attraction.category_id
            );

            return (
              <div
                key={attraction.id}
                className="group bg-white rounded-2xl border border-stone-200 hover:border-earth-400 hover:shadow-lg transition-all duration-300 overflow-hidden flex flex-col justify-between"
              >
                <div>
                  {/* Image & Badges */}
                  <div className="relative h-48 w-full bg-stone-100 overflow-hidden">
                    <img
                      src={
                        attraction.images[0] ||
                        'https://images.unsplash.com/photo-1590050752117-238cb0fb12b1?auto=format&fit=crop&w=800&q=80'
                      }
                      alt={attraction.name}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
                    />
                    <div className="absolute inset-0 bg-gradient-to-t from-stone-900/75 via-transparent to-transparent" />

                    {/* Category Badge */}
                    <div
                      className="absolute top-3 left-3 px-2.5 py-1 rounded-lg text-[10px] font-bold text-white shadow-xs uppercase tracking-wider"
                      style={{
                        backgroundColor: categoryObj?.color || '#059669',
                      }}
                    >
                      {categoryObj?.name || attraction.category_id}
                    </div>

                    {/* Entry Fee Badge */}
                    <div className="absolute top-3 right-3 px-2 py-0.5 rounded-md text-[10px] font-bold bg-white/95 backdrop-blur-xs text-stone-900 shadow-xs">
                      {attraction.is_free_entry
                        ? 'Free Entry'
                        : `₹${attraction.entry_fee_domestic}`}
                    </div>

                    {/* Distance from Resort Floating Pill */}
                    <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-white text-xs">
                      <div className="flex items-center gap-1 font-bold bg-black/40 backdrop-blur-xs px-2 py-1 rounded-lg">
                        <Car className="w-3.5 h-3.5 text-amber-300" />
                        <span>
                          {attraction.road_distance_km !== undefined
                            ? `${attraction.road_distance_km} km`
                            : `${attraction.straight_line_dist_km || 1} km`}
                        </span>
                        {attraction.travel_time_mins && (
                          <span className="text-[11px] text-stone-300 font-normal">
                            (~{attraction.travel_time_mins} mins drive)
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1 font-semibold text-[11px]">
                        <Star className="w-3 h-3 fill-amber-400 text-amber-400" />
                        <span>{attraction.rating}</span>
                      </div>
                    </div>
                  </div>

                  {/* Body Content */}
                  <div className="p-4">
                    <h3 className="font-serif font-bold text-base text-stone-900 group-hover:text-brand-800 transition line-clamp-1">
                      {attraction.name}
                    </h3>
                    <p className="text-xs text-stone-500 mt-0.5 line-clamp-1">
                      📍 {attraction.locality}, {attraction.city}
                    </p>
                    <p className="text-xs text-stone-600 mt-2 line-clamp-2 leading-relaxed">
                      {attraction.description}
                    </p>

                    {/* Visiting Hours & Duration */}
                    <div className="mt-3 pt-2.5 border-t border-stone-100 flex items-center justify-between text-[11px] text-stone-500 font-medium">
                      <div className="flex items-center gap-1">
                        <Clock className="w-3.5 h-3.5 text-stone-400" />
                        <span>
                          {attraction.opening_time} - {attraction.closing_time}
                        </span>
                      </div>
                      <div>
                        ⏱️ ~{attraction.recommended_duration_mins} mins visit
                      </div>
                    </div>
                  </div>
                </div>

                {/* Card Actions */}
                <div className="p-4 pt-0 flex items-center gap-2">
                  <button
                    onClick={() => onViewAttractionDetails(attraction)}
                    className="flex-1 px-3 py-2 text-xs font-semibold text-stone-700 bg-stone-100 hover:bg-stone-200 rounded-xl transition flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <ExternalLink className="w-3.5 h-3.5" />
                    Details
                  </button>

                  <button
                    onClick={() => onCalculateRoute(attraction)}
                    className="px-3 py-2 text-xs font-semibold text-brand-800 bg-brand-50 hover:bg-brand-100 border border-brand-200 rounded-xl transition flex items-center gap-1 cursor-pointer"
                    title="Calculate direct route from resort"
                  >
                    <Car className="w-3.5 h-3.5" />
                    Route
                  </button>

                  <button
                    onClick={() => onToggleTripAttraction(attraction)}
                    className={`px-3.5 py-2 text-xs font-bold rounded-xl transition flex items-center gap-1 cursor-pointer ${
                      inTrip
                        ? 'bg-emerald-600 text-white'
                        : 'bg-stone-900 hover:bg-black text-white'
                    }`}
                  >
                    {inTrip ? (
                      <>
                        <Check className="w-3.5 h-3.5" /> Added
                      </>
                    ) : (
                      <>
                        <Plus className="w-3.5 h-3.5" /> Add
                      </>
                    )}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        /* List View */
        <div className="space-y-3">
          {sorted.map((attraction) => {
            const inTrip = tripAttractionIds.has(attraction.id);
            const categoryObj = SEED_CATEGORIES.find(
              (c) => c.id === attraction.category_id
            );

            return (
              <div
                key={attraction.id}
                className="bg-white rounded-2xl p-4 border border-stone-200 hover:border-earth-300 hover:shadow-md transition flex flex-col sm:flex-row items-center justify-between gap-4"
              >
                <div className="flex items-center gap-4 w-full sm:w-auto">
                  <img
                    src={attraction.images[0]}
                    alt={attraction.name}
                    className="w-20 h-20 rounded-xl object-cover shrink-0"
                  />
                  <div>
                    <div className="flex items-center gap-2">
                      <span
                        className="px-2 py-0.5 rounded text-[10px] font-bold text-white uppercase"
                        style={{
                          backgroundColor: categoryObj?.color || '#059669',
                        }}
                      >
                        {categoryObj?.name || attraction.category_id}
                      </span>
                      <span className="text-xs text-stone-400">
                        ⭐ {attraction.rating}
                      </span>
                    </div>
                    <h4 className="font-bold font-serif text-stone-900 text-sm mt-1">
                      {attraction.name}
                    </h4>
                    <p className="text-xs text-stone-500 mt-0.5 line-clamp-1">
                      {attraction.locality} • Hours: {attraction.opening_time} - {attraction.closing_time} • {attraction.is_free_entry ? 'Free' : `₹${attraction.entry_fee_domestic}`}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-3 w-full sm:w-auto justify-between sm:justify-end">
                  <div className="text-right mr-2">
                    <div className="text-xs font-bold text-brand-700 flex items-center gap-1 justify-end">
                      <Car className="w-3.5 h-3.5" />
                      {attraction.road_distance_km ?? attraction.straight_line_dist_km} km
                    </div>
                    <div className="text-[11px] text-stone-400">
                      ~{attraction.recommended_duration_mins} mins visit
                    </div>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      onClick={() => onViewAttractionDetails(attraction)}
                      className="px-3 py-1.5 text-xs font-semibold text-stone-700 bg-stone-100 hover:bg-stone-200 rounded-lg"
                    >
                      Details
                    </button>
                    <button
                      onClick={() => onCalculateRoute(attraction)}
                      className="px-3 py-1.5 text-xs font-semibold text-brand-800 bg-brand-50 hover:bg-brand-100 rounded-lg"
                    >
                      Route
                    </button>
                    <button
                      onClick={() => onToggleTripAttraction(attraction)}
                      className={`px-3 py-1.5 text-xs font-bold rounded-lg transition ${
                        inTrip
                          ? 'bg-emerald-600 text-white'
                          : 'bg-stone-900 text-white hover:bg-black'
                      }`}
                    >
                      {inTrip ? 'Added' : '+ Add'}
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
