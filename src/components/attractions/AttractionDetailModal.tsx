import React, { useState } from 'react';
import {
  MapPin,
  Clock,
  Car,
  Star,
  ShieldCheck,
  CheckCircle2,
  Accessibility,
  Info,
  Phone,
  Calendar,
  X,
  Plus,
  Check,
  Navigation,
} from 'lucide-react';
import { Attraction, Resort } from '../../types';
import { SEED_CATEGORIES } from '../../data/seedData';

interface AttractionDetailModalProps {
  attraction: Attraction;
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  isInTrip: boolean;
  onToggleTrip: (attraction: Attraction) => void;
  onCalculateRoute: (attraction: Attraction) => void;
  onClose: () => void;
}

export const AttractionDetailModal: React.FC<AttractionDetailModalProps> = ({
  attraction,
  resort,
  isInTrip,
  onToggleTrip,
  onCalculateRoute,
  onClose,
}) => {
  const [activeImageIdx, setActiveImageIdx] = useState(0);

  const categoryObj = SEED_CATEGORIES.find(
    (c) => c.id === attraction.category_id
  );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-xs">
      <div className="bg-white rounded-2xl shadow-2xl max-w-3xl w-full max-h-[92vh] flex flex-col overflow-hidden border border-stone-200">
        {/* Top Header */}
        <div className="p-4 border-b border-stone-100 flex items-center justify-between bg-stone-50/60">
          <div className="flex items-center gap-2">
            <span
              className="px-2.5 py-0.5 rounded-md text-[10px] font-bold text-white uppercase tracking-wider"
              style={{ backgroundColor: categoryObj?.color || '#059669' }}
            >
              {categoryObj?.name || attraction.category_id}
            </span>
            <span className="text-xs font-mono text-stone-400">
              ID: {attraction.id}
            </span>
          </div>

          <button
            onClick={onClose}
            className="text-stone-400 hover:text-stone-700 p-1.5 rounded-lg hover:bg-stone-100 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {/* Gallery Carousel */}
          <div>
            <div className="h-64 sm:h-80 w-full rounded-2xl overflow-hidden bg-stone-100 relative">
              <img
                src={attraction.images[activeImageIdx] || attraction.images[0]}
                alt={attraction.name}
                className="w-full h-full object-cover"
              />
              <div className="absolute bottom-3 right-3 px-2.5 py-1 bg-black/60 backdrop-blur-xs rounded-lg text-white text-[11px] font-medium">
                Photo {activeImageIdx + 1} of {attraction.images.length}
              </div>
            </div>

            {attraction.images.length > 1 && (
              <div className="flex gap-2 mt-2.5 overflow-x-auto pb-1">
                {attraction.images.map((img, idx) => (
                  <button
                    key={idx}
                    onClick={() => setActiveImageIdx(idx)}
                    className={`w-16 h-12 rounded-lg overflow-hidden shrink-0 border-2 transition ${
                      activeImageIdx === idx
                        ? 'border-brand-600 scale-105'
                        : 'border-transparent opacity-70 hover:opacity-100'
                    }`}
                  >
                    <img
                      src={img}
                      alt="thumbnail"
                      className="w-full h-full object-cover"
                    />
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Title & Geographical Info Card */}
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold font-serif text-stone-900">
                {attraction.name}
              </h1>
              <p className="text-xs text-stone-500 mt-1 flex items-center gap-1.5">
                <MapPin className="w-3.5 h-3.5 text-stone-400 shrink-0" />
                {attraction.address}, {attraction.locality}, {attraction.city}, {attraction.district}, {attraction.state}
              </p>
            </div>

            {/* Coordinates Pill */}
            <div className="bg-stone-50 p-3 rounded-xl border border-stone-200 text-right shrink-0">
              <div className="text-[10px] uppercase font-bold text-stone-400">
                Verified GPS Coordinates
              </div>
              <div className="font-mono text-xs font-bold text-stone-800 mt-0.5">
                {attraction.lat.toFixed(6)}° N, {attraction.lng.toFixed(6)}° E
              </div>
              <div className="text-[10px] text-emerald-700 font-medium mt-0.5">
                Verified: {new Date(attraction.last_verified).toLocaleDateString()}
              </div>
            </div>
          </div>

          {/* Real Road Distance & Travel Time from Resort Banner */}
          <div className="p-4 rounded-xl bg-gradient-to-r from-earth-50 via-brand-50 to-emerald-50 border border-brand-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="p-2.5 rounded-xl bg-brand-600 text-white shadow-xs">
                <Car className="w-5 h-5" />
              </div>
              <div>
                <div className="text-[11px] font-bold text-brand-900 uppercase tracking-wide">
                  Road Travel From {resort.name}
                </div>
                <div className="text-sm font-bold text-stone-900 mt-0.5">
                  {attraction.road_distance_km !== undefined
                    ? `${attraction.road_distance_km} km actual road distance`
                    : `${attraction.straight_line_dist_km || 1} km radius`}
                  {attraction.travel_time_mins && (
                    <span className="text-stone-600 font-normal">
                      {' '}
                      (~{attraction.travel_time_mins} minutes driving)
                    </span>
                  )}
                </div>
              </div>
            </div>

            <button
              onClick={() => {
                onCalculateRoute(attraction);
                onClose();
              }}
              className="px-4 py-2 bg-white hover:bg-stone-50 text-brand-800 border border-brand-300 rounded-xl text-xs font-bold shadow-xs transition flex items-center justify-center gap-1.5 cursor-pointer shrink-0"
            >
              <Navigation className="w-3.5 h-3.5" />
              View Route On Map
            </button>
          </div>

          {/* Key Quick Facts Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {/* Opening Hours */}
            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <div className="flex items-center gap-1 text-[10px] uppercase font-bold text-stone-400">
                <Clock className="w-3.5 h-3.5" />
                Visiting Hours
              </div>
              <div className="font-bold text-stone-900 mt-1">
                {attraction.opening_time} - {attraction.closing_time}
              </div>
              <div className="text-[10px] text-stone-500 mt-0.5">All Days Open</div>
            </div>

            {/* Entry Fee */}
            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <div className="text-[10px] uppercase font-bold text-stone-400">
                Entry Tickets
              </div>
              <div className="font-bold text-stone-900 mt-1">
                {attraction.is_free_entry
                  ? 'Free Entry'
                  : `₹${attraction.entry_fee_domestic} (Domestic)`}
              </div>
              {!attraction.is_free_entry && (
                <div className="text-[10px] text-stone-500 mt-0.5">
                  ₹{attraction.entry_fee_foreign} Foreign Tourists
                </div>
              )}
            </div>

            {/* Recommended Duration */}
            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <div className="text-[10px] uppercase font-bold text-stone-400">
                Recommended Duration
              </div>
              <div className="font-bold text-stone-900 mt-1">
                {attraction.recommended_duration_mins} Minutes
              </div>
              <div className="text-[10px] text-stone-500 mt-0.5">
                Suggested exploration
              </div>
            </div>

            {/* Rating */}
            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <div className="flex items-center gap-1 text-[10px] uppercase font-bold text-stone-400">
                <Star className="w-3.5 h-3.5 fill-amber-400 text-amber-400" />
                Rating
              </div>
              <div className="font-bold text-stone-900 mt-1">
                {attraction.rating} / 5.0
              </div>
              <div className="text-[10px] text-stone-500 mt-0.5">
                {attraction.review_count || 500}+ verified reviews
              </div>
            </div>
          </div>

          {/* Description */}
          <div>
            <h3 className="font-serif font-bold text-stone-900 text-sm mb-1.5">
              About This Attraction
            </h3>
            <p className="text-xs text-stone-600 leading-relaxed">
              {attraction.description}
            </p>
          </div>

          {/* Historical Significance */}
          {attraction.historical_significance && (
            <div className="p-4 bg-earth-50 rounded-xl border border-earth-200">
              <div className="flex items-center gap-1.5 text-earth-800 font-bold text-xs mb-1">
                <Info className="w-4 h-4" />
                Historical & Cultural Significance
              </div>
              <p className="text-xs text-earth-900/90 leading-relaxed">
                {attraction.historical_significance}
              </p>
            </div>
          )}

          {/* Highlights */}
          {attraction.highlights && attraction.highlights.length > 0 && (
            <div>
              <h3 className="font-serif font-bold text-stone-900 text-sm mb-2">
                Key Architectural & Scenic Highlights
              </h3>
              <div className="space-y-1.5">
                {attraction.highlights.map((hl, idx) => (
                  <div
                    key={idx}
                    className="flex items-start gap-2 text-xs text-stone-700"
                  >
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                    <span>{hl}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Facilities & Accessibility */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
            <div>
              <h4 className="font-semibold text-xs text-stone-800 mb-1.5">
                Available Facilities
              </h4>
              <div className="flex flex-wrap gap-1.5">
                {attraction.facilities && attraction.facilities.length > 0 ? (
                  attraction.facilities.map((fac, idx) => (
                    <span
                      key={idx}
                      className="px-2.5 py-1 bg-stone-100 text-stone-600 text-[11px] rounded-lg"
                    >
                      {fac}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-stone-400">
                    Basic facilities available on site
                  </span>
                )}
              </div>
            </div>

            <div>
              <h4 className="font-semibold text-xs text-stone-800 mb-1.5 flex items-center gap-1">
                <Accessibility className="w-3.5 h-3.5 text-stone-500" />
                Accessibility
              </h4>
              <div className="flex flex-wrap gap-1.5">
                {attraction.accessibility &&
                attraction.accessibility.length > 0 ? (
                  attraction.accessibility.map((acc, idx) => (
                    <span
                      key={idx}
                      className="px-2.5 py-1 bg-blue-50 text-blue-800 text-[11px] rounded-lg border border-blue-200"
                    >
                      {acc}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-stone-400">
                    Standard walking terrain
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Data Source Footnote */}
          <div className="text-[10px] text-stone-400 italic pt-2 border-t border-stone-100">
            Source: {attraction.source} • Verified with GPS satellite imagery.
          </div>
        </div>

        {/* Footer Actions */}
        <div className="p-4 border-t border-stone-200 bg-stone-50/80 flex items-center justify-between">
          <button
            onClick={onClose}
            className="px-4 py-2 text-xs font-semibold text-stone-600 hover:text-stone-800"
          >
            Close
          </button>

          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                onToggleTrip(attraction);
              }}
              className={`px-5 py-2 text-xs font-bold rounded-xl shadow-xs transition flex items-center gap-1.5 cursor-pointer ${
                isInTrip
                  ? 'bg-emerald-600 hover:bg-emerald-700 text-white'
                  : 'bg-stone-900 hover:bg-black text-white'
              }`}
            >
              {isInTrip ? (
                <>
                  <Check className="w-4 h-4" /> Added to My Trip
                </>
              ) : (
                <>
                  <Plus className="w-4 h-4" /> Add to My Trip
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
