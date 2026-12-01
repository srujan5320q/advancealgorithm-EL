import React from 'react';
import {
  Compass,
  Clock,
  Car,
  MapPin,
  Calendar,
  AlertTriangle,
  Bookmark,
  Printer,
  ShieldCheck,
  CheckCircle,
  Coffee,
  Navigation,
} from 'lucide-react';
import { Itinerary, Resort } from '../../types';
import { saveItinerary } from '../../services/storageService';

interface ItineraryViewProps {
  itinerary: Itinerary | null;
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  onNavigateToMap: () => void;
  onSaveSuccess?: () => void;
}

export const ItineraryView: React.FC<ItineraryViewProps> = ({
  itinerary,
  resort,
  onNavigateToMap,
  onSaveSuccess,
}) => {
  if (!itinerary || itinerary.stops.length === 0) {
    return (
      <div className="bg-white rounded-2xl p-12 text-center border border-stone-200 shadow-xs max-w-2xl mx-auto my-8">
        <div className="w-12 h-12 rounded-2xl bg-earth-100 text-earth-800 flex items-center justify-center mx-auto mb-3">
          <Compass className="w-6 h-6 text-earth-800" />
        </div>
        <h3 className="font-serif font-bold text-lg text-stone-900">
          No Generated Itinerary Yet
        </h3>
        <p className="text-xs text-stone-500 mt-1 max-w-sm mx-auto">
          Add attractions to your trip in the <strong>My Trip</strong> tab and click <strong>Optimize Sequence</strong> or <strong>Generate Itinerary</strong> to create a step-by-step travel schedule.
        </p>
      </div>
    );
  }

  const handleSave = () => {
    saveItinerary(itinerary);
    if (onSaveSuccess) onSaveSuccess();
    alert('Itinerary saved to your account!');
  };

  const handlePrint = () => {
    window.print();
  };

  // Check if day is overloaded (> 10 hours of sightseeing + travel)
  const totalMinutes =
    itinerary.total_travel_time_mins + itinerary.total_sightseeing_time_mins;
  const isOverloaded = totalMinutes > 600; // 10 hours

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      {/* Top Banner & Actions */}
      <div className="bg-white p-6 rounded-2xl border border-stone-200 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-0.5 rounded-md text-[10px] font-bold bg-brand-100 text-brand-800 uppercase">
              {itinerary.is_optimized ? '2-Opt Optimized Circuit' : 'Standard Itinerary'}
            </span>
            <span className="text-xs text-stone-400">
              📅 {itinerary.travel_date}
            </span>
          </div>
          <h2 className="text-2xl font-serif font-bold text-stone-900 mt-1">
            {itinerary.title}
          </h2>
          <p className="text-xs text-stone-500 mt-0.5">
            Round-trip excursion starting and terminating at <strong>{itinerary.resort_name}</strong>
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={onNavigateToMap}
            className="px-3.5 py-2 text-xs font-semibold bg-stone-100 hover:bg-stone-200 text-stone-800 rounded-xl transition flex items-center gap-1.5 cursor-pointer"
          >
            <Navigation className="w-3.5 h-3.5" />
            View on Map
          </button>
          <button
            onClick={handlePrint}
            className="px-3.5 py-2 text-xs font-semibold bg-stone-100 hover:bg-stone-200 text-stone-800 rounded-xl transition flex items-center gap-1.5 cursor-pointer"
          >
            <Printer className="w-3.5 h-3.5" />
            Print
          </button>
          <button
            onClick={handleSave}
            className="px-4 py-2 text-xs font-bold bg-brand-600 hover:bg-brand-700 text-white rounded-xl shadow-xs transition flex items-center gap-1.5 cursor-pointer"
          >
            <Bookmark className="w-3.5 h-3.5" />
            Save Trip
          </button>
        </div>
      </div>

      {/* Overload Alert if exceeding reasonable daily sightseeing duration */}
      {isOverloaded && (
        <div className="p-4 bg-amber-50 rounded-2xl border border-amber-300 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="text-xs text-amber-900">
            <span className="font-bold">Intensive Sightseeing Schedule Detected:</span> This single-day schedule involves over {Math.round(totalMinutes / 60)} hours of combined road travel and sightseeing. We suggest either reducing 1-2 attractions or splitting this into a relaxed multi-day itinerary.
          </div>
        </div>
      )}

      {/* Summary Scorecard Bar */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="bg-white p-4 rounded-2xl border border-stone-200 shadow-2xs">
          <span className="text-[10px] font-bold text-stone-400 uppercase">
            Total Road Distance
          </span>
          <div className="text-xl font-bold text-stone-900 mt-1 flex items-center gap-1.5">
            <Car className="w-4 h-4 text-brand-600" />
            {itinerary.total_distance_km} km
          </div>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-stone-200 shadow-2xs">
          <span className="text-[10px] font-bold text-stone-400 uppercase">
            Total Driving Time
          </span>
          <div className="text-xl font-bold text-stone-900 mt-1 flex items-center gap-1.5">
            <Clock className="w-4 h-4 text-amber-600" />
            ~{itinerary.total_travel_time_mins} mins
          </div>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-stone-200 shadow-2xs">
          <span className="text-[10px] font-bold text-stone-400 uppercase">
            Sightseeing Time
          </span>
          <div className="text-xl font-bold text-stone-900 mt-1 flex items-center gap-1.5">
            <Compass className="w-4 h-4 text-emerald-600" />
            ~{Math.round(itinerary.total_sightseeing_time_mins / 60)} hrs {itinerary.total_sightseeing_time_mins % 60} mins
          </div>
        </div>

        <div className="bg-white p-4 rounded-2xl border border-stone-200 shadow-2xs">
          <span className="text-[10px] font-bold text-stone-400 uppercase">
            Estimated Return Time
          </span>
          <div className="text-xl font-bold text-stone-900 mt-1 flex items-center gap-1.5">
            🏁 {itinerary.return_stop.arrival_time}
          </div>
        </div>
      </div>

      {/* Detailed Chronological Timeline */}
      <div className="bg-white rounded-2xl border border-stone-200 shadow-xs p-6">
        <h3 className="font-serif font-bold text-stone-900 text-base mb-6 pb-3 border-b border-stone-100 flex items-center justify-between">
          <span>Step-by-Step Exploration Timeline</span>
          <span className="text-xs font-sans font-medium text-stone-500">
            Pace: {(itinerary.travel_preference || itinerary.travelPreference || 'balanced').toUpperCase()} • Mode: {itinerary.travel_mode.toUpperCase()}
          </span>
        </h3>

        <div className="relative pl-6 space-y-8 before:absolute before:left-3 before:top-2 before:bottom-2 before:w-0.5 before:bg-stone-200">
          {/* 1. Origin Departure */}
          <div className="relative flex items-start gap-4">
            <div className="absolute -left-6 top-1 w-6 h-6 rounded-full bg-amber-600 text-white flex items-center justify-center text-xs font-bold ring-4 ring-white shadow-xs">
              🏨
            </div>
            <div className="flex-1 bg-amber-50/70 p-4 rounded-xl border border-amber-200">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-amber-900 uppercase text-[10px]">
                  DEPARTURE POINT
                </span>
                <span className="font-bold font-mono text-stone-800">
                  {itinerary.departure_time} AM
                </span>
              </div>
              <h4 className="font-bold text-stone-900 text-sm mt-1">
                Depart from {itinerary.resort_name}
              </h4>
              <p className="text-xs text-stone-500 mt-0.5">
                Head out to first tourist destination. Check vehicle fuel and carry water.
              </p>
            </div>
          </div>

          {/* 2. Each Stop */}
          {itinerary.stops.map((stop, idx) => {
            const nextStopName =
              idx < itinerary.stops.length - 1
                ? itinerary.stops[idx + 1].attraction.name
                : `Return journey to ${itinerary.resort_name}`;

            return (
              <div key={stop.stop_order} className="relative flex items-start gap-4">
                <div className="absolute -left-6 top-1 w-6 h-6 rounded-full bg-brand-600 text-white flex items-center justify-center text-xs font-bold ring-4 ring-white shadow-xs">
                  {stop.stop_order}
                </div>

                <div className="flex-1 bg-stone-50/80 hover:bg-stone-50 p-4 rounded-xl border border-stone-200 transition space-y-3">
                  {/* Road Transit Info from Previous */}
                  <div className="flex items-center justify-between text-xs text-stone-500 pb-2 border-b border-stone-200/60">
                    <span className="flex items-center gap-1 font-semibold text-brand-700">
                      <Car className="w-3.5 h-3.5" />
                      {stop.distance_from_prev_km} km road drive (~{stop.travel_time_from_prev_mins} mins)
                    </span>
                    <span className="font-mono text-stone-400 text-[11px]">
                      From previous stop
                    </span>
                  </div>

                  {/* Stop Name & Schedule */}
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <h4 className="font-serif font-bold text-base text-stone-900">
                        Stop #{stop.stop_order}: {stop.attraction.name}
                      </h4>
                      <p className="text-xs text-stone-500 mt-0.5">
                        📍 {stop.attraction.locality} • Official Hours: {stop.attraction.opening_time} - {stop.attraction.closing_time}
                      </p>
                    </div>

                    <div className="text-right shrink-0">
                      <div className="text-xs font-bold text-stone-800">
                        Arrival: {stop.arrival_time}
                      </div>
                      <div className="text-xs text-stone-500">
                        Departure: {stop.departure_time}
                      </div>
                    </div>
                  </div>

                  {/* Opening hours warning if triggered */}
                  {stop.is_closed_warning && (
                    <div className="p-2.5 bg-red-50 text-red-700 rounded-lg text-xs border border-red-200 flex items-center gap-1.5 font-medium">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      {stop.warning_message}
                    </div>
                  )}

                  {/* Stop Highlights & Next Destination */}
                  <div className="pt-2 border-t border-stone-200/60 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
                    <div className="text-stone-600">
                      ⏱️ <strong>{stop.visiting_duration_mins} mins</strong> allocated for sightseeing & photography.
                    </div>
                    <div className="text-stone-500 font-medium">
                      Next: <span className="text-stone-800 font-bold">{nextStopName}</span>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}

          {/* 3. Return to Resort */}
          <div className="relative flex items-start gap-4">
            <div className="absolute -left-6 top-1 w-6 h-6 rounded-full bg-stone-900 text-white flex items-center justify-center text-xs font-bold ring-4 ring-white shadow-xs">
              🏁
            </div>
            <div className="flex-1 bg-stone-100 p-4 rounded-xl border border-stone-200">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-stone-700 uppercase text-[10px]">
                  CIRCUIT CONCLUSION
                </span>
                <span className="font-bold font-mono text-stone-900">
                  {itinerary.return_stop.arrival_time}
                </span>
              </div>
              <h4 className="font-bold text-stone-900 text-sm mt-1">
                Return Journey to {itinerary.resort_name}
              </h4>
              <p className="text-xs text-stone-600 mt-0.5">
                Completed {itinerary.return_stop.distance_km} km return leg (~{itinerary.return_stop.duration_mins} mins). Day tour successfully completed!
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
