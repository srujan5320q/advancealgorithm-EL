import React from 'react';
import {
  FolderHeart,
  Calendar,
  Clock,
  Car,
  Trash2,
  ExternalLink,
  Share2,
  MapPin,
  Sparkles,
} from 'lucide-react';
import { Itinerary } from '../../types';
import { deleteSavedItinerary } from '../../services/storageService';

interface SavedTripsViewProps {
  savedItineraries: Itinerary[];
  onOpenItinerary: (itinerary: Itinerary) => void;
  onRefreshSavedTrips: () => void;
  onStartNewTrip: () => void;
}

export const SavedTripsView: React.FC<SavedTripsViewProps> = ({
  savedItineraries,
  onOpenItinerary,
  onRefreshSavedTrips,
  onStartNewTrip,
}) => {
  const handleDelete = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (confirm('Delete this saved itinerary?')) {
      deleteSavedItinerary(id);
      onRefreshSavedTrips();
    }
  };

  const handleShare = (itinerary: Itinerary, e: React.MouseEvent) => {
    e.stopPropagation();
    const shareText = `Check out my tour itinerary from ${itinerary.resort_name}: ${itinerary.stops.length} attractions covering ${itinerary.total_distance_km} km on TOUR EXPLORE!`;
    if (navigator.share) {
      navigator.share({
        title: itinerary.title,
        text: shareText,
        url: window.location.href,
      }).catch(() => {});
    } else {
      navigator.clipboard.writeText(shareText);
      alert('Trip details copied to clipboard!');
    }
  };

  return (
    <div className="space-y-6 max-w-5xl mx-auto">
      {/* Top Banner */}
      <div className="bg-white p-6 rounded-2xl border border-stone-200 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-pink-100 text-pink-800">
              <FolderHeart className="w-5 h-5 text-pink-700" />
            </span>
            <h2 className="text-xl font-bold font-serif text-stone-900">
              Saved Itineraries & Trips
            </h2>
          </div>
          <p className="text-xs text-stone-500 mt-1">
            Access, inspect, re-optimize, and share your planned sightseeing journeys.
          </p>
        </div>

        <button
          onClick={onStartNewTrip}
          className="px-4 py-2 bg-brand-600 hover:bg-brand-700 text-white text-xs font-bold rounded-xl transition cursor-pointer shrink-0"
        >
          + Plan New Sightseeing Journey
        </button>
      </div>

      {savedItineraries.length === 0 ? (
        <div className="bg-white rounded-2xl p-12 text-center border border-stone-200 shadow-xs space-y-3">
          <div className="w-12 h-12 rounded-2xl bg-earth-100 text-earth-800 flex items-center justify-center mx-auto">
            <FolderHeart className="w-6 h-6 text-earth-800" />
          </div>
          <h3 className="font-serif font-bold text-base text-stone-900">
            No Saved Trips Yet
          </h3>
          <p className="text-xs text-stone-500 max-w-sm mx-auto">
            When you create an itinerary in the <strong>Itinerary Schedule</strong> tab, click <strong>Save Trip</strong> to preserve your journey here.
          </p>
          <button
            onClick={onStartNewTrip}
            className="mt-2 px-4 py-2 bg-stone-900 hover:bg-black text-white text-xs font-bold rounded-xl transition cursor-pointer"
          >
            Start Exploring Attractions
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {savedItineraries.map((itin) => (
            <div
              key={itin.id}
              onClick={() => onOpenItinerary(itin)}
              className="group bg-white rounded-2xl p-5 border border-stone-200 hover:border-earth-400 hover:shadow-md transition cursor-pointer flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between gap-2 pb-3 border-b border-stone-100">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-brand-100 text-brand-800 uppercase">
                    {itin.is_optimized ? '2-Opt Optimized' : 'Custom Order'}
                  </span>
                  <span className="text-xs font-medium text-stone-400">
                    {itin.travel_date}
                  </span>
                </div>

                <h3 className="font-serif font-bold text-base text-stone-900 group-hover:text-brand-800 transition mt-3">
                  {itin.title}
                </h3>
                <p className="text-xs text-stone-500 mt-0.5 flex items-center gap-1">
                  <MapPin className="w-3.5 h-3.5 text-stone-400" /> Base: {itin.resort_name}
                </p>

                {/* Metrics */}
                <div className="grid grid-cols-3 gap-2 mt-4 text-xs bg-stone-50 p-2.5 rounded-xl border border-stone-100">
                  <div>
                    <span className="text-[10px] text-stone-400 block font-semibold">
                      ROAD DISTANCE
                    </span>
                    <span className="font-bold text-stone-800">
                      {itin.total_distance_km} km
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-stone-400 block font-semibold">
                      STOPS
                    </span>
                    <span className="font-bold text-stone-800">
                      {itin.stops.length} locations
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-stone-400 block font-semibold">
                      RETURN TIME
                    </span>
                    <span className="font-bold text-stone-800">
                      {itin.return_stop?.arrival_time || '18:00'}
                    </span>
                  </div>
                </div>

                {/* Stops Preview */}
                <div className="mt-3 flex flex-wrap gap-1">
                  {itin.stops.slice(0, 3).map((s, idx) => (
                    <span
                      key={idx}
                      className="px-2 py-0.5 bg-earth-50 text-earth-900 border border-earth-200 rounded text-[10px]"
                    >
                      {idx + 1}. {s.attraction.name.split(' ')[0]}
                    </span>
                  ))}
                  {itin.stops.length > 3 && (
                    <span className="px-1.5 py-0.5 bg-stone-100 text-stone-500 rounded text-[10px]">
                      +{itin.stops.length - 3} more
                    </span>
                  )}
                </div>
              </div>

              {/* Action Buttons */}
              <div className="mt-4 pt-3 border-t border-stone-100 flex items-center justify-between">
                <span className="text-xs font-bold text-brand-700 flex items-center gap-1">
                  <ExternalLink className="w-3.5 h-3.5" /> Open Itinerary
                </span>

                <div className="flex items-center gap-1">
                  <button
                    onClick={(e) => handleShare(itin, e)}
                    className="p-1.5 text-stone-500 hover:text-stone-800 hover:bg-stone-100 rounded-lg transition"
                    title="Share itinerary"
                  >
                    <Share2 className="w-3.5 h-3.5" />
                  </button>
                  <button
                    onClick={(e) => handleDelete(itin.id, e)}
                    className="p-1.5 text-red-500 hover:text-red-700 hover:bg-red-50 rounded-lg transition"
                    title="Delete itinerary"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
