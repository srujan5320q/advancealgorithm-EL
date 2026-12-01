import React, { useState } from 'react';
import {
  MapPin,
  ShieldCheck,
  Star,
  ExternalLink,
  PlusCircle,
  Search,
  Sparkles,
  Navigation,
} from 'lucide-react';
import { Resort } from '../../types';
import { geocodeAddress } from '../../services/geoService';

interface ResortSelectorProps {
  resorts: Resort[];
  selectedResort: Resort | { id: string; name: string; lat: number; lng: number };
  onSelectResort: (resort: Resort | { id: string; name: string; lat: number; lng: number }) => void;
  onViewResortDetails: (resort: Resort) => void;
  onClose: () => void;
}

export const ResortSelector: React.FC<ResortSelectorProps> = ({
  resorts,
  selectedResort,
  onSelectResort,
  onViewResortDetails,
  onClose,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [customOriginName, setCustomOriginName] = useState('');
  const [customLat, setCustomLat] = useState('');
  const [customLng, setCustomLng] = useState('');
  const [isVerifying, setIsVerifying] = useState(false);
  const [showCustomForm, setShowCustomForm] = useState(false);
  const [customError, setCustomError] = useState<string | null>(null);

  const filteredResorts = resorts.filter(
    (r) =>
      r.name.toLowerCase().includes(searchTerm.toLowerCase()) ||
      r.locality.toLowerCase().includes(searchTerm.toLowerCase()) ||
      r.city.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const handleCustomGeocode = async () => {
    if (!customOriginName.trim()) return;
    setIsVerifying(true);
    setCustomError(null);

    const result = await geocodeAddress(customOriginName);
    setIsVerifying(false);

    if (result) {
      setCustomLat(result.lat.toFixed(6));
      setCustomLng(result.lng.toFixed(6));
    } else {
      setCustomError('Could not automatically geocode location. Please input coordinates manually.');
    }
  };

  const handleApplyCustomOrigin = () => {
    const lat = parseFloat(customLat);
    const lng = parseFloat(customLng);

    if (isNaN(lat) || isNaN(lng) || lat < -90 || lat > 90 || lng < -180 || lng > 180) {
      setCustomError('Please enter valid decimal coordinates (Lat -90 to 90, Lng -180 to 180).');
      return;
    }

    onSelectResort({
      id: `custom_${Date.now()}`,
      name: customOriginName || `Custom Location (${lat.toFixed(4)}, ${lng.toFixed(4)})`,
      lat,
      lng,
    });
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-xs">
      <div className="bg-white rounded-2xl shadow-2xl max-w-4xl w-full max-h-[90vh] flex flex-col overflow-hidden border border-stone-200">
        {/* Header */}
        <div className="p-5 border-b border-stone-200 flex items-center justify-between bg-stone-50/50">
          <div>
            <div className="flex items-center gap-2">
              <span className="p-1.5 rounded-lg bg-earth-100 text-earth-800">
                <MapPin className="w-5 h-5" />
              </span>
              <h2 className="text-xl font-bold font-serif text-stone-900">
                Choose Base Resort & Starting Point
              </h2>
            </div>
            <p className="text-xs text-stone-500 mt-1">
              Select an officially verified luxury/heritage resort or specify your custom starting origin.
            </p>
          </div>
          <button
            onClick={onClose}
            className="text-stone-400 hover:text-stone-700 text-sm font-semibold p-2 rounded-lg hover:bg-stone-100"
          >
            ✕
          </button>
        </div>

        {/* Search & Custom Toggle Bar */}
        <div className="p-4 border-b border-stone-100 flex flex-col sm:flex-row items-center justify-between gap-3 bg-white">
          <div className="relative flex-1 w-full">
            <Search className="w-4 h-4 text-stone-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Search resorts by name, locality, or district..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full pl-9 pr-3 py-2 text-xs border border-stone-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
          </div>

          <button
            onClick={() => setShowCustomForm(!showCustomForm)}
            className="w-full sm:w-auto px-3.5 py-2 text-xs font-semibold text-brand-800 bg-brand-50 hover:bg-brand-100 border border-brand-200 rounded-xl transition flex items-center justify-center gap-1.5 cursor-pointer shrink-0"
          >
            <PlusCircle className="w-4 h-4" />
            {showCustomForm ? 'View Verified Resorts' : 'Use Custom Starting Location'}
          </button>
        </div>

        {/* Content Area */}
        <div className="flex-1 overflow-y-auto p-5">
          {showCustomForm ? (
            /* Custom Origin Form */
            <div className="max-w-xl mx-auto bg-stone-50 p-6 rounded-2xl border border-stone-200 space-y-4">
              <div className="flex items-center gap-2 text-brand-800 font-bold text-sm">
                <Navigation className="w-4 h-4" />
                Specify Custom Starting Coordinates
              </div>
              <p className="text-xs text-stone-600">
                You can explore tourist attractions and plan itineraries from your own villa, homestay, railway station, or custom GPS coordinates.
              </p>

              <div>
                <label className="block text-xs font-semibold text-stone-700 mb-1">
                  Location Name / Address
                </label>
                <div className="flex gap-2">
                  <input
                    type="text"
                    placeholder="e.g. Hospet Junction Railway Station or Kamalapura Homestay"
                    value={customOriginName}
                    onChange={(e) => setCustomOriginName(e.target.value)}
                    className="flex-1 px-3 py-2 text-xs border border-stone-300 rounded-xl bg-white focus:outline-none focus:ring-2 focus:ring-brand-500"
                  />
                  <button
                    onClick={handleCustomGeocode}
                    disabled={isVerifying || !customOriginName.trim()}
                    className="px-3 py-2 text-xs font-semibold bg-stone-800 text-white rounded-xl hover:bg-stone-900 disabled:opacity-50 transition shrink-0 cursor-pointer"
                  >
                    {isVerifying ? 'Searching...' : 'Geocode'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold text-stone-700 mb-1">
                    Latitude (decimal)
                  </label>
                  <input
                    type="number"
                    step="0.000001"
                    placeholder="15.3090"
                    value={customLat}
                    onChange={(e) => setCustomLat(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-stone-300 rounded-xl bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 font-mono"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-stone-700 mb-1">
                    Longitude (decimal)
                  </label>
                  <input
                    type="number"
                    step="0.000001"
                    placeholder="76.4710"
                    value={customLng}
                    onChange={(e) => setCustomLng(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-stone-300 rounded-xl bg-white focus:outline-none focus:ring-2 focus:ring-brand-500 font-mono"
                  />
                </div>
              </div>

              {customError && (
                <div className="p-2.5 bg-red-50 text-red-700 text-xs rounded-xl border border-red-200">
                  {customError}
                </div>
              )}

              <div className="pt-2 flex justify-end gap-2">
                <button
                  onClick={() => setShowCustomForm(false)}
                  className="px-4 py-2 text-xs font-semibold text-stone-600 hover:text-stone-800"
                >
                  Cancel
                </button>
                <button
                  onClick={handleApplyCustomOrigin}
                  disabled={!customLat || !customLng}
                  className="px-5 py-2 text-xs font-bold bg-brand-600 hover:bg-brand-700 text-white rounded-xl shadow-xs transition disabled:opacity-50 cursor-pointer"
                >
                  Set as Exploration Base
                </button>
              </div>
            </div>
          ) : (
            /* Verified Resorts Grid */
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {filteredResorts.map((resort) => {
                const isSelected = selectedResort.id === resort.id;
                return (
                  <div
                    key={resort.id}
                    className={`group rounded-2xl border transition-all duration-200 overflow-hidden bg-white flex flex-col ${
                      isSelected
                        ? 'border-brand-600 ring-2 ring-brand-500/20 shadow-md'
                        : 'border-stone-200 hover:border-earth-400 hover:shadow-md'
                    }`}
                  >
                    {/* Resort Image */}
                    <div className="relative h-44 w-full bg-stone-100 overflow-hidden">
                      <img
                        src={
                          resort.images[0] ||
                          'https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=800&q=80'
                        }
                        alt={resort.name}
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
                      />
                      <div className="absolute inset-0 bg-gradient-to-t from-stone-900/70 via-transparent to-transparent" />

                      {/* Verified Badge */}
                      <div className="absolute top-3 left-3 flex items-center gap-1 px-2 py-1 bg-white/95 backdrop-blur-xs rounded-lg text-[10px] font-bold text-emerald-800 border border-emerald-200 shadow-xs">
                        <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                        Verified Location
                      </div>

                      {/* Price Range */}
                      <div className="absolute top-3 right-3 px-2 py-1 bg-stone-900/80 backdrop-blur-xs rounded-lg text-[10px] font-bold text-amber-300">
                        {resort.price_range}
                      </div>

                      {/* Rating & Location Tag */}
                      <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-white text-xs">
                        <div className="flex items-center gap-1 font-semibold">
                          <Star className="w-3.5 h-3.5 fill-amber-400 text-amber-400" />
                          <span>{resort.rating}</span>
                        </div>
                        <div className="text-[11px] font-mono text-stone-200">
                          {resort.lat.toFixed(4)}, {resort.lng.toFixed(4)}
                        </div>
                      </div>
                    </div>

                    {/* Resort Details */}
                    <div className="p-4 flex-1 flex flex-col justify-between">
                      <div>
                        <h3 className="font-bold font-serif text-base text-stone-900 group-hover:text-brand-800 transition">
                          {resort.name}
                        </h3>
                        <p className="text-xs text-stone-500 mt-1 line-clamp-1">
                          📍 {resort.address}
                        </p>
                        <p className="text-xs text-stone-600 mt-2 line-clamp-2 leading-relaxed">
                          {resort.description}
                        </p>

                        {/* Facilities Pills */}
                        <div className="flex flex-wrap gap-1 mt-3">
                          {resort.facilities.slice(0, 4).map((f, i) => (
                            <span
                              key={i}
                              className="px-2 py-0.5 bg-stone-100 text-stone-600 text-[10px] rounded-md font-medium"
                            >
                              {f}
                            </span>
                          ))}
                          {resort.facilities.length > 4 && (
                            <span className="px-1.5 py-0.5 bg-stone-50 text-stone-400 text-[10px] rounded-md">
                              +{resort.facilities.length - 4}
                            </span>
                          )}
                        </div>
                      </div>

                      {/* Action Buttons */}
                      <div className="flex items-center gap-2 mt-4 pt-3 border-t border-stone-100">
                        <button
                          onClick={() => onViewResortDetails(resort)}
                          className="flex-1 px-3 py-2 text-xs font-semibold text-stone-700 bg-stone-100 hover:bg-stone-200 rounded-xl transition flex items-center justify-center gap-1 cursor-pointer"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                          Full Profile
                        </button>

                        <button
                          onClick={() => {
                            onSelectResort(resort);
                            onClose();
                          }}
                          className={`flex-1 px-3 py-2 text-xs font-bold rounded-xl transition flex items-center justify-center gap-1.5 cursor-pointer ${
                            isSelected
                              ? 'bg-brand-700 text-white shadow-xs'
                              : 'bg-brand-600 hover:bg-brand-700 text-white'
                          }`}
                        >
                          {isSelected ? (
                            <>
                              <ShieldCheck className="w-3.5 h-3.5" />
                              Active Base
                            </>
                          ) : (
                            'Set as Base'
                          )}
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
