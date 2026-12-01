import React, { useState } from 'react';
import {
  MapPin,
  ShieldCheck,
  Star,
  Phone,
  Mail,
  Globe,
  CheckCircle,
  Calendar,
  X,
  Compass,
} from 'lucide-react';
import { Resort } from '../../types';

interface ResortDetailsModalProps {
  resort: Resort;
  isSelected: boolean;
  onSelectAsBase: (resort: Resort) => void;
  onClose: () => void;
}

export const ResortDetailsModal: React.FC<ResortDetailsModalProps> = ({
  resort,
  isSelected,
  onSelectAsBase,
  onClose,
}) => {
  const [activeImageIndex, setActiveImageIndex] = useState(0);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-stone-900/60 backdrop-blur-xs">
      <div className="bg-white rounded-2xl shadow-2xl max-w-3xl w-full max-h-[92vh] flex flex-col overflow-hidden border border-stone-200">
        {/* Header Bar */}
        <div className="p-4 border-b border-stone-100 flex items-center justify-between bg-stone-50/60">
          <div className="flex items-center gap-2">
            <span className="px-2 py-0.5 rounded-md text-[10px] font-bold bg-amber-100 text-amber-900 border border-amber-200">
              RESORT RECORD
            </span>
            <span className="text-xs font-mono text-stone-500">
              ID: {resort.id}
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
                src={resort.images[activeImageIndex] || resort.images[0]}
                alt={resort.name}
                className="w-full h-full object-cover"
              />
              <div className="absolute bottom-3 right-3 px-2 py-1 bg-black/60 backdrop-blur-xs rounded-lg text-white text-[11px] font-medium">
                Photo {activeImageIndex + 1} of {resort.images.length}
              </div>
            </div>

            {resort.images.length > 1 && (
              <div className="flex gap-2 mt-2.5 overflow-x-auto pb-1">
                {resort.images.map((img, i) => (
                  <button
                    key={i}
                    onClick={() => setActiveImageIndex(i)}
                    className={`w-16 h-12 rounded-lg overflow-hidden shrink-0 border-2 transition ${
                      activeImageIndex === i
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

          {/* Title & Coordinates Card */}
          <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-2xl font-bold font-serif text-stone-900">
                  {resort.name}
                </h1>
                <div className="flex items-center gap-1 px-2 py-0.5 bg-emerald-100 text-emerald-800 rounded-md text-[11px] font-semibold border border-emerald-300">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                  Verified Coordinates
                </div>
              </div>
              <p className="text-xs text-stone-500 mt-1 flex items-center gap-1.5">
                <MapPin className="w-3.5 h-3.5 text-stone-400 shrink-0" />
                {resort.address}, {resort.locality}, {resort.city}, {resort.district}, {resort.state} - {resort.postal_code}
              </p>
            </div>

            {/* Geographical Coordinates Badge */}
            <div className="bg-stone-50 p-3 rounded-xl border border-stone-200 text-right shrink-0">
              <div className="text-[10px] uppercase font-bold text-stone-400">
                Exact GIS Coordinates
              </div>
              <div className="font-mono text-xs font-bold text-stone-800 mt-0.5">
                {resort.lat.toFixed(6)}° N, {resort.lng.toFixed(6)}° E
              </div>
              <div className="text-[10px] text-emerald-700 font-medium mt-0.5">
                Source: {resort.source}
              </div>
            </div>
          </div>

          {/* Key Facts Pills */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="p-3 bg-earth-50 rounded-xl border border-earth-200">
              <span className="text-[10px] uppercase font-bold text-earth-700">
                Rating
              </span>
              <div className="flex items-center gap-1 mt-1">
                <Star className="w-4 h-4 fill-amber-400 text-amber-400" />
                <span className="font-bold text-sm text-stone-900">
                  {resort.rating} / 5.0
                </span>
              </div>
            </div>

            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-500">
                Price Category
              </span>
              <div className="font-bold text-sm text-stone-900 mt-1">
                {resort.price_range}
              </div>
            </div>

            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-500">
                Last Verified
              </span>
              <div className="font-medium text-xs text-stone-800 mt-1">
                {new Date(resort.verified_at).toLocaleDateString()}
              </div>
            </div>

            <div className="p-3 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-500">
                Destination
              </span>
              <div className="font-bold text-xs text-stone-900 mt-1 capitalize">
                {resort.destination_id}
              </div>
            </div>
          </div>

          {/* Description */}
          <div>
            <h3 className="font-serif font-bold text-stone-900 text-sm mb-1.5">
              Property Description
            </h3>
            <p className="text-xs text-stone-600 leading-relaxed">
              {resort.description}
            </p>
          </div>

          {/* Facilities */}
          <div>
            <h3 className="font-serif font-bold text-stone-900 text-sm mb-2">
              Available Facilities & Amenities
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {resort.facilities.map((fac, idx) => (
                <div
                  key={idx}
                  className="flex items-center gap-2 p-2 bg-stone-50 rounded-lg text-xs text-stone-700 border border-stone-100"
                >
                  <CheckCircle className="w-3.5 h-3.5 text-brand-600 shrink-0" />
                  <span>{fac}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Accommodation Types */}
          {resort.accommodation_types && resort.accommodation_types.length > 0 && (
            <div>
              <h3 className="font-serif font-bold text-stone-900 text-sm mb-2">
                Accommodation Types
              </h3>
              <div className="flex flex-wrap gap-2">
                {resort.accommodation_types.map((type, idx) => (
                  <span
                    key={idx}
                    className="px-3 py-1 bg-earth-100/70 text-earth-900 text-xs rounded-lg font-medium border border-earth-200"
                  >
                    🛏️ {type}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Contact Information */}
          <div className="p-4 bg-stone-50 rounded-xl border border-stone-200 flex flex-wrap gap-4 text-xs text-stone-700">
            {resort.contact_phone && (
              <div className="flex items-center gap-1.5">
                <Phone className="w-4 h-4 text-stone-400" />
                <span>{resort.contact_phone}</span>
              </div>
            )}
            {resort.contact_email && (
              <div className="flex items-center gap-1.5">
                <Mail className="w-4 h-4 text-stone-400" />
                <span>{resort.contact_email}</span>
              </div>
            )}
            {resort.website && (
              <a
                href={resort.website}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-1.5 text-brand-700 hover:underline"
              >
                <Globe className="w-4 h-4" />
                <span>Visit Official Website</span>
              </a>
            )}
          </div>
        </div>

        {/* Footer Actions */}
        <div className="p-4 border-t border-stone-200 bg-stone-50/80 flex items-center justify-between">
          <div className="text-xs text-stone-500">
            {isSelected ? 'Currently active as starting point' : 'Ready to explore attractions around this resort'}
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-4 py-2 text-xs font-semibold text-stone-700 hover:text-stone-900"
            >
              Close
            </button>
            <button
              onClick={() => {
                onSelectAsBase(resort);
                onClose();
              }}
              className="px-5 py-2 text-xs font-bold bg-brand-600 hover:bg-brand-700 text-white rounded-xl shadow-xs transition flex items-center gap-1.5 cursor-pointer"
            >
              <Compass className="w-4 h-4" />
              {isSelected ? 'Keep as Active Base' : 'Set as Starting Base & Plan Routes'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
