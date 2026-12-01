import React, { useState } from 'react';
import {
  Settings,
  Plus,
  Edit2,
  Trash2,
  ShieldCheck,
  MapPin,
  RotateCcw,
  Layers,
  Users,
  Compass,
  CheckCircle,
  Database,
  BarChart3,
  Calendar,
} from 'lucide-react';
import { Resort, Attraction, CategoryId } from '../../types';
import { SEED_CATEGORIES } from '../../data/seedData';
import {
  addOrUpdateResort,
  deleteStoredResort,
  addOrUpdateAttraction,
  deleteStoredAttraction,
  getSavedItineraries,
} from '../../services/storageService';
import { clearRouteCache, getRouteCacheStats } from '../../services/routingService';
import { geocodeAddress } from '../../services/geoService';

interface AdminDashboardProps {
  resorts: Resort[];
  attractions: Attraction[];
  onDataModified: () => void;
  activeDestinationId: string;
}

export const AdminDashboard: React.FC<AdminDashboardProps> = ({
  resorts,
  attractions,
  onDataModified,
  activeDestinationId,
}) => {
  const [activeTab, setActiveTab] = useState<'resorts' | 'attractions' | 'cache' | 'analytics'>('resorts');

  // Resort Form State
  const [editingResort, setEditingResort] = useState<Partial<Resort> | null>(null);
  const [resortGeocodeQuery, setResortGeocodeQuery] = useState('');
  const [isGeocoding, setIsGeocoding] = useState(false);

  // Attraction Form State
  const [editingAttraction, setEditingAttraction] = useState<Partial<Attraction> | null>(null);

  const savedItineraries = getSavedItineraries();
  const cacheStats = getRouteCacheStats();

  // Handle Geocoding in Resort Form
  const handleVerifyResortCoords = async () => {
    if (!resortGeocodeQuery.trim()) return;
    setIsGeocoding(true);
    const result = await geocodeAddress(resortGeocodeQuery);
    setIsGeocoding(false);

    if (result && editingResort) {
      setEditingResort({
        ...editingResort,
        lat: result.lat,
        lng: result.lng,
        address: editingResort.address || result.displayName,
        source: 'Verified OpenStreetMap GPS Survey',
      });
    } else {
      alert('Could not verify coordinates from geocoding service. Please enter coordinates manually.');
    }
  };

  const handleSaveResort = (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingResort?.name || !editingResort?.lat || !editingResort?.lng) {
      alert('Please provide name and valid coordinates');
      return;
    }

    const resortObj: Resort = {
      id: editingResort.id || `resort_${Date.now()}`,
      destination_id: editingResort.destination_id || activeDestinationId,
      name: editingResort.name,
      address: editingResort.address || 'Address on file',
      locality: editingResort.locality || 'Locality',
      city: editingResort.city || 'City',
      district: editingResort.district || 'District',
      state: editingResort.state || 'Karnataka',
      country: editingResort.country || 'India',
      postal_code: editingResort.postal_code || '583221',
      lat: parseFloat(String(editingResort.lat)),
      lng: parseFloat(String(editingResort.lng)),
      description: editingResort.description || 'Verified hospitality property.',
      images: editingResort.images && editingResort.images.length > 0
        ? editingResort.images
        : ['https://images.unsplash.com/photo-1566073771259-6a8506099945?auto=format&fit=crop&w=800&q=80'],
      contact_phone: editingResort.contact_phone || '+91 80 4118 7000',
      contact_email: editingResort.contact_email || 'info@resort.com',
      facilities: editingResort.facilities || ['Swimming Pool', 'Spa', 'Restaurant', 'Wi-Fi'],
      accommodation_types: ['Deluxe Suite', 'Villa'],
      price_range: editingResort.price_range || '₹₹₹ (Premium)',
      rating: editingResort.rating || 4.7,
      source: editingResort.source || 'Admin Verified Record',
      verified_at: new Date().toISOString(),
    };

    addOrUpdateResort(resortObj);
    onDataModified();
    setEditingResort(null);
  };

  const handleDeleteResort = (id: string) => {
    if (confirm('Are you sure you want to delete this resort record?')) {
      deleteStoredResort(id);
      onDataModified();
    }
  };

  const handleSaveAttraction = (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingAttraction?.name || !editingAttraction?.lat || !editingAttraction?.lng) {
      alert('Please fill in attraction name and coordinates.');
      return;
    }

    const attractionObj: Attraction = {
      id: editingAttraction.id || `attraction_${Date.now()}`,
      destination_id: editingAttraction.destination_id || activeDestinationId,
      category_id: (editingAttraction.category_id as CategoryId) || 'monuments',
      name: editingAttraction.name,
      address: editingAttraction.address || 'Address',
      locality: editingAttraction.locality || 'Area',
      city: editingAttraction.city || 'Hampi',
      district: editingAttraction.district || 'Vijayanagara',
      state: editingAttraction.state || 'Karnataka',
      lat: parseFloat(String(editingAttraction.lat)),
      lng: parseFloat(String(editingAttraction.lng)),
      description: editingAttraction.description || 'Historical point of interest.',
      historical_significance: editingAttraction.historical_significance || '',
      highlights: editingAttraction.highlights || ['Historic architecture', 'Photography spot'],
      images: editingAttraction.images && editingAttraction.images.length > 0
        ? editingAttraction.images
        : ['https://images.unsplash.com/photo-1600100397608-f010f44594c9?auto=format&fit=crop&w=800&q=80'],
      opening_time: editingAttraction.opening_time || '08:30',
      closing_time: editingAttraction.closing_time || '17:30',
      days_open: ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
      entry_fee_domestic: parseFloat(String(editingAttraction.entry_fee_domestic || 0)),
      entry_fee_foreign: parseFloat(String(editingAttraction.entry_fee_foreign || 0)),
      is_free_entry: editingAttraction.is_free_entry || false,
      recommended_duration_mins: parseInt(String(editingAttraction.recommended_duration_mins || 60), 10),
      rating: editingAttraction.rating || 4.5,
      review_count: 100,
      facilities: ['Parking', 'Restrooms'],
      accessibility: ['Paved pathways'],
      source: 'Admin Verified Coordinate Entry',
      last_verified: new Date().toISOString(),
    };

    addOrUpdateAttraction(attractionObj);
    onDataModified();
    setEditingAttraction(null);
  };

  const handleDeleteAttraction = (id: string) => {
    if (confirm('Are you sure you want to delete this attraction?')) {
      deleteStoredAttraction(id);
      onDataModified();
    }
  };

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      {/* Header */}
      <div className="bg-stone-900 text-white p-6 rounded-2xl shadow-md flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-stone-800 text-amber-400">
              <Settings className="w-5 h-5" />
            </span>
            <h2 className="text-xl font-bold font-serif">
              TOUR EXPLORE Administrator Portal
            </h2>
          </div>
          <p className="text-xs text-stone-400 mt-1">
            Manage resort GIS records, coordinate verification, attraction catalog, and route calculation cache.
          </p>
        </div>

        {/* Tab Switcher */}
        <div className="flex items-center gap-1 bg-stone-800 p-1 rounded-xl text-xs">
          <button
            onClick={() => setActiveTab('resorts')}
            className={`px-3 py-1.5 rounded-lg font-medium transition ${
              activeTab === 'resorts'
                ? 'bg-brand-600 text-white'
                : 'text-stone-300 hover:text-white'
            }`}
          >
            Resorts ({resorts.length})
          </button>
          <button
            onClick={() => setActiveTab('attractions')}
            className={`px-3 py-1.5 rounded-lg font-medium transition ${
              activeTab === 'attractions'
                ? 'bg-brand-600 text-white'
                : 'text-stone-300 hover:text-white'
            }`}
          >
            Attractions ({attractions.length})
          </button>
          <button
            onClick={() => setActiveTab('cache')}
            className={`px-3 py-1.5 rounded-lg font-medium transition ${
              activeTab === 'cache'
                ? 'bg-brand-600 text-white'
                : 'text-stone-300 hover:text-white'
            }`}
          >
            Route Cache
          </button>
          <button
            onClick={() => setActiveTab('analytics')}
            className={`px-3 py-1.5 rounded-lg font-medium transition ${
              activeTab === 'analytics'
                ? 'bg-brand-600 text-white'
                : 'text-stone-300 hover:text-white'
            }`}
          >
            Analytics
          </button>
        </div>
      </div>

      {/* 1. RESORTS MANAGEMENT */}
      {activeTab === 'resorts' && (
        <div className="bg-white rounded-2xl border border-stone-200 shadow-xs p-6 space-y-6">
          <div className="flex items-center justify-between pb-4 border-b border-stone-100">
            <div>
              <h3 className="font-serif font-bold text-base text-stone-900">
                Resort Location Management
              </h3>
              <p className="text-xs text-stone-500">
                Every resort must maintain verified decimal latitude and longitude coordinates.
              </p>
            </div>

            <button
              onClick={() =>
                setEditingResort({
                  name: '',
                  destination_id: activeDestinationId,
                  lat: 15.309,
                  lng: 76.471,
                  address: '',
                  locality: '',
                  city: 'Hampi',
                  price_range: '₹₹₹ (Premium)',
                  rating: 4.6,
                  facilities: ['Pool', 'Restaurant', 'Wi-Fi'],
                  images: [''],
                })
              }
              className="px-4 py-2 bg-brand-600 hover:bg-brand-700 text-white text-xs font-bold rounded-xl flex items-center gap-1.5 transition cursor-pointer"
            >
              <Plus className="w-4 h-4" /> Add New Resort
            </button>
          </div>

          {/* Edit / Add Modal Form */}
          {editingResort && (
            <div className="p-5 bg-stone-50 rounded-2xl border border-stone-200 space-y-4">
              <h4 className="font-bold text-sm text-stone-900">
                {editingResort.id ? 'Edit Resort Record' : 'Add New Resort with Verified GPS'}
              </h4>

              {/* Geocode Helper */}
              <div className="p-3 bg-brand-50/70 rounded-xl border border-brand-200">
                <span className="text-xs font-bold text-brand-900 flex items-center gap-1">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                  Automatic Coordinate Verifier (Nominatim OpenStreetMap)
                </span>
                <div className="flex gap-2 mt-2">
                  <input
                    type="text"
                    placeholder="Enter resort address or name (e.g. Hyatt Place Hampi)..."
                    value={resortGeocodeQuery}
                    onChange={(e) => setResortGeocodeQuery(e.target.value)}
                    className="flex-1 px-3 py-1.5 text-xs border border-stone-300 rounded-lg bg-white"
                  />
                  <button
                    type="button"
                    onClick={handleVerifyResortCoords}
                    disabled={isGeocoding}
                    className="px-3 py-1.5 bg-stone-800 text-white text-xs font-semibold rounded-lg hover:bg-black shrink-0"
                  >
                    {isGeocoding ? 'Verifying...' : 'Verify Coordinates'}
                  </button>
                </div>
              </div>

              <form onSubmit={handleSaveResort} className="space-y-4 text-xs">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Resort Name *
                    </label>
                    <input
                      type="text"
                      required
                      value={editingResort.name || ''}
                      onChange={(e) =>
                        setEditingResort({ ...editingResort, name: e.target.value })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Full Street Address *
                    </label>
                    <input
                      type="text"
                      required
                      value={editingResort.address || ''}
                      onChange={(e) =>
                        setEditingResort({ ...editingResort, address: e.target.value })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Exact Latitude *
                    </label>
                    <input
                      type="number"
                      step="0.000001"
                      required
                      value={editingResort.lat || ''}
                      onChange={(e) =>
                        setEditingResort({
                          ...editingResort,
                          lat: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white font-mono"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Exact Longitude *
                    </label>
                    <input
                      type="number"
                      step="0.000001"
                      required
                      value={editingResort.lng || ''}
                      onChange={(e) =>
                        setEditingResort({
                          ...editingResort,
                          lng: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white font-mono"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      City / Locality
                    </label>
                    <input
                      type="text"
                      value={editingResort.locality || ''}
                      onChange={(e) =>
                        setEditingResort({ ...editingResort, locality: e.target.value })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Price Range
                    </label>
                    <input
                      type="text"
                      value={editingResort.price_range || ''}
                      onChange={(e) =>
                        setEditingResort({
                          ...editingResort,
                          price_range: e.target.value,
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>
                </div>

                <div>
                  <label className="block font-semibold text-stone-700 mb-1">
                    Image URL
                  </label>
                  <input
                    type="url"
                    value={editingResort.images?.[0] || ''}
                    onChange={(e) =>
                      setEditingResort({
                        ...editingResort,
                        images: [e.target.value],
                      })
                    }
                    className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                  />
                </div>

                <div>
                  <label className="block font-semibold text-stone-700 mb-1">
                    Description
                  </label>
                  <textarea
                    rows={3}
                    value={editingResort.description || ''}
                    onChange={(e) =>
                      setEditingResort({
                        ...editingResort,
                        description: e.target.value,
                      })
                    }
                    className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                  />
                </div>

                <div className="flex justify-end gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => setEditingResort(null)}
                    className="px-4 py-2 text-stone-600 hover:text-stone-800"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="px-5 py-2 bg-brand-600 hover:bg-brand-700 text-white font-bold rounded-xl"
                  >
                    Save Resort Record
                  </button>
                </div>
              </form>
            </div>
          )}

          {/* Resorts List Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-stone-100/70 border-b border-stone-200">
                  <th className="p-3 font-bold text-stone-700">Resort Name</th>
                  <th className="p-3 font-bold text-stone-700">Destination</th>
                  <th className="p-3 font-bold text-stone-700">Coordinates (GPS)</th>
                  <th className="p-3 font-bold text-stone-700">Rating</th>
                  <th className="p-3 font-bold text-stone-700 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {resorts.map((r) => (
                  <tr key={r.id} className="hover:bg-stone-50 transition">
                    <td className="p-3 font-bold text-stone-900">
                      <div>{r.name}</div>
                      <div className="text-[11px] text-stone-400 font-normal">
                        {r.address}
                      </div>
                    </td>
                    <td className="p-3 uppercase text-stone-600 font-medium">
                      {r.destination_id}
                    </td>
                    <td className="p-3 font-mono text-stone-700">
                      {r.lat.toFixed(5)}, {r.lng.toFixed(5)}
                    </td>
                    <td className="p-3 text-stone-800 font-semibold">
                      ⭐ {r.rating}
                    </td>
                    <td className="p-3 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <button
                          onClick={() => setEditingResort(r)}
                          className="p-1.5 text-stone-600 hover:text-stone-900 hover:bg-stone-100 rounded-lg"
                          title="Edit"
                        >
                          <Edit2 className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => handleDeleteResort(r.id)}
                          className="p-1.5 text-red-500 hover:text-red-700 hover:bg-red-50 rounded-lg"
                          title="Delete"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 2. ATTRACTIONS MANAGEMENT */}
      {activeTab === 'attractions' && (
        <div className="bg-white rounded-2xl border border-stone-200 shadow-xs p-6 space-y-6">
          <div className="flex items-center justify-between pb-4 border-b border-stone-100">
            <div>
              <h3 className="font-serif font-bold text-base text-stone-900">
                Tourist Attraction Catalog
              </h3>
              <p className="text-xs text-stone-500">
                Manage attraction coordinates, entry tickets, operating hours, and 12-category tags.
              </p>
            </div>

            <button
              onClick={() =>
                setEditingAttraction({
                  name: '',
                  destination_id: activeDestinationId,
                  category_id: 'monuments',
                  lat: 15.335,
                  lng: 76.46,
                  address: '',
                  locality: 'Hampi',
                  city: 'Hampi',
                  opening_time: '08:30',
                  closing_time: '17:30',
                  entry_fee_domestic: 40,
                  entry_fee_foreign: 600,
                  recommended_duration_mins: 60,
                  rating: 4.8,
                  images: [''],
                })
              }
              className="px-4 py-2 bg-brand-600 hover:bg-brand-700 text-white text-xs font-bold rounded-xl flex items-center gap-1.5 transition cursor-pointer"
            >
              <Plus className="w-4 h-4" /> Add Tourist Attraction
            </button>
          </div>

          {/* Attraction Add/Edit Form */}
          {editingAttraction && (
            <div className="p-5 bg-stone-50 rounded-2xl border border-stone-200 space-y-4">
              <h4 className="font-bold text-sm text-stone-900">
                {editingAttraction.id ? 'Edit Attraction' : 'Register New Tourist Attraction'}
              </h4>

              <form onSubmit={handleSaveAttraction} className="space-y-4 text-xs">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Attraction Name *
                    </label>
                    <input
                      type="text"
                      required
                      value={editingAttraction.name || ''}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          name: e.target.value,
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Category *
                    </label>
                    <select
                      value={editingAttraction.category_id || 'monuments'}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          category_id: e.target.value as CategoryId,
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    >
                      {SEED_CATEGORIES.map((cat) => (
                        <option key={cat.id} value={cat.id}>
                          {cat.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Latitude *
                    </label>
                    <input
                      type="number"
                      step="0.000001"
                      required
                      value={editingAttraction.lat || ''}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          lat: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white font-mono"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Longitude *
                    </label>
                    <input
                      type="number"
                      step="0.000001"
                      required
                      value={editingAttraction.lng || ''}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          lng: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white font-mono"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Opening Time
                    </label>
                    <input
                      type="time"
                      value={editingAttraction.opening_time || '08:30'}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          opening_time: e.target.value,
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Closing Time
                    </label>
                    <input
                      type="time"
                      value={editingAttraction.closing_time || '17:30'}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          closing_time: e.target.value,
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Domestic Ticket (₹)
                    </label>
                    <input
                      type="number"
                      value={editingAttraction.entry_fee_domestic || 0}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          entry_fee_domestic: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Foreign Ticket (₹)
                    </label>
                    <input
                      type="number"
                      value={editingAttraction.entry_fee_foreign || 0}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          entry_fee_foreign: parseFloat(e.target.value),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>

                  <div>
                    <label className="block font-semibold text-stone-700 mb-1">
                      Duration (Mins)
                    </label>
                    <input
                      type="number"
                      value={editingAttraction.recommended_duration_mins || 60}
                      onChange={(e) =>
                        setEditingAttraction({
                          ...editingAttraction,
                          recommended_duration_mins: parseInt(e.target.value, 10),
                        })
                      }
                      className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                    />
                  </div>
                </div>

                <div>
                  <label className="block font-semibold text-stone-700 mb-1">
                    Description
                  </label>
                  <textarea
                    rows={3}
                    value={editingAttraction.description || ''}
                    onChange={(e) =>
                      setEditingAttraction({
                        ...editingAttraction,
                        description: e.target.value,
                      })
                    }
                    className="w-full px-3 py-2 border border-stone-300 rounded-xl bg-white"
                  />
                </div>

                <div className="flex justify-end gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => setEditingAttraction(null)}
                    className="px-4 py-2 text-stone-600 hover:text-stone-800"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="px-5 py-2 bg-brand-600 hover:bg-brand-700 text-white font-bold rounded-xl"
                  >
                    Save Attraction Record
                  </button>
                </div>
              </form>
            </div>
          )}

          {/* Attractions Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="bg-stone-100/70 border-b border-stone-200">
                  <th className="p-3 font-bold text-stone-700">Name & Category</th>
                  <th className="p-3 font-bold text-stone-700">Coordinates</th>
                  <th className="p-3 font-bold text-stone-700">Hours</th>
                  <th className="p-3 font-bold text-stone-700">Entry Fee</th>
                  <th className="p-3 font-bold text-stone-700 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-100">
                {attractions.map((a) => (
                  <tr key={a.id} className="hover:bg-stone-50 transition">
                    <td className="p-3">
                      <div className="font-bold text-stone-900">{a.name}</div>
                      <div className="text-[10px] text-stone-500 uppercase">
                        {a.category_id}
                      </div>
                    </td>
                    <td className="p-3 font-mono text-stone-700">
                      {a.lat.toFixed(5)}, {a.lng.toFixed(5)}
                    </td>
                    <td className="p-3 text-stone-600">
                      {a.opening_time} - {a.closing_time}
                    </td>
                    <td className="p-3 text-stone-800 font-semibold">
                      {a.is_free_entry ? 'Free' : `₹${a.entry_fee_domestic}`}
                    </td>
                    <td className="p-3 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <button
                          onClick={() => setEditingAttraction(a)}
                          className="p-1.5 text-stone-600 hover:text-stone-900 hover:bg-stone-100 rounded-lg"
                        >
                          <Edit2 className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => handleDeleteAttraction(a.id)}
                          className="p-1.5 text-red-500 hover:text-red-700 hover:bg-red-50 rounded-lg"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 3. ROUTE CALCULATION CACHE */}
      {activeTab === 'cache' && (
        <div className="bg-white rounded-2xl border border-stone-200 shadow-xs p-6 space-y-4">
          <h3 className="font-serif font-bold text-base text-stone-900">
            Routing Cache & API Status
          </h3>
          <p className="text-xs text-stone-500">
            Monitor and flush cached road distance vectors and turn geometries.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2">
            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Cached Turn Routes
              </span>
              <div className="text-2xl font-bold text-stone-900 mt-1">
                {cacheStats.cachedRoutesCount}
              </div>
              <div className="text-[10px] text-emerald-700 font-medium mt-0.5">
                OSRM GeoJSON Polylines
              </div>
            </div>

            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Cached NxN Matrices
              </span>
              <div className="text-2xl font-bold text-stone-900 mt-1">
                {cacheStats.cachedMatricesCount}
              </div>
              <div className="text-[10px] text-stone-500 mt-0.5">
                Distance & Duration Tables
              </div>
            </div>

            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Routing Engine Provider
              </span>
              <div className="text-base font-bold text-brand-700 mt-1">
                Open Source Routing Machine (OSRM)
              </div>
              <div className="text-[10px] text-stone-500 mt-0.5">
                Live Road Network
              </div>
            </div>
          </div>

          <div className="pt-4 flex items-center justify-between border-t border-stone-100">
            <span className="text-xs text-stone-500">
              Flushing cache forces recalculation of real road distances on next query.
            </span>
            <button
              onClick={() => {
                clearRouteCache();
                alert('Routing cache cleared successfully!');
                onDataModified();
              }}
              className="px-4 py-2 bg-red-600 hover:bg-red-700 text-white text-xs font-bold rounded-xl transition"
            >
              Flush All Routing Cache
            </button>
          </div>
        </div>
      )}

      {/* 4. ANALYTICS */}
      {activeTab === 'analytics' && (
        <div className="bg-white rounded-2xl border border-stone-200 shadow-xs p-6 space-y-6">
          <h3 className="font-serif font-bold text-base text-stone-900">
            Platform GIS & User Analytics
          </h3>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Total Resorts
              </span>
              <div className="text-2xl font-bold text-stone-900 mt-1">
                {resorts.length}
              </div>
            </div>
            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Total Attractions
              </span>
              <div className="text-2xl font-bold text-stone-900 mt-1">
                {attractions.length}
              </div>
            </div>
            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Saved User Itineraries
              </span>
              <div className="text-2xl font-bold text-emerald-700 mt-1">
                {savedItineraries.length}
              </div>
            </div>
            <div className="p-4 bg-stone-50 rounded-xl border border-stone-200">
              <span className="text-[10px] uppercase font-bold text-stone-400">
                Active Categories
              </span>
              <div className="text-2xl font-bold text-stone-900 mt-1">
                {SEED_CATEGORIES.length}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
