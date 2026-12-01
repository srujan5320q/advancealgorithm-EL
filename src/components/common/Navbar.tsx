import React from 'react';
import {
  Compass,
  MapPin,
  ShieldCheck,
  Navigation,
  Calendar,
  Layers,
  Sparkles,
  Settings,
  FolderHeart,
  DollarSign,
  User,
  Map as MapIcon,
} from 'lucide-react';
import { Destination, Resort, UserProfile } from '../../types';
import { SEED_DESTINATIONS } from '../../data/seedData';

export type ActiveTab =
  | 'explore'
  | 'map'
  | 'matrix'
  | 'trip'
  | 'itinerary'
  | 'budget'
  | 'assistant'
  | 'saved'
  | 'admin';

interface NavbarProps {
  activeTab: ActiveTab;
  setActiveTab: (tab: ActiveTab) => void;
  selectedDestination: Destination;
  setSelectedDestination: (dest: Destination) => void;
  selectedResort: Resort | { id: string; name: string; lat: number; lng: number };
  onOpenResortSelector: () => void;
  tripAttractionsCount: number;
  user: UserProfile;
  onOpenAuthModal: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  setActiveTab,
  selectedDestination,
  setSelectedDestination,
  selectedResort,
  onOpenResortSelector,
  tripAttractionsCount,
  user,
  onOpenAuthModal,
}) => {
  return (
    <header className="sticky top-0 z-40 bg-white/95 backdrop-blur-md border-b border-stone-200 shadow-xs">
      {/* Top Banner / Identity */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo */}
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-700 via-brand-600 to-earth-500 flex items-center justify-center text-white shadow-md shadow-brand-900/10">
              <Compass className="w-6 h-6 animate-spin-slow" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-serif text-xl font-bold tracking-tight text-stone-900">
                  TOUR EXPLORE
                </span>
                <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-semibold bg-brand-100 text-brand-800 border border-brand-200">
                  GIS v2.4
                </span>
              </div>
              <p className="text-[11px] text-stone-500 hidden sm:block">
                Resort-Centred Tourist Exploration & Route Planning System
              </p>
            </div>
          </div>

          {/* Destination Selector & Active Resort Pill */}
          <div className="flex items-center gap-2 sm:gap-3">
            {/* Destination Dropdown */}
            <div className="relative">
              <select
                value={selectedDestination.id}
                onChange={(e) => {
                  const dest = SEED_DESTINATIONS.find(
                    (d) => d.id === e.target.value
                  );
                  if (dest) setSelectedDestination(dest);
                }}
                className="text-xs font-semibold bg-stone-100 text-stone-800 border border-stone-300 rounded-lg px-2.5 py-1.5 focus:outline-none focus:ring-2 focus:ring-brand-500 cursor-pointer"
              >
                {SEED_DESTINATIONS.map((d) => (
                  <option key={d.id} value={d.id}>
                    📍 {d.name}, {d.state}
                  </option>
                ))}
              </select>
            </div>

            {/* Selected Resort Quick Pill */}
            <button
              onClick={onOpenResortSelector}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-earth-100 hover:bg-earth-200/80 text-earth-900 border border-earth-300 rounded-lg text-xs font-medium transition cursor-pointer max-w-[200px] sm:max-w-[260px] truncate"
              title="Change resort or custom origin"
            >
              <MapPin className="w-3.5 h-3.5 text-earth-700 shrink-0" />
              <span className="truncate font-semibold">{selectedResort.name}</span>
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
            </button>

            {/* User Account Button */}
            <button
              onClick={onOpenAuthModal}
              className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs text-stone-700 hover:text-stone-900 bg-stone-100 hover:bg-stone-200 rounded-lg transition"
            >
              <User className="w-3.5 h-3.5" />
              <span className="hidden md:inline font-medium">
                {user.role === 'admin' ? 'Admin' : user.name.split(' ')[0]}
              </span>
            </button>
          </div>
        </div>

        {/* View Tabs Navigation Bar */}
        <nav className="flex items-center gap-1 overflow-x-auto py-2 border-t border-stone-100 text-xs font-medium no-scrollbar">
          <button
            onClick={() => setActiveTab('explore')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'explore'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <Navigation className="w-3.5 h-3.5" />
            Explore Attractions
          </button>

          <button
            onClick={() => setActiveTab('map')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'map'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <MapIcon className="w-3.5 h-3.5" />
            Interactive Map
          </button>

          <button
            onClick={() => setActiveTab('matrix')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'matrix'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Route Matrix
          </button>

          <button
            onClick={() => setActiveTab('trip')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'trip'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <Calendar className="w-3.5 h-3.5" />
            My Trip
            {tripAttractionsCount > 0 && (
              <span className="ml-1 px-1.5 py-0.2 bg-earth-500 text-white rounded-full text-[10px] font-bold">
                {tripAttractionsCount}
              </span>
            )}
          </button>

          <button
            onClick={() => setActiveTab('itinerary')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'itinerary'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <Compass className="w-3.5 h-3.5" />
            Itinerary Schedule
          </button>

          <button
            onClick={() => setActiveTab('budget')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'budget'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <DollarSign className="w-3.5 h-3.5" />
            Budget Calculator
          </button>

          <button
            onClick={() => setActiveTab('assistant')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'assistant'
                ? 'bg-gradient-to-r from-purple-600 to-brand-600 text-white font-semibold shadow-xs'
                : 'text-purple-700 hover:bg-purple-50'
            }`}
          >
            <Sparkles className="w-3.5 h-3.5 text-amber-300" />
            AI Travel Assistant
          </button>

          <button
            onClick={() => setActiveTab('saved')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ${
              activeTab === 'saved'
                ? 'bg-brand-600 text-white font-semibold shadow-xs'
                : 'text-stone-600 hover:text-stone-900 hover:bg-stone-100'
            }`}
          >
            <FolderHeart className="w-3.5 h-3.5" />
            Saved Trips
          </button>

          <button
            onClick={() => setActiveTab('admin')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap transition cursor-pointer ml-auto ${
              activeTab === 'admin'
                ? 'bg-stone-900 text-white font-semibold'
                : 'text-stone-500 hover:text-stone-800 hover:bg-stone-100'
            }`}
          >
            <Settings className="w-3.5 h-3.5" />
            Admin
          </button>
        </nav>
      </div>
    </header>
  );
};
