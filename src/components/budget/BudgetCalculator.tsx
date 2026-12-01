import React, { useState, useEffect } from 'react';
import {
  DollarSign,
  Fuel,
  Car,
  Ticket,
  Utensils,
  Compass,
  CheckCircle,
  HelpCircle,
  ShieldCheck,
  RotateCcw,
} from 'lucide-react';
import { Itinerary, BudgetBreakdown } from '../../types';
import {
  calculateTripBudget,
  BudgetConfig,
  DEFAULT_BUDGET_CONFIGS,
} from '../../services/budgetService';

interface BudgetCalculatorProps {
  itinerary: Itinerary | null;
}

export const BudgetCalculator: React.FC<BudgetCalculatorProps> = ({
  itinerary,
}) => {
  // If no itinerary active, create a fallback mock itinerary for calculator testing
  const fallbackItinerary: Itinerary = {
    id: 'mock_itin',
    title: 'Tour Exploration',
    resort_id: 'sample',
    resort_name: 'Base Resort',
    start_lat: 15.309,
    start_lng: 76.471,
    travel_date: new Date().toISOString().split('T')[0],
    departure_time: '08:30',
    travel_mode: 'driving',
    travel_preference: 'balanced',
    travelPreference: 'balanced',
    party_size: 2,
    stops: [],
    return_stop: {
      arrival_time: '18:00',
      distance_km: 8.5,
      duration_mins: 20,
    },
    total_distance_km: 42.5,
    total_travel_time_mins: 85,
    total_sightseeing_time_mins: 280,
    estimated_budget: 0,
    is_optimized: true,
  };

  const activeItin = itinerary || fallbackItinerary;

  const [config, setConfig] = useState<BudgetConfig>({
    ...DEFAULT_BUDGET_CONFIGS[activeItin.travel_mode],
    isForeignTourist: false,
  });

  const [budget, setBudget] = useState<BudgetBreakdown>(() =>
    calculateTripBudget(activeItin, config)
  );

  useEffect(() => {
    setBudget(calculateTripBudget(activeItin, config));
  }, [activeItin, config]);

  const handleResetDefaults = () => {
    const def = DEFAULT_BUDGET_CONFIGS[activeItin.travel_mode];
    setConfig({ ...def, isForeignTourist: false });
  };

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="bg-white p-6 rounded-2xl border border-stone-200 shadow-xs flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-emerald-100 text-emerald-800">
              <DollarSign className="w-5 h-5 text-emerald-800" />
            </span>
            <h2 className="text-xl font-bold font-serif text-stone-900">
              Travel Budget & Expense Calculator
            </h2>
          </div>
          <p className="text-xs text-stone-500 mt-1">
            Real road kilometers, fuel efficiency, verified admission tickets, and incidental sightseeing estimates.
          </p>
        </div>

        <button
          onClick={handleResetDefaults}
          className="px-3 py-1.5 bg-stone-100 hover:bg-stone-200 text-stone-700 text-xs font-semibold rounded-xl transition flex items-center gap-1.5 self-start md:self-auto cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset Defaults
        </button>
      </div>

      {/* Grand Total Hero Banner */}
      <div className="bg-gradient-to-br from-stone-900 via-stone-800 to-brand-950 p-6 rounded-2xl text-white shadow-lg flex flex-col sm:flex-row sm:items-center justify-between gap-6">
        <div>
          <span className="text-[10px] font-bold text-amber-300 uppercase tracking-widest">
            TOTAL ESTIMATED TRIP BUDGET
          </span>
          <div className="text-3xl sm:text-4xl font-serif font-bold text-white mt-1">
            ₹{budget.total_cost.toLocaleString()}
          </div>
          <p className="text-xs text-stone-300 mt-1">
            Calculated for <strong>{activeItin.party_size} travelers</strong> covering <strong>{activeItin.total_distance_km} km</strong> road circuit.
          </p>
        </div>

        <div className="flex items-center gap-4 border-t sm:border-t-0 sm:border-l border-stone-700/80 pt-4 sm:pt-0 sm:pl-6 text-xs">
          <div>
            <div className="text-stone-400">Verified Charges</div>
            <div className="font-bold text-emerald-400 text-base mt-0.5">
              ₹{budget.entry_fees_total.toLocaleString()}
            </div>
            <div className="text-[10px] text-stone-400">ASI Monuments & Parks</div>
          </div>
          <div>
            <div className="text-stone-400">Estimated Expenses</div>
            <div className="font-bold text-amber-400 text-base mt-0.5">
              ₹{(budget.total_cost - budget.entry_fees_total).toLocaleString()}
            </div>
            <div className="text-[10px] text-stone-400">Fuel, Food, Rental</div>
          </div>
        </div>
      </div>

      {/* Interactive Controls & Breakdown Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: Customizable Expense Inputs */}
        <div className="bg-white p-5 rounded-2xl border border-stone-200 shadow-xs space-y-4">
          <h3 className="font-serif font-bold text-stone-900 text-sm pb-2 border-b border-stone-100 flex items-center justify-between">
            <span>Customize Budget Variables</span>
            <span className="text-xs font-sans text-stone-400">Real-time sync</span>
          </h3>

          {/* Tourist Category (Domestic vs Foreign) */}
          <div className="p-3 bg-stone-50 rounded-xl border border-stone-200 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold text-stone-800">
                Visitor Nationality
              </div>
              <div className="text-[11px] text-stone-500">
                Applies ASI domestic vs foreign tourist admission rates
              </div>
            </div>
            <div className="flex items-center gap-1 bg-white p-1 rounded-lg border border-stone-300 text-xs">
              <button
                onClick={() => setConfig({ ...config, isForeignTourist: false })}
                className={`px-2.5 py-1 rounded font-medium transition ${
                  !config.isForeignTourist
                    ? 'bg-brand-600 text-white font-bold'
                    : 'text-stone-600 hover:bg-stone-100'
                }`}
              >
                Domestic
              </button>
              <button
                onClick={() => setConfig({ ...config, isForeignTourist: true })}
                className={`px-2.5 py-1 rounded font-medium transition ${
                  config.isForeignTourist
                    ? 'bg-brand-600 text-white font-bold'
                    : 'text-stone-600 hover:bg-stone-100'
                }`}
              >
                Foreign
              </button>
            </div>
          </div>

          {/* Vehicle Fuel Price & Mileage */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
                <Fuel className="w-3.5 h-3.5 text-stone-400" /> Fuel Price (₹/L)
              </label>
              <input
                type="number"
                value={config.fuelPricePerLiter}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    fuelPricePerLiter: parseFloat(e.target.value) || 0,
                  })
                }
                className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
                <Car className="w-3.5 h-3.5 text-stone-400" /> Mileage (km/L)
              </label>
              <input
                type="number"
                value={config.vehicleMileageKmpl}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    vehicleMileageKmpl: parseFloat(e.target.value) || 1,
                  })
                }
                className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
              />
            </div>
          </div>

          {/* Vehicle Rental Per Day */}
          <div>
            <label className="block text-xs font-semibold text-stone-700 mb-1">
              Vehicle Rental / Hire Cost (₹ / Day)
            </label>
            <input
              type="number"
              value={config.rentalCostPerDay}
              onChange={(e) =>
                setConfig({
                  ...config,
                  rentalCostPerDay: parseFloat(e.target.value) || 0,
                })
              }
              className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
            />
          </div>

          {/* Food Budget Per Person */}
          <div>
            <label className="block text-xs font-semibold text-stone-700 mb-1 flex items-center gap-1">
              <Utensils className="w-3.5 h-3.5 text-stone-400" /> Food & Dining Allowance (₹ / Person)
            </label>
            <input
              type="number"
              value={config.foodPerPerson}
              onChange={(e) =>
                setConfig({
                  ...config,
                  foodPerPerson: parseFloat(e.target.value) || 0,
                })
              }
              className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
            />
          </div>

          {/* Guide & Activities */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold text-stone-700 mb-1">
                Guide/Activity (₹ / Person)
              </label>
              <input
                type="number"
                value={config.activityPerPerson}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    activityPerPerson: parseFloat(e.target.value) || 0,
                  })
                }
                className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-stone-700 mb-1">
                Parking (₹ / Stop)
              </label>
              <input
                type="number"
                value={config.parkingPerStop}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    parkingPerStop: parseFloat(e.target.value) || 0,
                  })
                }
                className="w-full px-3 py-1.5 text-xs border border-stone-300 rounded-xl"
              />
            </div>
          </div>
        </div>

        {/* Right: Itemized Expense Ledger */}
        <div className="bg-white p-5 rounded-2xl border border-stone-200 shadow-xs flex flex-col justify-between space-y-4">
          <div>
            <h3 className="font-serif font-bold text-stone-900 text-sm pb-2 border-b border-stone-100 flex items-center justify-between">
              <span>Itemized Cost Breakdown</span>
              <span className="text-xs font-sans text-stone-500">
                INR (₹)
              </span>
            </h3>

            <div className="space-y-3 mt-3 text-xs">
              {/* 1. Fuel */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <Fuel className="w-4 h-4 text-stone-400" />
                  <div>
                    <div className="font-semibold text-stone-800">Fuel Expense</div>
                    <div className="text-[10px] text-stone-500">
                      {(activeItin.total_distance_km / budget.vehicle_mileage_kmpl).toFixed(1)} L @ ₹{budget.fuel_price_per_liter}/L
                    </div>
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.fuel_cost.toLocaleString()}
                </div>
              </div>

              {/* 2. Vehicle Rental */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <Car className="w-4 h-4 text-stone-400" />
                  <div>
                    <div className="font-semibold text-stone-800">Vehicle Rental</div>
                    <div className="text-[10px] text-stone-500">
                      {budget.vehicle_type} (1 day hire)
                    </div>
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.rental_cost.toLocaleString()}
                </div>
              </div>

              {/* 3. Verified Attraction Entry Fees */}
              <div className="flex items-center justify-between p-2.5 rounded-lg bg-emerald-50 border border-emerald-200">
                <div className="flex items-center gap-2">
                  <Ticket className="w-4 h-4 text-emerald-700" />
                  <div>
                    <div className="font-bold text-emerald-900 flex items-center gap-1">
                      Attraction Admission Tickets
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
                    </div>
                    <div className="text-[10px] text-emerald-700">
                      Verified government rates for {activeItin.party_size} visitors
                    </div>
                  </div>
                </div>
                <div className="font-bold text-emerald-900">
                  ₹{budget.entry_fees_total.toLocaleString()}
                </div>
              </div>

              {/* 4. Parking */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <Car className="w-4 h-4 text-stone-400" />
                  <div className="font-semibold text-stone-800">
                    Parking Charges ({activeItin.stops.length} stops)
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.parking_fees.toLocaleString()}
                </div>
              </div>

              {/* 5. Food */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <Utensils className="w-4 h-4 text-stone-400" />
                  <div>
                    <div className="font-semibold text-stone-800">Food & Dining</div>
                    <div className="text-[10px] text-stone-500">
                      ₹{config.foodPerPerson} x {activeItin.party_size} travelers
                    </div>
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.food_budget.toLocaleString()}
                </div>
              </div>

              {/* 6. Guide / Activities */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <Compass className="w-4 h-4 text-stone-400" />
                  <div className="font-semibold text-stone-800">
                    Local Guide & Experiences
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.activity_budget.toLocaleString()}
                </div>
              </div>

              {/* 7. Contingency */}
              <div className="flex items-center justify-between p-2 rounded-lg bg-stone-50">
                <div className="flex items-center gap-2">
                  <HelpCircle className="w-4 h-4 text-stone-400" />
                  <div className="font-semibold text-stone-800">
                    Contingency / Miscellaneous
                  </div>
                </div>
                <div className="font-bold text-stone-900">
                  ₹{budget.misc_budget.toLocaleString()}
                </div>
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-stone-200 flex items-center justify-between text-xs text-stone-500 font-medium">
            <span>Per-person estimated cost:</span>
            <span className="font-bold text-stone-900 text-sm">
              ₹{Math.round(budget.total_cost / activeItin.party_size).toLocaleString()} / person
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
