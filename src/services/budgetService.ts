import { BudgetBreakdown, Itinerary, TravelMode } from '../types';

export interface BudgetConfig {
  vehicleType: string;
  fuelPricePerLiter: number;
  vehicleMileageKmpl: number;
  rentalCostPerDay: number;
  foodPerPerson: number;
  parkingPerStop: number;
  activityPerPerson: number;
  miscPerDay: number;
  isForeignTourist: boolean;
}

export const DEFAULT_BUDGET_CONFIGS: Record<TravelMode, BudgetConfig> = {
  driving: {
    vehicleType: 'Private Car / Sedan',
    fuelPricePerLiter: 104, // ₹ per liter
    vehicleMileageKmpl: 15,
    rentalCostPerDay: 2200,
    foodPerPerson: 650,
    parkingPerStop: 50,
    activityPerPerson: 200,
    miscPerDay: 300,
    isForeignTourist: false,
  },
  auto: {
    vehicleType: 'Autorickshaw (Tuk-Tuk)',
    fuelPricePerLiter: 104,
    vehicleMileageKmpl: 24,
    rentalCostPerDay: 1200, // day hire
    foodPerPerson: 500,
    parkingPerStop: 20,
    activityPerPerson: 150,
    miscPerDay: 200,
    isForeignTourist: false,
  },
  cycling: {
    vehicleType: 'Rental Bicycle / E-Bike',
    fuelPricePerLiter: 0,
    vehicleMileageKmpl: 1,
    rentalCostPerDay: 250,
    foodPerPerson: 450,
    parkingPerStop: 10,
    activityPerPerson: 100,
    miscPerDay: 150,
    isForeignTourist: false,
  },
  walking: {
    vehicleType: 'Walking Exploration',
    fuelPricePerLiter: 0,
    vehicleMileageKmpl: 1,
    rentalCostPerDay: 0,
    foodPerPerson: 400,
    parkingPerStop: 0,
    activityPerPerson: 100,
    miscPerDay: 150,
    isForeignTourist: false,
  },
  van: {
    vehicleType: 'Tempo Traveller / Minivan (Group)',
    fuelPricePerLiter: 94, // Diesel
    vehicleMileageKmpl: 9,
    rentalCostPerDay: 4800,
    foodPerPerson: 750,
    parkingPerStop: 100,
    activityPerPerson: 300,
    miscPerDay: 600,
    isForeignTourist: false,
  },
};

/**
 * Calculates a comprehensive travel budget for an itinerary.
 */
export function calculateTripBudget(
  itinerary: Itinerary,
  customConfig?: Partial<BudgetConfig>
): BudgetBreakdown {
  const baseConfig =
    DEFAULT_BUDGET_CONFIGS[itinerary.travel_mode] ||
    DEFAULT_BUDGET_CONFIGS.driving;
  const config: BudgetConfig = { ...baseConfig, ...customConfig };

  const partySize = Math.max(1, itinerary.party_size || 2);
  const totalKm = itinerary.total_distance_km || 0;
  const numStops = itinerary.stops.length;

  // 1. Fuel cost
  let fuelCost = 0;
  if (config.fuelPricePerLiter > 0 && config.vehicleMileageKmpl > 0) {
    const litersNeeded = totalKm / config.vehicleMileageKmpl;
    fuelCost = Math.round(litersNeeded * config.fuelPricePerLiter);
  }

  // 2. Vehicle rental
  const rentalCost = config.rentalCostPerDay;

  // 3. Entry Fees for all stops
  let entryFeesTotal = 0;
  itinerary.stops.forEach((stop) => {
    if (!stop.attraction.is_free_entry) {
      const ticketRate = config.isForeignTourist
        ? stop.attraction.entry_fee_foreign || stop.attraction.entry_fee_domestic
        : stop.attraction.entry_fee_domestic;
      entryFeesTotal += ticketRate * partySize;
    }
  });

  // 4. Parking fees
  const parkingFees = numStops * config.parkingPerStop;

  // 5. Food & refreshments
  const foodBudget = partySize * config.foodPerPerson;

  // 6. Activities & local guide
  const activityBudget = partySize * config.activityPerPerson;

  // 7. Contingency / Misc
  const miscBudget = config.miscPerDay;

  const totalCost =
    fuelCost +
    rentalCost +
    entryFeesTotal +
    parkingFees +
    foodBudget +
    activityBudget +
    miscBudget;

  return {
    vehicle_type: config.vehicleType,
    fuel_price_per_liter: config.fuelPricePerLiter,
    vehicle_mileage_kmpl: config.vehicleMileageKmpl,
    fuel_cost: fuelCost,
    rental_cost: rentalCost,
    entry_fees_total: entryFeesTotal,
    parking_fees: parkingFees,
    food_budget: foodBudget,
    activity_budget: activityBudget,
    misc_budget: miscBudget,
    total_cost: totalCost,
    is_foreign_tourist: config.isForeignTourist,
  };
}
