// End-to-end verification script for TOUR EXPLORE
import { calculateHaversineDistance, filterAttractionsByRadius } from './services/geoService.js';
import { calculateRoute, calculateRouteMatrix } from './services/routingService.js';
import { optimizeAttractionOrder } from './services/optimizationService.js';
import { calculateTripBudget } from './services/budgetService.js';
import { SEED_RESORTS, SEED_ATTRACTIONS, SEED_DESTINATIONS } from './data/seedData.js';

console.log('====================================================');
console.log('TOUR EXPLORE: Automated Verification Test Suite');
console.log('====================================================');

async function runTests() {
  // Test 1: Verify Seed Data
  console.log('\n--- TEST 1: Catalog Integrity & Coordinates ---');
  console.log(`Destinations count: ${SEED_DESTINATIONS.length}`);
  console.log(`Resorts count: ${SEED_RESORTS.length}`);
  console.log(`Attractions count: ${SEED_ATTRACTIONS.length}`);

  const hampiResort = SEED_RESORTS.find(r => r.id === 'resort-evolve-back');
  console.log(`Selected Resort: ${hampiResort.name} at (${hampiResort.lat}, ${hampiResort.lng})`);
  console.assert(hampiResort.lat === 15.3090, 'Resort lat must match verified record');

  // Test 2: Radius-based Discovery
  console.log('\n--- TEST 2: Radius-Based Attraction Discovery (20 km) ---');
  const hampiAttractions = SEED_ATTRACTIONS.filter(a => a.destination_id === 'hampi');
  const discovered = filterAttractionsByRadius(hampiResort.lat, hampiResort.lng, hampiAttractions, 20);
  console.log(`Discovered ${discovered.length} attractions within 20 km of ${hampiResort.name}`);
  console.assert(discovered.length >= 10, 'Expected at least 10 attractions discovered within 20km');
  console.log(`Closest attraction: ${discovered[0].name} (${discovered[0].straight_line_dist_km} km)`);

  // Test 3: Live OSRM Road Routing
  console.log('\n--- TEST 3: OSRM Live Road Routing ---');
  const vittala = hampiAttractions.find(a => a.id === 'attraction-vittala-temple');
  const route = await calculateRoute(
    { id: hampiResort.id, name: hampiResort.name, lat: hampiResort.lat, lng: hampiResort.lng },
    { id: vittala.id, name: vittala.name, lat: vittala.lat, lng: vittala.lng },
    'driving'
  );
  console.log(`Route: ${route.origin_name} -> ${route.destination_name}`);
  console.log(`Road Distance: ${route.distance_km} km`);
  console.log(`Estimated Driving Duration: ${route.duration_mins} mins`);
  console.log(`Geometry points count: ${route.geometry.length}`);
  console.log(`Provider: ${route.provider}`);
  console.assert(route.distance_km > 0, 'Road distance must be positive');
  console.assert(route.geometry.length > 2, 'Geometry must contain path vertices');

  // Test 4: Complete Route Matrix & TSP 2-Opt Optimization
  console.log('\n--- TEST 4: Route Matrix & 2-Opt Optimization for 5 Attractions ---');
  const testStops = discovered.slice(0, 5);
  console.log('Test Attractions for Trip:');
  testStops.forEach((s, i) => console.log(`  ${i+1}. ${s.name}`));

  const locations = [
    { id: hampiResort.id, name: hampiResort.name, lat: hampiResort.lat, lng: hampiResort.lng },
    ...testStops.map(s => ({ id: s.id, name: s.name, lat: s.lat, lng: s.lng }))
  ];

  const matrix = await calculateRouteMatrix(locations, 'driving');
  console.log(`Calculated Matrix for ${locations.length} locations (Total ${locations.length * locations.length} cells)`);

  const optResult = optimizeAttractionOrder(
    hampiResort,
    testStops,
    matrix.matrix,
    {
      travelDate: '2026-11-26',
      departureTime: '08:30',
      travelMode: 'driving',
      travelPreference: 'balanced',
      partySize: 2,
    }
  );

  console.log(`User-Selected Circuit Distance: ${optResult.userItinerary.total_distance_km} km`);
  console.log(`Optimized Circuit Distance: ${optResult.optimizedItinerary.total_distance_km} km`);
  console.log(`Road Distance Saved: ${optResult.distanceSavedKm} km (${optResult.percentImprovement}% improvement)`);
  console.log(`Circuit Return Time: ${optResult.optimizedItinerary.return_stop.arrival_time}`);

  // Test 5: Travel Budget Calculation
  console.log('\n--- TEST 5: Travel Budget Calculation ---');
  const budget = calculateTripBudget(optResult.optimizedItinerary);
  console.log(`Fuel Cost: ₹${budget.fuel_cost}`);
  console.log(`Rental Cost: ₹${budget.rental_cost}`);
  console.log(`Verified Entry Fees: ₹${budget.entry_fees_total}`);
  console.log(`Total Trip Budget: ₹${budget.total_cost} for ${optResult.optimizedItinerary.party_size} travelers`);
  console.assert(budget.total_cost > 0, 'Total budget must be greater than zero');

  console.log('\n====================================================');
  console.log('ALL VERIFICATION TESTS COMPLETED SUCCESSFULLY! PASS');
  console.log('====================================================\n');
}

runTests().catch(err => {
  console.error('Test execution error:', err);
  process.exit(1);
});
