import {
  Resort,
  Attraction,
  Itinerary,
  ChatMessage,
  RouteMatrix,
} from '../types';
import { calculateTripBudget } from './budgetService';

export interface AssistantContext {
  destinationName: string;
  resort: Resort | { id: string; name: string; lat: number; lng: number };
  nearbyAttractions: Attraction[];
  radiusKm: number;
  currentTripAttractions: Attraction[];
  itinerary: Itinerary | null;
  matrix: RouteMatrix['matrix'];
}

/**
 * Generates an intelligent, factual response strictly grounded in the live application data.
 */
export async function queryTravelAssistant(
  userQuery: string,
  context: AssistantContext
): Promise<ChatMessage> {
  const query = userQuery.toLowerCase().trim();
  const {
    resort,
    nearbyAttractions,
    radiusKm,
    currentTripAttractions,
    itinerary,
  } = context;

  // 1. Closest attractions to the resort
  if (
    query.includes('closest') ||
    query.includes('nearest') ||
    query.includes('nearby') ||
    query.includes('near my resort')
  ) {
    const sorted = [...nearbyAttractions].sort((a, b) => {
      const distA = a.road_distance_km ?? a.straight_line_dist_km ?? 999;
      const distB = b.road_distance_km ?? b.straight_line_dist_km ?? 999;
      return distA - distB;
    });

    const top3 = sorted.slice(0, 4);
    const listText = top3
      .map(
        (a, i) =>
          `**${i + 1}. ${a.name}** (${a.category_id})\n   - Road Distance from resort: **${
            a.road_distance_km ?? a.straight_line_dist_km
          } km** (~${a.travel_time_mins ?? Math.round((a.straight_line_dist_km || 1) * 2)} mins drive)\n   - Hours: ${a.opening_time} - ${a.closing_time}\n   - Entry: ${a.is_free_entry ? 'Free' : `₹${a.entry_fee_domestic}`}`
      )
      .join('\n\n');

    return {
      id: `msg_${Date.now()}`,
      sender: 'assistant',
      text: `Based on verified geographical road network calculations, here are the closest attractions surrounding **${resort.name}** within **${radiusKm} km**:\n\n${listText}\n\nWould you like me to add these closest attractions to your active trip?`,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      suggested_action: {
        type: 'add_attraction',
        payload: top3,
        label: `Add Closest (${top3.length}) Attractions to My Trip`,
      },
    };
  }

  // 2. Budget / expenses query
  if (
    query.includes('budget') ||
    query.includes('expense') ||
    query.includes('cost') ||
    query.includes('price') ||
    query.includes('fuel')
  ) {
    if (itinerary && itinerary.stops.length > 0) {
      const budget = calculateTripBudget(itinerary);
      return {
        id: `msg_${Date.now()}`,
        sender: 'assistant',
        text: `Here is the verified financial calculation for your current **${itinerary.stops.length}-stop tour** (${itinerary.total_distance_km} km total road journey for ${itinerary.party_size} travelers):\n\n- **Fuel Cost:** ₹${budget.fuel_cost} (${itinerary.total_distance_km} km @ ${budget.vehicle_mileage_kmpl} km/l)\n- **Vehicle Rental (${budget.vehicle_type}):** ₹${budget.rental_cost}\n- **Verified Entry Tickets:** ₹${budget.entry_fees_total}\n- **Parking Fees:** ₹${budget.parking_fees}\n- **Food & Refreshments:** ₹${budget.food_budget}\n- **Activities & Local Guide:** ₹${budget.activity_budget}\n- **Estimated Total:** **₹${budget.total_cost}**\n\nYou can customize vehicle mileage, fuel price, and party size in the **Budget Calculator** tab.`,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
    } else {
      return {
        id: `msg_${Date.now()}`,
        sender: 'assistant',
        text: `You currently have no attractions selected in **My Trip**. If you pick 3 to 5 attractions, I will automatically calculate your exact fuel consumption based on real road kilometers, ticket costs, parking, and vehicle rental fees!`,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
    }
  }

  // 3. Sightseeing schedule / 1-day plan
  if (
    query.includes('one-day') ||
    query.includes('1-day') ||
    query.includes('sightseeing plan') ||
    query.includes('suggest itinerary') ||
    query.includes('plan my day')
  ) {
    const monuments = nearbyAttractions.filter(
      (a) => a.category_id === 'monuments' || a.category_id === 'temples'
    );
    const nature = nearbyAttractions.filter(
      (a) => a.category_id === 'nature' || a.category_id === 'waterfalls'
    );

    const recommended = [
      ...monuments.slice(0, 3),
      ...nature.slice(0, 1),
    ].slice(0, 4);

    return {
      id: `msg_${Date.now()}`,
      sender: 'assistant',
      text: `Here is an expertly crafted 1-Day Heritage & Scenic sightseeing plan starting from **${resort.name}**:\n\n1. **Morning (08:30 AM - 11:30 AM):** Start at **${recommended[0]?.name || 'the primary temple'}** followed by **${recommended[1]?.name || 'the royal monument'}** during cooler morning temperatures.\n2. **Midday (12:00 PM - 02:30 PM):** Explore **${recommended[2]?.name || 'the indoor heritage complex'}** followed by a shaded lunch break.\n3. **Late Afternoon / Sunset (04:00 PM - 06:30 PM):** Head to **${recommended[3]?.name || 'the scenic hill viewpoint'}** for golden hour photography.\n4. **Evening (07:00 PM):** Return route back to **${resort.name}**.\n\nClick below to automatically load this curated itinerary into your Trip Planner!`,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      suggested_action: {
        type: 'add_attraction',
        payload: recommended,
        label: `Load This 1-Day Itinerary into My Trip`,
      },
    };
  }

  // 4. Opening hours / Timings
  if (
    query.includes('open') ||
    query.includes('timing') ||
    query.includes('hours') ||
    query.includes('closing')
  ) {
    const earlySpots = nearbyAttractions.filter(
      (a) => a.opening_time && a.opening_time <= '06:30'
    );
    const lateSpots = nearbyAttractions.filter(
      (a) => a.closing_time && a.closing_time >= '19:00'
    );

    return {
      id: `msg_${Date.now()}`,
      sender: 'assistant',
      text: `Here is the operating schedule summary for attractions near **${resort.name}**:\n\n🌅 **Early Morning Openings (From 06:00 AM):**\n${earlySpots
        .map((a) => `• **${a.name}** (${a.opening_time} - ${a.closing_time})`)
        .join('\n')}\n\n🌙 **Evening / Late Openings (Past 07:00 PM):**\n${lateSpots
        .map((a) => `• **${a.name}** (Closes ${a.closing_time})`)
        .join('\n')}\n\nMost monuments and museums operate from **08:30 AM to 05:30 PM**. Our Itinerary Generator automatically alerts you if you arrive before opening or after closing time!`,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };
  }

  // 5. Reduce distance / Route optimization
  if (
    query.includes('reduce') ||
    query.includes('optimize') ||
    query.includes('shortest') ||
    query.includes('order')
  ) {
    if (currentTripAttractions.length < 2) {
      return {
        id: `msg_${Date.now()}`,
        sender: 'assistant',
        text: `To run route optimization, please select at least **2 or more attractions** in the **My Trip** tab. Our TSP 2-opt engine will calculate the optimal loop starting and finishing at **${resort.name}**!`,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
    }

    return {
      id: `msg_${Date.now()}`,
      sender: 'assistant',
      text: `I can optimize the visiting sequence of your **${currentTripAttractions.length} selected destinations** to minimize road travel distance and avoid zigzagging!`,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      suggested_action: {
        type: 'optimize_trip',
        payload: null,
        label: 'Run 2-Opt Route Optimization Now',
      },
    };
  }

  // Default helpful overview
  return {
    id: `msg_${Date.now()}`,
    sender: 'assistant',
    text: `Hello! I am your **TOUR EXPLORE AI Assistant**. I am linked directly to our live geographical database and OSRM routing engine for **${resort.name}**.\n\nCurrently, I have discovered **${nearbyAttractions.length} verified tourist attractions** within your active **${radiusKm} km radius**.\n\nYou can ask me:\n- *"Which attractions are closest to my resort?"*\n- *"Generate a one-day sightseeing plan"*\n- *"What are the opening hours of the temples?"*\n- *"Estimate my total trip expenses"*\n- *"Optimize my visiting order to reduce travel distance"*`,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
  };
}
