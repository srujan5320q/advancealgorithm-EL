-- ==============================================================================
-- TOUR EXPLORE DATABASE SCHEMA
-- Smart Resort-Based Tourist Exploration, Geographical Discovery & Routing
-- Compatible with Supabase PostgreSQL and PostGIS
-- ==============================================================================

-- 1. Enable PostGIS for spatial queries if available
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "postgis";

-- 2. Destinations Table (e.g. Hampi, Goa, Jaipur, Munnar)
CREATE TABLE IF NOT EXISTS destinations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    state TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    center_lat NUMERIC(10, 7) NOT NULL,
    center_lng NUMERIC(10, 7) NOT NULL,
    description TEXT,
    image_url TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Attraction Categories Table
CREATE TABLE IF NOT EXISTS attraction_categories (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    icon TEXT NOT NULL,
    color TEXT NOT NULL DEFAULT '#059669',
    description TEXT
);

-- Insert 12 Standard Attraction Categories
INSERT INTO attraction_categories (id, name, icon, color, description) VALUES
('monuments', 'Historical Monuments', 'Landmark', '#b45309', 'Ancient architecture, palaces, forts, and heritage ruins'),
('temples', 'Temples & Religious Places', 'Church', '#d97706', 'Sacred shrines, ancient stone temples, and spiritual sites'),
('nature', 'Nature & Scenic Locations', 'Trees', '#15803d', 'Scenic viewpoints, boulder hills, valleys, and forests'),
('waterfalls', 'Waterfalls & Lakes', 'Waves', '#0284c7', 'Freshwater reservoirs, cascading falls, and riverbanks'),
('adventure', 'Adventure Destinations', 'Compass', '#dc2626', 'Trekking, boulder climbing, coracle boat rides, and safaris'),
('beaches', 'Beaches', 'Palmtree', '#0ea5e9', 'Coastal shores, sandy stretches, and marine viewports'),
('museums', 'Museums & Cultural Locations', 'Building2', '#7c3aed', 'Archaeological museums, galleries, and craft centers'),
('parks', 'Parks & Gardens', 'Flower2', '#16a34a', 'Botanical gardens, leisure parks, and royal enclosures'),
('shopping', 'Shopping Destinations', 'ShoppingBag', '#db2777', 'Bazaars, local handicraft markets, and heritage souvenirs'),
('restaurants', 'Restaurants & Food Locations', 'Utensils', '#ea580c', 'Local culinary gems, heritage cafes, and rooftop dining'),
('entertainment', 'Entertainment Destinations', 'Sparkles', '#9333ea', 'Sound & light shows, cultural theaters, and leisure venues'),
('other', 'Other Tourist Attractions', 'MapPin', '#4b5563', 'Unique local spots, bridges, and discovery points')
ON CONFLICT (id) DO NOTHING;

-- 4. Resorts Table
CREATE TABLE IF NOT EXISTS resorts (
    id TEXT PRIMARY KEY,
    destination_id TEXT REFERENCES destinations(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    address TEXT NOT NULL,
    locality TEXT,
    city TEXT NOT NULL,
    district TEXT,
    state TEXT NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    postal_code TEXT,
    lat NUMERIC(10, 7) NOT NULL,
    lng NUMERIC(10, 7) NOT NULL,
    description TEXT NOT NULL,
    images TEXT[] DEFAULT ARRAY[]::TEXT[],
    contact_phone TEXT,
    contact_email TEXT,
    website TEXT,
    facilities TEXT[] DEFAULT ARRAY[]::TEXT[],
    accommodation_types TEXT[] DEFAULT ARRAY[]::TEXT[],
    price_range TEXT,
    rating NUMERIC(3, 2) DEFAULT 4.5,
    source TEXT DEFAULT 'Verified Official Location',
    verified_at TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 5. Attractions Table
CREATE TABLE IF NOT EXISTS attractions (
    id TEXT PRIMARY KEY,
    destination_id TEXT REFERENCES destinations(id) ON DELETE CASCADE,
    category_id TEXT REFERENCES attraction_categories(id) ON DELETE RESTRICT,
    name TEXT NOT NULL,
    address TEXT NOT NULL,
    locality TEXT,
    city TEXT NOT NULL,
    district TEXT,
    state TEXT NOT NULL,
    lat NUMERIC(10, 7) NOT NULL,
    lng NUMERIC(10, 7) NOT NULL,
    description TEXT NOT NULL,
    historical_significance TEXT,
    highlights TEXT[] DEFAULT ARRAY[]::TEXT[],
    images TEXT[] DEFAULT ARRAY[]::TEXT[],
    opening_time TIME,
    closing_time TIME,
    days_open TEXT[] DEFAULT ARRAY['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
    entry_fee_domestic NUMERIC(8, 2) DEFAULT 0.00,
    entry_fee_foreign NUMERIC(8, 2) DEFAULT 0.00,
    is_free_entry BOOLEAN DEFAULT FALSE,
    recommended_duration_mins INT DEFAULT 60,
    rating NUMERIC(3, 2) DEFAULT 4.5,
    review_count INT DEFAULT 0,
    facilities TEXT[] DEFAULT ARRAY[]::TEXT[],
    accessibility TEXT[] DEFAULT ARRAY[]::TEXT[],
    contact_phone TEXT,
    source TEXT DEFAULT 'Archaeological Survey of India & Verified GPS',
    last_verified TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 6. Resort-Attraction Direct Distances (Precomputed / Cached Road Distances)
CREATE TABLE IF NOT EXISTS resort_attractions (
    resort_id TEXT REFERENCES resorts(id) ON DELETE CASCADE,
    attraction_id TEXT REFERENCES attractions(id) ON DELETE CASCADE,
    road_distance_km NUMERIC(8, 2) NOT NULL,
    travel_time_mins INT NOT NULL,
    travel_mode TEXT DEFAULT 'driving',
    cached_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (resort_id, attraction_id)
);

-- 7. Routes Table (Turn-by-turn road geometries and metadata)
CREATE TABLE IF NOT EXISTS routes (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    origin_id TEXT NOT NULL,
    origin_type TEXT NOT NULL,
    destination_id TEXT NOT NULL,
    destination_type TEXT NOT NULL,
    distance_km NUMERIC(8, 2) NOT NULL,
    travel_time_mins INT NOT NULL,
    travel_mode TEXT NOT NULL DEFAULT 'driving',
    geometry_geojson JSONB,
    route_instructions JSONB,
    provider TEXT NOT NULL DEFAULT 'osrm',
    status TEXT NOT NULL DEFAULT 'active',
    last_updated TIMESTAMPTZ DEFAULT NOW()
);

-- 8. Route Matrix Table (NxN O-D matrix cache)
CREATE TABLE IF NOT EXISTS route_matrix (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    origin_id TEXT NOT NULL,
    destination_id TEXT NOT NULL,
    distance_km NUMERIC(8, 2) NOT NULL,
    duration_mins INT NOT NULL,
    travel_mode TEXT NOT NULL DEFAULT 'driving',
    provider TEXT NOT NULL DEFAULT 'osrm',
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (origin_id, destination_id, travel_mode)
);

-- 9. Itineraries Table
CREATE TABLE IF NOT EXISTS itineraries (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID,
    title TEXT NOT NULL,
    resort_id TEXT REFERENCES resorts(id) ON DELETE SET NULL,
    start_location_name TEXT NOT NULL,
    start_lat NUMERIC(10, 7) NOT NULL,
    start_lng NUMERIC(10, 7) NOT NULL,
    travel_date DATE NOT NULL DEFAULT CURRENT_DATE,
    departure_time TIME NOT NULL DEFAULT '08:30:00',
    travel_mode TEXT NOT NULL DEFAULT 'driving',
    travel_preference TEXT NOT NULL DEFAULT 'balanced',
    party_size INT NOT NULL DEFAULT 2,
    total_distance_km NUMERIC(8, 2) NOT NULL DEFAULT 0.0,
    total_travel_time_mins INT NOT NULL DEFAULT 0,
    total_sightseeing_time_mins INT NOT NULL DEFAULT 0,
    estimated_budget NUMERIC(10, 2) NOT NULL DEFAULT 0.0,
    is_optimized BOOLEAN DEFAULT FALSE,
    return_to_resort BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 10. Itinerary Stops Table
CREATE TABLE IF NOT EXISTS itinerary_stops (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    itinerary_id UUID REFERENCES itineraries(id) ON DELETE CASCADE,
    attraction_id TEXT REFERENCES attractions(id) ON DELETE CASCADE,
    stop_order INT NOT NULL,
    arrival_time TIME NOT NULL,
    visiting_duration_mins INT NOT NULL,
    departure_time TIME NOT NULL,
    distance_from_prev_km NUMERIC(8, 2) NOT NULL DEFAULT 0.0,
    travel_time_from_prev_mins INT NOT NULL DEFAULT 0,
    notes TEXT,
    UNIQUE (itinerary_id, stop_order)
);

-- 11. Saved Locations / Bookmarks
CREATE TABLE IF NOT EXISTS saved_locations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL,
    item_type TEXT NOT NULL,
    item_id TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (user_id, item_type, item_id)
);

-- 12. Reviews Table
CREATE TABLE IF NOT EXISTS reviews (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    attraction_id TEXT REFERENCES attractions(id) ON DELETE CASCADE,
    user_id UUID,
    user_name TEXT NOT NULL,
    rating INT CHECK (rating >= 1 AND rating <= 5),
    comment TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Spatial indices
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'postgis') THEN
        CREATE INDEX IF NOT EXISTS idx_resorts_geom ON resorts USING GIST (ST_SetSRID(ST_MakePoint(lng, lat), 4326));
        CREATE INDEX IF NOT EXISTS idx_attractions_geom ON attractions USING GIST (ST_SetSRID(ST_MakePoint(lng, lat), 4326));
    ELSE
        CREATE INDEX IF NOT EXISTS idx_resorts_lat_lng ON resorts (lat, lng);
        CREATE INDEX IF NOT EXISTS idx_attractions_lat_lng ON attractions (lat, lng);
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_attractions_category ON attractions (category_id);
CREATE INDEX IF NOT EXISTS idx_attractions_dest ON attractions (destination_id);
CREATE INDEX IF NOT EXISTS idx_resorts_dest ON resorts (destination_id);
CREATE INDEX IF NOT EXISTS idx_routes_lookup ON routes (origin_id, destination_id, travel_mode);
CREATE INDEX IF NOT EXISTS idx_matrix_lookup ON route_matrix (origin_id, destination_id);

-- Stored procedure: Radius search
CREATE OR REPLACE FUNCTION get_attractions_within_radius(
    origin_lat NUMERIC,
    origin_lng NUMERIC,
    radius_km NUMERIC
)
RETURNS TABLE (
    id TEXT,
    name TEXT,
    category_id TEXT,
    lat NUMERIC,
    lng NUMERIC,
    straight_line_dist_km NUMERIC,
    description TEXT,
    opening_time TIME,
    closing_time TIME,
    entry_fee_domestic NUMERIC
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        a.id,
        a.name,
        a.category_id,
        a.lat,
        a.lng,
        ROUND((
            6371 * acos(
                cos(radians(origin_lat)) * cos(radians(a.lat)) *
                cos(radians(a.lng) - radians(origin_lng)) +
                sin(radians(origin_lat)) * sin(radians(a.lat))
            )
        )::NUMERIC, 2) AS straight_line_dist_km,
        a.description,
        a.opening_time,
        a.closing_time,
        a.entry_fee_domestic
    FROM attractions a
    WHERE (
        6371 * acos(
            cos(radians(origin_lat)) * cos(radians(a.lat)) *
            cos(radians(a.lng) - radians(origin_lng)) +
            sin(radians(origin_lat)) * sin(radians(a.lat))
        )
    ) <= radius_km
    ORDER BY straight_line_dist_km ASC;
END;
$$ LANGUAGE plpgsql;
