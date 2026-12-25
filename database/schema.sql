PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'farmer' CHECK (role IN ('farmer', 'admin')),
    preferred_lang TEXT NOT NULL DEFAULT 'en' CHECK (preferred_lang IN ('en', 'ta', 'hi')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS farmer_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    phone TEXT DEFAULT '',
    district TEXT DEFAULT '',
    state TEXT DEFAULT 'Tamil Nadu',
    farm_size_acres REAL DEFAULT 0.0,
    primary_crops TEXT DEFAULT '',
    soil_type TEXT DEFAULT '',
    irrigation_type TEXT DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name_en TEXT NOT NULL,
    name_ta TEXT NOT NULL,
    scientific_name TEXT DEFAULT '',
    slug TEXT NOT NULL UNIQUE,
    category TEXT DEFAULT 'Field Crop',
    season_en TEXT DEFAULT '',
    season_ta TEXT DEFAULT '',
    soil_guide_en TEXT DEFAULT '',
    soil_guide_ta TEXT DEFAULT '',
    irrigation_guide_en TEXT DEFAULT '',
    irrigation_guide_ta TEXT DEFAULT '',
    fertilizer_guide_en TEXT DEFAULT '',
    fertilizer_guide_ta TEXT DEFAULT '',
    growing_guide_en TEXT DEFAULT '',
    growing_guide_ta TEXT DEFAULT '',
    calendar_json TEXT DEFAULT '[]',
    image_filename TEXT DEFAULT 'crop_default.svg',
    is_supported_ai INTEGER NOT NULL DEFAULT 1,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS diseases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    crop_id INTEGER NOT NULL,
    class_key TEXT NOT NULL UNIQUE,
    name_en TEXT NOT NULL,
    name_ta TEXT NOT NULL,
    is_healthy INTEGER NOT NULL DEFAULT 0,
    description_en TEXT NOT NULL,
    description_ta TEXT NOT NULL,
    symptoms_en TEXT NOT NULL,
    symptoms_ta TEXT NOT NULL,
    causes_en TEXT NOT NULL,
    causes_ta TEXT NOT NULL,
    severity_note_en TEXT DEFAULT '',
    severity_note_ta TEXT DEFAULT '',
    prevention_en TEXT NOT NULL,
    prevention_ta TEXT NOT NULL,
    treatment_en TEXT NOT NULL,
    treatment_ta TEXT NOT NULL,
    expert_guidance_en TEXT NOT NULL,
    expert_guidance_ta TEXT NOT NULL,
    weather_risk_en TEXT DEFAULT '',
    weather_risk_ta TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS detection_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    crop_id INTEGER,
    disease_id INTEGER,
    selected_crop_mode TEXT NOT NULL DEFAULT 'auto',
    predicted_crop_name TEXT NOT NULL,
    predicted_disease_name TEXT NOT NULL,
    predicted_class_key TEXT NOT NULL,
    confidence_score REAL NOT NULL DEFAULT 0.0,
    is_healthy INTEGER NOT NULL DEFAULT 0,
    is_low_confidence INTEGER NOT NULL DEFAULT 0,
    is_unsupported INTEGER NOT NULL DEFAULT 0,
    severity_assessment TEXT DEFAULT NULL,
    image_path TEXT NOT NULL,
    batch_id TEXT DEFAULT NULL,
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
    FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE SET NULL,
    FOREIGN KEY (disease_id) REFERENCES diseases(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT NULL,
    title_en TEXT NOT NULL,
    title_ta TEXT NOT NULL,
    message_en TEXT NOT NULL,
    message_ta TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'info',
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT NULL,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    crop_name TEXT DEFAULT '',
    rating INTEGER NOT NULL DEFAULT 5 CHECK (rating BETWEEN 1 AND 5),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'reviewed', 'resolved')),
    admin_reply TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS govt_schemes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL UNIQUE,
    title_en TEXT NOT NULL,
    title_ta TEXT NOT NULL,
    category TEXT NOT NULL,
    state_scope TEXT NOT NULL DEFAULT 'All India',
    eligibility_en TEXT NOT NULL,
    eligibility_ta TEXT NOT NULL,
    benefit_en TEXT NOT NULL,
    benefit_ta TEXT NOT NULL,
    how_to_apply_en TEXT NOT NULL,
    how_to_apply_ta TEXT NOT NULL,
    official_url TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS farming_activities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    crop_name TEXT NOT NULL,
    activity_type TEXT NOT NULL,
    activity_date TEXT NOT NULL,
    notes TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'completed')),
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agri_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT NULL,
    module_type TEXT NOT NULL,
    summary_title TEXT NOT NULL,
    input_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
);

