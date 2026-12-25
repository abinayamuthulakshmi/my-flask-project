CREATE DATABASE IF NOT EXISTS agrismart_ai
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE agrismart_ai;

CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(150) NOT NULL,
    email VARCHAR(190) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('farmer', 'admin') NOT NULL DEFAULT 'farmer',
    preferred_lang ENUM('en', 'ta', 'hi') NOT NULL DEFAULT 'en',
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS farmer_profiles (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL UNIQUE,
    phone VARCHAR(30) DEFAULT '',
    district VARCHAR(100) DEFAULT '',
    state VARCHAR(100) DEFAULT 'Tamil Nadu',
    farm_size_acres DECIMAL(8, 2) DEFAULT 0.00,
    primary_crops VARCHAR(255) DEFAULT '',
    soil_type VARCHAR(100) DEFAULT '',
    irrigation_type VARCHAR(100) DEFAULT '',
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_profile_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS crops (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name_en VARCHAR(120) NOT NULL,
    name_ta VARCHAR(120) NOT NULL,
    scientific_name VARCHAR(150) DEFAULT '',
    slug VARCHAR(100) NOT NULL UNIQUE,
    category VARCHAR(80) DEFAULT 'Field Crop',
    season_en VARCHAR(200) DEFAULT '',
    season_ta VARCHAR(200) DEFAULT '',
    soil_guide_en TEXT,
    soil_guide_ta TEXT,
    irrigation_guide_en TEXT,
    irrigation_guide_ta TEXT,
    fertilizer_guide_en TEXT,
    fertilizer_guide_ta TEXT,
    growing_guide_en TEXT,
    growing_guide_ta TEXT,
    calendar_json LONGTEXT,
    image_filename VARCHAR(150) DEFAULT 'crop_default.svg',
    is_supported_ai TINYINT(1) NOT NULL DEFAULT 1,
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS diseases (
    id INT AUTO_INCREMENT PRIMARY KEY,
    crop_id INT NOT NULL,
    class_key VARCHAR(180) NOT NULL UNIQUE,
    name_en VARCHAR(180) NOT NULL,
    name_ta VARCHAR(180) NOT NULL,
    is_healthy TINYINT(1) NOT NULL DEFAULT 0,
    description_en TEXT NOT NULL,
    description_ta TEXT NOT NULL,
    symptoms_en TEXT NOT NULL,
    symptoms_ta TEXT NOT NULL,
    causes_en TEXT NOT NULL,
    causes_ta TEXT NOT NULL,
    severity_note_en TEXT,
    severity_note_ta TEXT,
    prevention_en TEXT NOT NULL,
    prevention_ta TEXT NOT NULL,
    treatment_en TEXT NOT NULL,
    treatment_ta TEXT NOT NULL,
    expert_guidance_en TEXT NOT NULL,
    expert_guidance_ta TEXT NOT NULL,
    weather_risk_en TEXT,
    weather_risk_ta TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_disease_crop FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS detection_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    crop_id INT NULL,
    disease_id INT NULL,
    selected_crop_mode VARCHAR(80) NOT NULL DEFAULT 'auto',
    predicted_crop_name VARCHAR(120) NOT NULL,
    predicted_disease_name VARCHAR(180) NOT NULL,
    predicted_class_key VARCHAR(180) NOT NULL,
    confidence_score DOUBLE NOT NULL DEFAULT 0.0,
    is_healthy TINYINT(1) NOT NULL DEFAULT 0,
    is_low_confidence TINYINT(1) NOT NULL DEFAULT 0,
    is_unsupported TINYINT(1) NOT NULL DEFAULT 0,
    severity_assessment VARCHAR(120) NULL,
    image_path VARCHAR(255) NOT NULL,
    batch_id VARCHAR(64) NULL,
    notes TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_scan_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
    CONSTRAINT fk_scan_crop FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE SET NULL,
    CONSTRAINT fk_scan_disease FOREIGN KEY (disease_id) REFERENCES diseases(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS notifications (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    title_en VARCHAR(180) NOT NULL,
    title_ta VARCHAR(180) NOT NULL,
    message_en TEXT NOT NULL,
    message_ta TEXT NOT NULL,
    category VARCHAR(40) NOT NULL DEFAULT 'info',
    is_read TINYINT(1) NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_notif_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS feedback (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    name VARCHAR(150) NOT NULL,
    email VARCHAR(190) NOT NULL,
    subject VARCHAR(200) NOT NULL,
    message TEXT NOT NULL,
    crop_name VARCHAR(120) DEFAULT '',
    rating TINYINT NOT NULL DEFAULT 5,
    status ENUM('pending', 'reviewed', 'resolved') NOT NULL DEFAULT 'pending',
    admin_reply TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    CONSTRAINT fk_feedback_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS govt_schemes (
    id INT AUTO_INCREMENT PRIMARY KEY,
    code VARCHAR(60) NOT NULL UNIQUE,
    title_en VARCHAR(220) NOT NULL,
    title_ta VARCHAR(220) NOT NULL,
    category VARCHAR(80) NOT NULL,
    state_scope VARCHAR(80) NOT NULL DEFAULT 'All India',
    eligibility_en TEXT NOT NULL,
    eligibility_ta TEXT NOT NULL,
    benefit_en TEXT NOT NULL,
    benefit_ta TEXT NOT NULL,
    how_to_apply_en TEXT NOT NULL,
    how_to_apply_ta TEXT NOT NULL,
    official_url VARCHAR(255) DEFAULT ''
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS farming_activities (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    crop_name VARCHAR(120) NOT NULL,
    activity_type VARCHAR(80) NOT NULL,
    activity_date DATE NOT NULL,
    notes TEXT,
    status ENUM('planned', 'completed') NOT NULL DEFAULT 'planned',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_activity_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS agri_predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NULL,
    module_type VARCHAR(60) NOT NULL,
    summary_title VARCHAR(200) NOT NULL,
    input_json LONGTEXT NOT NULL,
    result_json LONGTEXT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_pred_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

