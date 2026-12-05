"""Free Open-Meteo weather integration and agricultural disease risk advisor."""

from typing import Any
import requests

DEFAULT_DISTRICTS: dict[str, tuple[float, float, str]] = {
    "Thanjavur": (10.7870, 79.1378, "Tamil Nadu, India"),
    "Coimbatore": (11.0168, 76.9558, "Tamil Nadu, India"),
    "Madurai": (9.9252, 78.1198, "Tamil Nadu, India"),
    "Trichy": (10.7905, 78.7047, "Tamil Nadu, India"),
    "Salem": (11.6643, 78.1460, "Tamil Nadu, India"),
    "Erode": (11.3410, 77.7172, "Tamil Nadu, India"),
    "Tirunelveli": (8.7139, 77.7567, "Tamil Nadu, India"),
    "Chennai": (13.0827, 80.2707, "Tamil Nadu, India"),
}

WEATHER_CODE_MAP = {
    0: ("Clear Sky", "தெளிவான வானம்"),
    1: ("Mainly Clear", "பெரும்பாலும் தெளிவானது"),
    2: ("Partly Cloudy", "பகுதி மேகமூட்டம்"),
    3: ("Overcast", "மேகமூட்டம்"),
    45: ("Fog / Mist", "மூடுபனி"),
    48: ("Depositing Rime Fog", "அடர் மூடுபனி"),
    51: ("Light Drizzle", "லேசான தூறல்"),
    53: ("Moderate Drizzle", "மிதமான தூறல்"),
    55: ("Dense Drizzle", "அதிக தூறல்"),
    61: ("Slight Rain", "லேசான மழை"),
    63: ("Moderate Rain", "மிதமான மழை"),
    65: ("Heavy Rain", "கனமழை"),
    80: ("Rain Showers", "மழைத் தூறல்"),
    95: ("Thunderstorm", "இடியுடன் கூடிய மழை"),
}


def geocode_location(place_name: str) -> dict[str, Any] | None:
    """Resolve a city or district name to latitude/longitude using Open-Meteo Geocoding."""
    cleaned = (place_name or "").strip()
    if not cleaned:
        return None

    for key, (lat, lon, region) in DEFAULT_DISTRICTS.items():
        if key.lower() == cleaned.lower():
            return {"name": key, "region": region, "latitude": lat, "longitude": lon}

    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": cleaned, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results") or []
        if not results:
            return None
        top = results[0]
        region = ", ".join(filter(None, [top.get("admin1"), top.get("country")]))
        return {
            "name": top.get("name", cleaned),
            "region": region,
            "latitude": float(top["latitude"]),
            "longitude": float(top["longitude"]),
        }
    except Exception:
        return None


def assess_disease_risks(temp_c: float, humidity: float, rain_mm: float) -> list[dict[str, str]]:
    """Compute weather-related crop disease awareness alerts from temperature, RH, and rain."""
    risks: list[dict[str, str]] = []

    if humidity >= 80 or rain_mm >= 5.0:
        risks.append({
            "level": "high",
            "title_en": "High Fungal & Blight Risk (Humidity / Rain)",
            "title_ta": "அதிக பூஞ்சை & இலைக்கருகல் ஆபத்து (ஈரப்பதம் / மழை)",
            "detail_en": "Warm or cool humid conditions (>80% RH) favor Rice Blast, Tomato/Potato Late Blight, and Grape Black Rot. Ensure drainage and avoid evening overhead irrigation.",
            "detail_ta": "அதிக ஈரப்பதம் (>80%) நெல் குலை நோய், தக்காளி/உருளை இலைக்கருகல் மற்றும் திராட்சை அழுகல் நோய்களை ஊக்குவிக்கும். வயலில் நீர் தேங்காமல் வடிகால் அமைக்கவும்.",
        })

    if 14 <= temp_c <= 24 and humidity >= 75:
        risks.append({
            "level": "medium",
            "title_en": "Late Blight & Apple Scab Watch",
            "title_ta": "தாமத இலைக்கருகல் & ஆப்பிள் சொறி எச்சரிக்கை",
            "detail_en": "Cool-humid weather promotes Late Blight in Tomato/Potato and Scab in Apple orchards. Scout leaf undersides early in the morning.",
            "detail_ta": "குளிர் மற்றும் ஈரமான சூழலில் தக்காளி/உருளை தாமத இலைக்கருகல் மற்றும் ஆப்பிள் சொறி நோய் பரவ வாய்ப்புள்ளது.",
        })

    if temp_c >= 31 and humidity < 55:
        risks.append({
            "level": "medium",
            "title_en": "Vector Pest & Leaf Curl Alert (Hot & Dry)",
            "title_ta": "சாறு உறிஞ்சும் பூச்சி & இலை சுருள் எச்சரிக்கை",
            "detail_en": "Hot, dry weather accelerates whiteflies, thrips, and mites, raising Chilli Leaf Curl and Cotton sucking-pest pressure. Check yellow/blue sticky traps and maintain soil moisture.",
            "detail_ta": "வறண்ட வெப்பநிலையில் வெள்ளை ஈ, இலைப்பேன் பெருகி மிளகாய் இலை சுருள் நோய் அதிகரிக்கலாம். ஒட்டும் பொறிகளைப் பயன்படுத்தி ஈரப்பதம் காக்கவும்.",
        })

    if not risks:
        risks.append({
            "level": "low",
            "title_en": "Moderate / Favorable Field Conditions",
            "title_ta": "சீரான / சாதகமான வயல் வானிலை",
            "detail_en": "Current weather shows lower acute fungal or vector stress. Continue routine weekly field scouting and balanced irrigation.",
            "detail_ta": "தற்போதைய வானிலையில் தீவிர நோய் ஆபத்து குறைவு. வாராந்திர வயல் கண்காணிப்பைத் தொடரவும்.",
        })

    return risks


def fetch_weather(location_name: str = "Thanjavur") -> dict[str, Any]:
    """Fetch live weather and 5-day forecast from Open-Meteo for the given location."""
    geo = geocode_location(location_name) or {
        "name": "Thanjavur",
        "region": "Tamil Nadu, India",
        "latitude": 10.7870,
        "longitude": 79.1378,
    }

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
                "forecast_days": 5,
            },
            timeout=8,
        )
        resp.raise_for_status()
        payload = resp.json()

        current = payload.get("current", {})
        daily = payload.get("daily", {})

        temp = float(current.get("temperature_2m", 0.0))
        humidity = float(current.get("relative_humidity_2m", 0.0))
        rain = float(current.get("precipitation", 0.0))
        wind = float(current.get("wind_speed_10m", 0.0))
        code = int(current.get("weather_code", 0))
        cond_en, cond_ta = WEATHER_CODE_MAP.get(code, ("Mixed Conditions", "மாறுபட்ட வானிலை"))

        forecast = []
        dates = daily.get("time", [])
        max_temps = daily.get("temperature_2m_max", [])
        min_temps = daily.get("temperature_2m_min", [])
        rains = daily.get("precipitation_sum", [])
        codes = daily.get("weather_code", [])
        for idx, dt in enumerate(dates):
            c = int(codes[idx]) if idx < len(codes) else 0
            c_en, c_ta = WEATHER_CODE_MAP.get(c, ("Clear", "தெளிவானது"))
            forecast.append({
                "date": dt,
                "temp_max": max_temps[idx] if idx < len(max_temps) else None,
                "temp_min": min_temps[idx] if idx < len(min_temps) else None,
                "rain_mm": rains[idx] if idx < len(rains) else 0.0,
                "condition_en": c_en,
                "condition_ta": c_ta,
            })

        return {
            "available": True,
            "location": geo,
            "current": {
                "temperature_c": round(temp, 1),
                "humidity_pct": round(humidity, 1),
                "precipitation_mm": round(rain, 1),
                "wind_kmh": round(wind, 1),
                "condition_en": cond_en,
                "condition_ta": cond_ta,
            },
            "forecast": forecast,
            "disease_risks": assess_disease_risks(temp, humidity, rain),
        }
    except Exception as exc:
        return {
            "available": False,
            "location": geo,
            "error": str(exc),
            "current": None,
            "forecast": [],
            "disease_risks": [],
        }

