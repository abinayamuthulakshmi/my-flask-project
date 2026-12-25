"""Authentication and Farmer Profile Management routes."""

import re
from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from database.db import execute_query, query_one
from routes.auth_utils import get_current_user, login_required, verify_csrf_token
from services.i18n import get_lang

auth_bp = Blueprint("auth", __name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Register a new farmer account with hashed password and initial farm profile."""
    if get_current_user():
        return redirect(url_for("farmer.dashboard"))

    lang = get_lang()
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token. Please reload and try again.", "danger")
            return redirect(url_for("auth.register"))

        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        district = (request.form.get("district") or "").strip()
        phone = (request.form.get("phone") or "").strip()
        preferred_lang = request.form.get("preferred_lang", "en")
        if preferred_lang not in Config.SUPPORTED_LANGUAGES:
            preferred_lang = "en"

        if len(full_name) < 2:
            flash("Please enter your full name." if lang == "en" else "உங்கள் முழுப் பெயரை உள்ளிடவும்.", "danger")
            return render_template("register.html")

        if not EMAIL_REGEX.match(email):
            flash("Please enter a valid email address." if lang == "en" else "சரியான மின்னஞ்சல் முகவரியை உள்ளிடவும்.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters." if lang == "en" else "கடவுச்சொல் குறைந்தது 6 எழுத்துக்கள் இருக்க வேண்டும்.", "danger")
            return render_template("register.html")

        if password != confirm:
            flash("Passwords do not match." if lang == "en" else "கடவுச்சொற்கள் பொருந்தவில்லை.", "danger")
            return render_template("register.html")

        existing = query_one("SELECT id FROM users WHERE email = ?", (email,))
        if existing:
            flash("An account with this email already exists." if lang == "en" else "இந்த மின்னஞ்சலில் ஏற்கனவே கணக்கு உள்ளது.", "warning")
            return render_template("register.html")

        pw_hash = generate_password_hash(password)
        user_id = execute_query(
            "INSERT INTO users (full_name, email, password_hash, role, preferred_lang) VALUES (?, ?, ?, 'farmer', ?)",
            (full_name, email, pw_hash, preferred_lang),
        )
        execute_query(
            "INSERT INTO farmer_profiles (user_id, phone, district, state) VALUES (?, ?, ?, 'Tamil Nadu')",
            (user_id, phone, district),
        )

        session["user_id"] = user_id
        session["user_role"] = "farmer"
        session["lang"] = preferred_lang
        flash(
            "Registration successful! Welcome to AgriSmart AI."
            if preferred_lang == "en"
            else "பதிவு வெற்றிகரமாக முடிந்தது! அக்ரிஸ்மார்ட் AI-க்கு வரவேற்கிறோம்.",
            "success",
        )
        return redirect(url_for("farmer.dashboard"))

    return render_template("register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an existing farmer or admin user."""
    current = get_current_user()
    if current:
        return redirect(url_for("admin.dashboard") if current["role"] == "admin" else url_for("farmer.dashboard"))

    lang = get_lang()
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token. Please try again.", "danger")
            return redirect(url_for("auth.login"))

        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        user = query_one("SELECT * FROM users WHERE email = ?", (email,))
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password." if lang == "en" else "தவறான மின்னஞ்சல் அல்லது கடவுச்சொல்.", "danger")
            return render_template("login.html")

        if not user["is_active"]:
            flash("Your account has been deactivated. Please contact admin." if lang == "en" else "உங்கள் கணக்கு முடக்கப்பட்டுள்ளது.", "danger")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["user_role"] = user["role"]
        session["lang"] = user["preferred_lang"] or "en"

        flash(
            f"Welcome back, {user['full_name']}!"
            if session["lang"] == "en"
            else f"நல்வரவு, {user['full_name']}!",
            "success",
        )
        next_url = request.args.get("next")
        if next_url and next_url.startswith("/"):
            return redirect(next_url)
        return redirect(url_for("admin.dashboard") if user["role"] == "admin" else url_for("farmer.dashboard"))

    return render_template("login.html")


@auth_bp.route("/logout")
def logout():
    """Log out the current user and preserve language preference."""
    lang = get_lang()
    session.clear()
    session["lang"] = lang
    flash("You have been logged out." if lang == "en" else "நீங்கள் வெளியேறிவிட்டீர்கள்.", "info")
    return redirect(url_for("main.index"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """View and update farmer profile and account preferences."""
    user = get_current_user()
    lang = get_lang()

    prof = query_one("SELECT * FROM farmer_profiles WHERE user_id = ?", (user["id"],))
    if not prof:
        execute_query("INSERT INTO farmer_profiles (user_id) VALUES (?)", (user["id"],))
        prof = query_one("SELECT * FROM farmer_profiles WHERE user_id = ?", (user["id"],))

    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid security token.", "danger")
            return redirect(url_for("auth.profile"))

        full_name = (request.form.get("full_name") or "").strip()
        preferred_lang = request.form.get("preferred_lang", "en")
        if preferred_lang not in Config.SUPPORTED_LANGUAGES:
            preferred_lang = "en"
        phone = (request.form.get("phone") or "").strip()
        district = (request.form.get("district") or "").strip()
        state = (request.form.get("state") or "Tamil Nadu").strip()
        primary_crops = (request.form.get("primary_crops") or "").strip()
        soil_type = (request.form.get("soil_type") or "").strip()
        irrigation_type = (request.form.get("irrigation_type") or "").strip()
        try:
            farm_size = max(0.0, float(request.form.get("farm_size_acres") or 0.0))
        except ValueError:
            farm_size = 0.0

        if len(full_name) < 2:
            flash("Full name is required." if lang == "en" else "முழுப் பெயர் அவசியம்.", "danger")
            return redirect(url_for("auth.profile"))

        execute_query(
            "UPDATE users SET full_name = ?, preferred_lang = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (full_name, preferred_lang, user["id"]),
        )
        execute_query(
            """UPDATE farmer_profiles
               SET phone = ?, district = ?, state = ?, farm_size_acres = ?,
                   primary_crops = ?, soil_type = ?, irrigation_type = ?, updated_at = CURRENT_TIMESTAMP
               WHERE user_id = ?""",
            (phone, district, state, farm_size, primary_crops, soil_type, irrigation_type, user["id"]),
        )

        # Optional password update
        new_password = request.form.get("new_password") or ""
        if new_password:
            if len(new_password) < 6:
                flash("New password must be at least 6 characters.", "danger")
                return redirect(url_for("auth.profile"))
            execute_query(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (generate_password_hash(new_password), user["id"]),
            )

        session["lang"] = preferred_lang
        flash(
            "Profile updated successfully." if preferred_lang == "en" else "சுயவிவரம் வெற்றிகரமாக புதுப்பிக்கப்பட்டது.",
            "success",
        )
        return redirect(url_for("auth.profile"))

    return render_template("profile.html", user=user, profile=prof)

