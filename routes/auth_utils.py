"""Security, CSRF, session user, and authorization helpers."""

import secrets
from functools import wraps
from typing import Any
from flask import abort, flash, redirect, request, session, url_for
from config import Config
from database.db import query_one


def get_current_user() -> dict[str, Any] | None:
    """Fetch the active logged-in user row from DB based on session user_id."""
    user_id = session.get("user_id")
    if not user_id:
        return None
    user = query_one("SELECT id, full_name, email, role, preferred_lang, is_active FROM users WHERE id = ?", (user_id,))
    if not user or not user["is_active"]:
        session.pop("user_id", None)
        session.pop("user_role", None)
        return None
    return user


def generate_csrf_token() -> str:
    """Return or create a per-session CSRF token."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def verify_csrf_token() -> bool:
    """Verify submitted CSRF token against session token for state-changing requests."""
    session_token = session.get("_csrf_token")
    submitted = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    return bool(session_token and submitted and secrets.compare_digest(session_token, submitted))


def login_required(view_func):
    """Require an authenticated user for a Flask route."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not get_current_user():
            flash("Please sign in to access this page.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        return view_func(*args, **kwargs)
    return wrapped


def admin_required(view_func):
    """Require an authenticated admin user for an admin route."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        user = get_current_user()
        if not user:
            flash("Please sign in as an administrator.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        if user["role"] != "admin":
            abort(403)
        return view_func(*args, **kwargs)
    return wrapped


def allowed_image_file(filename: str, mimetype: str | None = None) -> bool:
    """Allow known image extensions, image/* MIME types, or extensionless files for byte-level verification."""
    if mimetype and mimetype.lower().startswith("image/"):
        return True
    if "." not in (filename or ""):
        # Extensionless files (e.g., 'paddy image') are checked via Pillow image decoding
        return bool((filename or "").strip())
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in Config.ALLOWED_EXTENSIONS

