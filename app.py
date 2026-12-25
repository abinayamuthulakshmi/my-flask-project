"""Main Flask application factory and entry point for AgriSmart AI."""

from flask import Flask, render_template
from config import Config
from database.db import close_db, init_db, query_one
from routes.admin_routes import admin_bp
from routes.auth_routes import auth_bp
from routes.auth_utils import generate_csrf_token, get_current_user
from routes.detect_routes import detect_bp
from routes.farmer_routes import farmer_bp
from routes.main_routes import main_bp
from routes.smart_routes import smart_bp
from services.i18n import get_lang, t


def create_app() -> Flask:
    """Create and configure the AgriSmart AI Flask application."""
    Config.ensure_directories()
    init_db()

    app = Flask(__name__)
    app.config.from_object(Config)

    app.teardown_appcontext(close_db)

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(detect_bp)
    app.register_blueprint(farmer_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(smart_bp)

    @app.context_processor
    def inject_globals():
        lang = get_lang()
        user = get_current_user()
        unread_count = 0
        if user:
            row = query_one(
                "SELECT COUNT(*) AS cnt FROM notifications WHERE (user_id IS NULL OR user_id = ?) AND is_read = 0",
                (user["id"],),
            )
            unread_count = int(row["cnt"]) if row else 0
        return {
            "lang": lang,
            "t": lambda key: t(key, lang),
            "current_user": user,
            "csrf_token": generate_csrf_token,
            "unread_notif_count": unread_count,
        }

    @app.after_request
    def disable_html_cache(response):
        """Ensure dynamic HTML & JSON responses reflect live model/DB state immediately."""
        if response.mimetype in ("text/html", "application/json"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("error.html", code=403, title="Access Denied", message="You do not have permission to view this page."), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("error.html", code=404, title="Page Not Found", message="The requested page could not be found."), 404

    @app.errorhandler(413)
    def too_large(_err):
        return render_template("error.html", code=413, title="File Too Large", message="Uploaded images exceed the maximum 16 MB limit."), 413

    @app.errorhandler(500)
    def server_error(_err):
        return render_template("error.html", code=500, title="Server Error", message="An unexpected error occurred. Please try again."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

