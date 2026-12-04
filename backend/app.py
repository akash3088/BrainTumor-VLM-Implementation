"""
BrainTumor-VLM implementation-only Flask application.

This project intentionally keeps the existing frontend and exposes the
new Unified U-Net segmentation backend.
"""

from flask import Flask, jsonify, render_template

from backend.routes.unified_segmentation_routes import unified_segmentation_bp


def create_app():
    app = Flask(
        __name__,
        template_folder="../frontend/templates",
        static_folder="../frontend/static",
    )

    # Allow large patient ZIP uploads.
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

    app.register_blueprint(unified_segmentation_bp)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "service": "BrainTumor-VLM Unified Segmentation",
        })

    @app.route("/", methods=["GET"])
    def home():
        return render_template("index.html")

    @app.route("/analysis", methods=["GET"])
    def analysis_page():
        return render_template("analysis.html")

    @app.route("/results", methods=["GET"])
    def results_page():
        return render_template("results.html")

    @app.route("/report", methods=["GET"])
    def report_page():
        return render_template("report.html")

    @app.errorhandler(404)
    def not_found(error):
        return render_template("error.html"), 404

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )
