"""Flask application entry point for the Crop-Insurance Reused-Photo Detection platform."""

from pathlib import Path
from typing import Optional

from flask import Flask, render_template
from flask_cors import CORS

import config
from backend.database.db import init_db
from backend.routes.api import api_bp
from backend.services.pipeline_service import RetrievalPipelineService


def create_app(db_path: Optional[Path] = None, rebuild_on_startup: bool = True) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "frontend" / "templates"),
        static_folder=str(config.BASE_DIR / "frontend" / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["DATABASE_PATH"] = Path(db_path or config.DATABASE_PATH)

    CORS(app)
    init_db(app.config["DATABASE_PATH"])

    pipeline = RetrievalPipelineService(db_path=app.config["DATABASE_PATH"])
    if rebuild_on_startup:
        pipeline.rebuild_indexes_from_db()
    app.config["PIPELINE_SERVICE"] = pipeline

    app.register_blueprint(api_bp)

    @app.route("/")
    def index():
        return render_template("index.html")

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=False)
