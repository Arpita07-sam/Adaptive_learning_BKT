
import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from flask_cors import CORS

from bkt_api import bkt_bp
from learning_plan_api import learning_plan_bp
from database import init_db

load_dotenv()

app = Flask(__name__)
CORS(app)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "adaptlearn-development-secret"
)

# JSON API for BKT mastery, gaps, recommendations and history.
app.register_blueprint(bkt_bp)

# JSON API for personalized, versioned learning plans.
app.register_blueprint(learning_plan_bp)

init_db()




@app.route("/")
def home():
    return jsonify({
        "message": "Adaptive Learning System Backend is running!",
        "status": "success"
    })


@app.route("/api/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "project": "Adaptive Learning System"
    })


if __name__ == "__main__":
    app.run(debug=True)
