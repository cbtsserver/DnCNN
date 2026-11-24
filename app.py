import os
import base64

import cv2
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from backend.denoising import run_all_methods
from backend.metrics import evaluate_method
from backend.recommendation import recommend_best_method

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(image_bgr):
    success, buffer = cv2.imencode(".png", image_bgr)
    if not success:
        return None
    return base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/denoise", methods=["POST"])
def denoise():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use png, jpg, jpeg or bmp."}), 400

    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_DIR, filename)
    file.save(upload_path)

    image_bgr = cv2.imread(upload_path)
    if image_bgr is None:
        return jsonify({"error": "Could not read image. File may be corrupted."}), 400

    results = run_all_methods(image_bgr)

    response_methods = {}
    evaluations = {}
    session_id = os.path.splitext(filename)[0]

    for name, data in results.items():
        img = data["image"]
        metrics = evaluate_method(img, data["time_sec"])
        evaluations[name] = metrics

        out_filename = f"{session_id}_{name}.png"
        out_path = os.path.join(OUTPUT_DIR, out_filename)
        cv2.imwrite(out_path, img)

        response_methods[name] = {
            "image_base64": image_to_base64(img),
            "metrics": metrics,
            "download_name": out_filename,
        }

    best_method, reasons = recommend_best_method(evaluations)

    return jsonify({
        "original_image_base64": image_to_base64(image_bgr),
        "methods": response_methods,
        "recommendation": {
            "method": best_method,
            "reasons": reasons,
        },
    })


@app.route("/download/<filename>")
def download(filename):
    path = os.path.join(OUTPUT_DIR, secure_filename(filename))
    if not os.path.exists(path):
        return "File not found", 404
    return send_file(path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
