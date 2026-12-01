"""
Backend API for the SIM Pilot Robustness Explorer.

Serves the 22 trained Option-1 (raw-pilot, end-to-end) dedicated model
results, plus the perfect-CSI reference ceilings, from results_export.json
(produced by export_results.py in the parent folder). Also serves the
static frontend.

Run: python app.py
Then open http://localhost:5000 in a browser.
"""
import os
import json
from flask import Flask, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(HERE, "..", "frontend")

with open(os.path.join(HERE, "results_export.json")) as f:
    DATA = json.load(f)

app = Flask(__name__, static_folder=None)


def key_for(K, L, bits):
    return f"K{K}_L{L}_bit{bits}"


@app.route("/api/combinations")
def combinations():
    """All (K, L, bits) combinations that actually have trained results."""
    out = []
    for key, entry in DATA["option1"].items():
        out.append({"K": entry["K"], "L": entry["L"], "bits": entry["bits"]})
    out.sort(key=lambda e: (e["K"], e["bits"], e["L"]))
    return jsonify(out)


@app.route("/api/curve")
def curve():
    """Sum rate vs pilot SNR for one (K, L, bits) combination, plus the
    perfect-CSI reference ceiling if a matching reference model exists."""
    try:
        K = int(request.args.get("K"))
        L = int(request.args.get("L"))
        bits = int(request.args.get("bits"))
    except (TypeError, ValueError):
        return jsonify({"error": "K, L and bits query parameters are required integers"}), 400

    key = key_for(K, L, bits)
    entry = DATA["option1"].get(key)
    if entry is None:
        return jsonify({"error": f"No trained model for K={K}, L={L}, {bits}-bit"}), 404

    perfect = DATA["perfect_csi"].get(key)
    return jsonify({
        "K": K, "L": L, "bits": bits,
        "snr_db": entry["snr_db"],
        "sumrate": entry["sumrate"],
        "perfect_csi_sumrate": perfect,
    })


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


if __name__ == "__main__":
    print(f"Loaded {len(DATA['option1'])} trained combinations, "
          f"{len(DATA['perfect_csi'])} perfect-CSI references")
    print("Serving at http://localhost:5000")
    app.run(debug=True, port=5000)
