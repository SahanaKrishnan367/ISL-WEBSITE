import logging
import os

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

from sign_model import predict_video


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'isl_model.joblib')
bundle = joblib.load(MODEL_PATH)
words = [str(word) for word in bundle['words']]

app = Flask(__name__)
CORS(app)


@app.get('/health')
def health():
    return jsonify({'ok': True, 'words': words})


@app.post('/predict')
def predict():
    video = request.files.get('video')
    if video is None or not video.filename:
        return jsonify({'error': 'video_required'}), 400

    ext = os.path.splitext(video.filename)[1].lower()
    if ext not in {'.webm', '.mp4', '.mov'}:
        return jsonify({'error': 'unsupported_video_format'}), 400

    mirror = request.form.get('mirror', 'false').strip().lower() in {'true', '1', 'yes'}
    try:
        result = predict_video(video.read(), ext, mirror, bundle)
    except Exception:
        app.logger.exception('Failed to process uploaded sign video')
        return jsonify({'error': 'processing_failed'}), 500

    if 'error' in result:
        return jsonify({'error': 'video_too_short'}), 400
    if result['seen'] < 0.3:
        return jsonify({'error': 'hands_not_visible'}), 422

    word = result['words'][0]
    confidence = result['probs'][0]
    if confidence < 0.5:
        return jsonify({'error': 'low_confidence'}), 422

    top3 = [
        {'word': result['words'][index], 'prob': result['probs'][index]}
        for index in range(min(3, len(result['words'])))
    ]
    return jsonify({
        'word': word,
        'confidence': confidence,
        'top3': top3,
        'hands_seen': result['seen'],
    })


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    app.run(host='127.0.0.1', port=5000, debug=False)
