"""Production entry point: one process serves the API, Socket.IO and the built frontend (dist/)."""
import os
import threading

from flask import abort, send_from_directory

from backend_server import app, warmup_coach

DIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dist')


@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    if path.startswith('api/') or path.startswith('socket.io/'):
        abort(404)
    if path and os.path.isfile(os.path.join(DIST_DIR, path)):
        return send_from_directory(DIST_DIR, path)
    return send_from_directory(DIST_DIR, 'index.html')


# backend_server.py only preloads the models when run directly; do it here for gunicorn.
_warmup = threading.Timer(1.5, warmup_coach)
_warmup.daemon = True
_warmup.start()
