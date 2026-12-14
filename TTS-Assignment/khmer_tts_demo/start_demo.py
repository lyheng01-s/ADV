# Execute in the existing notebook kernel AFTER successful inference.
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread, Lock
from pathlib import Path
import io, json, soundfile as sf
import numpy as np
import re
from urllib.parse import quote
from khnlp.romanize import Romanizer
romanizer = Romanizer(str(Path("khmer_tts_demo/model.bin").resolve()))

assert callable(generate_speech_from_text), 'Run your successful inference cell first.'
page = Path('khmer_tts_demo/index.html').read_bytes()
lock = Lock()
class DemoHandler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime, converted=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        if converted is not None:
            self.send_header('X-Transliteration', quote(converted, safe=''))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path == '/': self.reply(200, page, 'text/html; charset=utf-8')
        elif self.path == '/health': self.reply(200, b'{"status":"ready"}', 'application/json')
        else: self.reply(404, b'Not found', 'text/plain')
    def do_POST(self):
        if self.path != '/generate':
            return self.reply(404, b'Not found', 'text/plain')
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 8192: raise ValueError('Invalid request size')
            text = json.loads(self.rfile.read(size))['text'].strip()
            if not text or len(text)>500: raise ValueError('Enter 1–500 characters of Khmer or Latin text.')
            with lock:
                converted = romanizer.romanize(text).strip().lower() if re.search(r"[\u1780-\u17ff]", text) else text.strip().lower()
                if not converted or re.search(r"[\u1780-\u17ff]", converted):
                    raise ValueError("Romanization incomplete. Try adding spaces between Khmer words.")
                wav = generate_speech_from_text(converted)
                wav = np.asarray(wav).squeeze()
                if wav.size == 0: raise RuntimeError('No audio generated. Try again.')
                buf = io.BytesIO()
                sf.write(buf, wav, int(audio_tokenizer.config.get('sample_rate',16000)), format='WAV')
            self.reply(200, buf.getvalue(), 'audio/wav', converted)
        except Exception as e:
            self.reply(500, str(e).encode('utf-8'), 'text/plain; charset=utf-8')

if 'demo_server' in globals():
    demo_server.shutdown()
    demo_server.server_close()
demo_server = ThreadingHTTPServer(('0.0.0.0', 7861), DemoHandler)
Thread(target=demo_server.serve_forever, daemon=True).start()
print('Khmer Spark-TTS demo ready: http://127.0.0.1:7861')
print('Keep this notebook kernel running. Stop with demo_server.shutdown(); demo_server.server_close()')
