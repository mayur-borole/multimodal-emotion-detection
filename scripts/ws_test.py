import os
import sys
import json
import base64

try:
    import requests
except Exception:
    print('Please install requests: pip install requests')
    raise

try:
    import websocket
except Exception:
    print('Please install websocket-client: pip install websocket-client')
    raise

API = 'http://127.0.0.1:8000'
WS = 'ws://127.0.0.1:8000/api/predict-live'

print('Fetching one sample image path from backend...')
resp = requests.get(API + '/api/sample-images?limit=1')
resp.raise_for_status()
samples = resp.json()
if not samples:
    print('No sample images returned')
    sys.exit(1)
path = samples[0]['path']
full = os.path.join(os.getcwd(), path)
print('Using sample image:', full)
if not os.path.exists(full):
    print('File not found:', full)
    sys.exit(2)

with open(full, 'rb') as f:
    b = f.read()
    b64 = base64.b64encode(b).decode()

payload = json.dumps({"type": "image", "data": b64})
print('Connecting to', WS)
ws = websocket.create_connection(WS)
print('Connected, sending payload...')
ws.send(payload)
print('Waiting for response...')
res = ws.recv()
print('Received:')
print(res)
ws.close()
print('Closed')
