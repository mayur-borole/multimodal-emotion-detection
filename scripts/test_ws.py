import asyncio
import json
import sys

async def main():
    try:
        import websockets
    except Exception as e:
        print('websockets library not installed:', e)
        sys.exit(2)
    uri = 'ws://127.0.0.1:8000/api/predict-live'
    print('Attempting websocket connection to', uri)
    try:
        async with websockets.connect(uri) as ws:
            print('Connected, sending test message')
            await ws.send(json.dumps({'type':'text','data':'hello test'}))
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                print('Received:', msg)
            except asyncio.TimeoutError:
                print('No response within timeout')
    except Exception as e:
        print('WebSocket connection failed:', repr(e))

if __name__ == '__main__':
    asyncio.run(main())
