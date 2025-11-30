from PIL import Image
import requests
import io

# Create a simple test image (solid color)
img = Image.new('RGB', (224, 224), color=(120, 150, 200))
buf = io.BytesIO()
img.save(buf, format='JPEG')
buf.seek(0)

files = {'file': ('test.jpg', buf, 'image/jpeg')}
try:
    r = requests.post('http://localhost:8000/api/predict-image', files=files, timeout=10)
    print('STATUS', r.status_code)
    try:
        print('JSON:', r.json())
    except Exception:
        print('TEXT:', r.text)
except Exception as e:
    print('ERROR:', e)
