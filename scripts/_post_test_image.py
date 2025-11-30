import requests
p='data/image/matched/angry/Training_10118481.jpg'
url='http://127.0.0.1:8000/api/predict-image'
with open(p,'rb') as f:
    r=requests.post(url, files={'file':('img.jpg',f,'image/jpeg')})
print('status', r.status_code)
try:
    print(r.json())
except Exception as e:
    print('no-json', r.text)
