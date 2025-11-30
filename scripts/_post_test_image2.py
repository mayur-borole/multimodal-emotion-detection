import requests, json
p='data/image/matched/happy/Training_10220653.jpg'
url='http://127.0.0.1:8000/api/predict-image'
with open(p,'rb') as f:
    r=requests.post(url, files={'file':('img.jpg',f,'image/jpeg')})
print('status', r.status_code)
print(json.dumps(r.json(), indent=2))
