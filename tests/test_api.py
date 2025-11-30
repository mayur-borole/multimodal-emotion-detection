import requests

BASE = 'http://localhost:8000'

def test_text():
    r = requests.post(BASE + '/api/predict-text', data={'text': 'I am very happy today'})
    print('TEXT:', r.status_code, r.json())

if __name__ == '__main__':
    test_text()
