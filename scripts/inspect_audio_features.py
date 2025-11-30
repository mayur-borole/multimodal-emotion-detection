import pickle, os
p='features/audio_features.pkl'
if not os.path.exists(p):
    print('not found',p); raise SystemExit(1)
with open(p,'rb') as f:
    data=pickle.load(f)
print(type(data))
if isinstance(data, dict):
    print('keys', list(data.keys()))
    for k in data:
        v=data[k]
        try:
            import numpy as np
            print(k, type(v), getattr(v,'shape', None))
        except:
            print(k, type(v))
else:
    try:
        import numpy as np
        arr=np.array(data)
        print('array shape',arr.shape)
    except Exception as e:
        print('unknown data type', e)
