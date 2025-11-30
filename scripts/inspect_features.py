import pickle, os
p='features/image_features.pkl'
if not os.path.exists(p):
    print('not found',p); raise SystemExit(1)
with open(p,'rb') as f:
    data=pickle.load(f)
print(type(data))
# If dict, print keys and sample
if isinstance(data, dict):
    print('keys', list(data.keys()))
    for k in data:
        v=data[k]
        print(k, type(v), getattr(v,'shape', None) )
    # show first 20 file entries if available
    if 'file_names' in data:
        print('first file_names sample:', data['file_names'][:20])
    if 'paths' in data:
        print('first paths sample:', data['paths'][:20])
else:
    try:
        import numpy as np
        arr=np.array(data)
        print('array shape',arr.shape)
    except Exception as e:
        print('unknown data type', e)
