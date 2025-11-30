import pickle, os, sys
p = os.path.join('models','image_model.pkl')
print('Model path:', p, 'exists=', os.path.exists(p))
if not os.path.exists(p):
    sys.exit(0)
try:
    m = pickle.load(open(p,'rb'))
    cls = getattr(m,'classes_',None)
    print('classes_ :', cls)
    print('type:', type(m))
    print('has predict_proba:', hasattr(m,'predict_proba'))
    print('n_features_in_:', getattr(m,'n_features_in_',None))
except Exception as e:
    print('Error loading model:', e)
