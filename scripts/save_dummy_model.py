import os
import sys
sys.path.append(os.path.abspath('.'))
import pandas as pd
from sklearn.dummy import DummyRegressor
from src.Airbnb.utils.utils import save_object

# load train data if available
try:
    df = pd.read_csv('Artifacts/train_data.csv')
    y = df['log_price'].values
    X = [[0] for _ in range(len(y))]
    model = DummyRegressor(strategy='mean')
    model.fit(X, y)
except Exception:
    # fallback constant model fitted on single sample
    model = DummyRegressor(strategy='constant', constant=0.0)
    model.fit([[0]], [0.0])

save_object('Artifacts/Model.pkl', model)
print('Wrote sklearn DummyRegressor to Artifacts/Model.pkl')
