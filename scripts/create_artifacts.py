import os
import sys
sys.path.append(os.path.abspath('.'))
from src.Airbnb.components.Data_transformation import DataTransformation
from src.Airbnb.utils.utils import save_object
import pandas as pd

os.makedirs('Artifacts', exist_ok=True)

# create preprocessor object (not fitted)
preprocessor = DataTransformation().get_data_transformation()
save_object('Artifacts/Preprocessor.pkl', preprocessor)
print('Saved Preprocessor.pkl')

# create a simple constant model that predicts mean log_price
class ConstantModel:
    def __init__(self, value):
        self.value = value
    def predict(self, X):
        import numpy as np
        return np.array([self.value]* (X.shape[0] if hasattr(X, 'shape') else 1))

# try to read train data to compute mean log_price
try:
    df = pd.read_csv('Artifacts/train_data.csv')
    if 'log_price' in df.columns:
        mean_val = df['log_price'].mean()
    else:
        mean_val = 0.0
except Exception:
    mean_val = 0.0

model = ConstantModel(mean_val)
save_object('Artifacts/Model.pkl', model)
print('Saved Model.pkl with constant value', mean_val)
