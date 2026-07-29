import pandas as pd
import numpy as np

path='Artifacts/train_data.csv'
df=pd.read_csv(path)
cat_cols = ['property_type','room_type','bed_type','cancellation_policy','cleaning_fee','city','host_has_profile_pic','host_identity_verified','host_response_rate','instant_bookable']
print('Loaded', path, 'shape', df.shape)
for col in cat_cols:
    print('\nColumn:', col)
    print('dtype:', df[col].dtype)
    # detect non-scalar entries
    def is_array_like(x):
        return isinstance(x, (list, tuple, np.ndarray))
    arr_like = df[col].apply(lambda x: is_array_like(x))
    count = arr_like.sum()
    print('array-like count:', count)
    if count>0:
        print('Rows with array-like values:')
        print(df[arr_like][col].head(20))
    # detect if any entries are string representations of lists (starts with '[')
    strlist = df[col].astype(str).str.startswith('[').sum()
    print('string-repr-list count:', strlist)
    if strlist>0:
        print(df[df[col].astype(str).str.startswith('[')][col].head(10))
