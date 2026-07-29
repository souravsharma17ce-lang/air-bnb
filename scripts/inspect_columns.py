import pandas as pd
path='Notebook_Experiments/Data/Airbnb_Data.csv'
print('loading', path)
df=pd.read_csv(path)
cat_cols = ['property_type','room_type','bed_type','cancellation_policy','cleaning_fee','city','host_has_profile_pic','host_identity_verified','host_response_rate','instant_bookable']
for col in cat_cols:
    print('\nColumn:',col)
    print('dtype:', df[col].dtype)
    types = df[col].apply(lambda x: type(x)).unique()
    print('unique types sample:', types)
    print('sample values:', df[col].head(10).tolist())
