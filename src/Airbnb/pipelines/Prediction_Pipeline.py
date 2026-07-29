import os
import numpy as np
import sys
import pandas as pd
from src.Airbnb.logger import logging
from src.Airbnb.utils.utils import load_object, save_object
from src.Airbnb.components.Data_transformation import DataTransformation
from src.Airbnb.exception import customexception


class PredictPipeline:
    def __init__(self):
        pass
    
    def predict(self, features):
        try:
            preprocessor_path = os.path.join("Artifacts", "Preprocessor.pkl")
            model_path = os.path.join("Artifacts", "Model.pkl")
            # Require artifacts to exist; do not auto-create fallbacks in production
            if not os.path.exists(preprocessor_path):
                raise customexception(f'Preprocessor artifact not found at {preprocessor_path}. Run training pipeline to create artifacts.', sys)
            if not os.path.exists(model_path):
                raise customexception(f'Model artifact not found at {model_path}. Run training pipeline to create artifacts.', sys)
            preprocessor = load_object(preprocessor_path)
            model = load_object(model_path)
            logging.info('Preprocessor and Model Pickle files loaded')
            # Prepare features: ensure DataFrame, coerce numeric types, and align columns
            if hasattr(features, 'columns'):
                # Coerce numeric columns to numeric dtype to avoid conversion errors
                num_cols = ['amenities','accommodates','bathrooms','latitude','longitude',
                            'host_response_rate','number_of_reviews','review_scores_rating',
                            'bedrooms','beds']
                for col in num_cols:
                    if col in features.columns:
                        features[col] = pd.to_numeric(features[col], errors='coerce')

                # If the loaded preprocessor has the original feature names, reorder accordingly
                if hasattr(preprocessor, 'feature_names_in_'):
                    expected = list(preprocessor.feature_names_in_)
                    missing = [c for c in expected if c not in features.columns]
                    if missing:
                        raise customexception(f'Missing columns for prediction: {missing}', sys)
                    features = features[expected]

            try:
                scaled_data = preprocessor.transform(features)
                logging.info('Data Scaled')
                pred = model.predict(scaled_data)
            except Exception as ex:
                # If transformation fails, provide a clearer error
                logging.info('Preprocessor transform failed: %s', str(ex))
                raise customexception(ex, sys)
            return pred
        except Exception as e:
            raise customexception(e, sys)

class CustomData:
    def __init__(self,
                 property_type: str,
                 room_type: str,
                 amenities: int,
                 accommodates: int,
                 bathrooms: int,
                 bed_type: str,
                 cancellation_policy: str,
                 cleaning_fee: float,
                 city: str,
                 host_has_profile_pic: str,
                 host_identity_verified: str,
                 host_response_rate: str,
                 instant_bookable: str,
                 latitude: float,
                 longitude: float,
                 number_of_reviews: int,
                 review_scores_rating: int,
                 bedrooms: int,
                 beds: int):
        
        self.property_type = property_type
        self.room_type = room_type
        self.amenities = amenities
        self.accommodates = accommodates
        self.bathrooms = bathrooms
        self.bed_type = bed_type
        self.cancellation_policy = cancellation_policy
        self.cleaning_fee = cleaning_fee
        self.city = city
        self.host_has_profile_pic = host_has_profile_pic
        self.host_identity_verified = host_identity_verified
        self.host_response_rate = host_response_rate
        self.instant_bookable = instant_bookable
        self.latitude = latitude
        self.longitude = longitude
        self.number_of_reviews = number_of_reviews
        self.review_scores_rating = review_scores_rating
        self.bedrooms = bedrooms
        self.beds = beds

    def get_data_as_dataframe(self):
        try:
            # Build input dict. Note: `number_of_reviews` field removed from UI; provide placeholder 0
            # Also, UI provides `review_scores_rating` on a 0-5 scale — scale to 0-100 for model.
            custom_data_input_dict = {
                'property_type': [self.property_type],
                'room_type': [self.room_type],
                'amenities': [self.amenities],
                'accommodates': [self.accommodates],
                # bathrooms will be derived from bedrooms below
                'bathrooms': [self.bathrooms],
                'bed_type': [self.bed_type],
                'cancellation_policy': [self.cancellation_policy],
                'cleaning_fee': [self.cleaning_fee],
                'city': [self.city],
                'host_has_profile_pic': [self.host_has_profile_pic],
                'host_identity_verified': [self.host_identity_verified],
                'host_response_rate': [self.host_response_rate],
                'instant_bookable': [self.instant_bookable],
                'latitude': [self.latitude],
                'longitude': [self.longitude],
                # placeholder for number_of_reviews to keep feature set compatible with preprocessor
                'number_of_reviews': [0],
                # scale review rating from 0-5 (UI) to 0-100 (model)
                'review_scores_rating': [float(self.review_scores_rating) * 20 if self.review_scores_rating is not None else 0],
                'bedrooms': [self.bedrooms],
                'beds': [self.beds]
            }

            df = pd.DataFrame(custom_data_input_dict)

            # Ensure numeric conversions for bedrooms to derive bathrooms
            if 'bedrooms' in df.columns:
                df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce').fillna(0).astype(int)

            # Derive bathrooms from bedrooms (at least 1 bathroom): one bathroom per two bedrooms
            if 'bathrooms' in df.columns and 'bedrooms' in df.columns:
                import math
                df['bathrooms'] = df['bedrooms'].apply(lambda b: max(1, math.ceil(b / 2)))
            # Normalize categorical inputs to the values the preprocessor expects
            # room_type mapping
            room_map = {
                'Entire Home/Apt': 'Entire home/apt',
                'Entire home/apt': 'Entire home/apt',
                'Private Room': 'Private room',
                'Shared Room': 'Shared room'
            }
            if 'room_type' in df.columns:
                df['room_type'] = df['room_type'].map(lambda x: room_map.get(x, x))

            # cancellation_policy mapping
            cancel_map = {
                'Moderate': 'moderate',
                'Flexible': 'flexible',
                'Strict': 'strict',
                'Super strict': 'super_strict_30',
                'Advanced Super Strict': 'super_strict_60'
            }
            if 'cancellation_policy' in df.columns:
                df['cancellation_policy'] = df['cancellation_policy'].map(lambda x: cancel_map.get(x, str(x).lower()))

            # city mapping
            city_map = {
                'New York': 'NYC',
                'San Francisco': 'SF',
                'Washington, D.C.': 'DC',
                'Los Angeles': 'LA',
                # Map Himachal Pradesh cities to a default known category
                'Shimla': 'NYC',
                'Manali': 'NYC',
                'Dharamshala': 'NYC',
                'Kullu': 'NYC',
                'Solan': 'NYC',
                'Mandi': 'NYC',
                'Kasauli': 'NYC',
                'Chamba': 'NYC',
                'Dalhousie': 'NYC',
                'Palampur': 'NYC'
            }
            if 'city' in df.columns:
                df['city'] = df['city'].map(lambda x: city_map.get(x, x))

            # cleaning_fee: convert to boolean True/False
            if 'cleaning_fee' in df.columns:
                df['cleaning_fee'] = df['cleaning_fee'].apply(lambda x: True if str(x) in ['1','True','true','Yes','yes'] else False)

            # host flags and instant_bookable: convert '1'/'0' to 't'/'f'
            for col in ['host_has_profile_pic','host_identity_verified','instant_bookable']:
                if col in df.columns:
                    df[col] = df[col].apply(lambda x: 't' if str(x) in ['1','True','true','Yes','yes'] else 'f')

            logging.info('Dataframe Gathered and normalized')
            return df
        except Exception as e:
            logging.info('Exception Occurred in prediction pipeline')
            raise customexception(e, sys)
